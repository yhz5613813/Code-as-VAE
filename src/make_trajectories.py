"""Tool-call trajectories, replayed from stored programs.

For one frame of a clip the teacher already knows the whole sequence of
operations, and the stored program carries the arrays each operation needs. So
the trajectory can be *replayed* without re-running any search: apply the stored
affine, motion field, offsets and texture paste one at a time, and after each
step report the real residual. That gives interleaved tool calls with faithful
observations and a dense per-step reward (the residual drop), at about 0.3 s
per clip.

Each sample is one frame: the input is the reconstruction so far plus the target
frame, the output is the chain of calls that turns one into the other.

    user       <image><image>  frame t, threshold tau
    assistant  Thought: ... Action: motion(ref=11)
    user       Observation: ...
    assistant  Thought: ... Action: offsets()
    user       Observation: ...
    assistant  Thought: ... Action: refresh(14)
    user       Observation: ...
    assistant  Action: commit()

Records go to traj.jsonl (trainer-ready) and traj_meta.jsonl (ids, per-step
rewards, provenance). The reconstruction images are written under
<out>/prev/<clip_id>/.
"""
import argparse
import json
import os
import sys
from multiprocessing import Pool

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import ladder  # noqa: E402
import proglat as pl  # noqa: E402
import reward as R  # noqa: E402

SYSTEM = (
    "You reconstruct video frames by calling tools one at a time. The frame you "
    "are given has a current reconstruction (first image) and a target (second "
    "image). Available tools:\n"
    "  motion(ref=<frame>)   search a per-16x16 integer motion field from the "
    "reference frame and apply it\n"
    "  offsets()             fit and apply a per-16x16 luma offset\n"
    "  affine(a1,...,a6)     apply a global affine warp (linear 1/4096, shift 1/16 px)\n"
    "  blur(s)               Gaussian blur, sigma = s/10 on luma, s/20 on chroma\n"
    "  gain(g,b)             luma gain g/256 and bias b/2\n"
    "  refresh(n)            overwrite the n worst macroblocks with stored texture\n"
    "  commit()              finish this frame\n"
    "After every call you receive an Observation with the residual against the "
    "target. Call commit() when the frame is done."
)

THOUGHT = {
    "start": "Frame {t}: the reconstruction so far differs from the target by MSE "
             "{mse:.1f} (luma {y:.1f}, chroma {c:.1f}); {hot} of {blocks} macroblocks "
             "are above the threshold {tau}.",
    "motion": "The error is mostly geometric, so search block motion from frame {ref}.",
    "offsets": "Motion is not enough: {hot} macroblocks are still above the threshold, "
               "so fit per-block luma offsets.",
    "affine": "The whole frame moved, so apply a global affine first.",
    "blur": "The residual is low-frequency, so blur slightly.",
    "gain": "The frame is globally brighter or darker, so adjust gain and bias.",
    "refresh": "{hot} macroblocks still exceed the threshold {tau}; refresh exactly "
               "those with stored texture.",
    "commit": "The frame is within tolerance.",
}


def obs_text(before, after, extra=""):
    return ("Observation: residual MSE %.1f -> %.1f (luma %.1f -> %.1f, chroma %.1f -> "
            "%.1f)%s" % (before[0], after[0], before[1], after[1], before[2], after[2],
                         extra))


def err(pred, src, tau, mask=None):
    e = ladder.mb_err_planes(pred, src)
    w = np.array([pred[0].size, pred[1].size, pred[2].size], float)
    allmse = float((e.reshape(-1, 3).mean(0) * w).sum() / w.sum())
    y = float(e[..., 0].mean())
    c = float((e[..., 1].mean() + e[..., 2].mean()) / 2)
    over = e.max(-1) > tau
    if mask is not None:
        over = over | mask
    hot = int(over.sum())
    return (allmse, y, c), hot


def replay(P, frames, tau):
    """Step-by-step replay of a program. Returns per-frame step lists."""
    tiles = pl.atlas_to_tiles(pl.unjpeg_gray(P.atlas), P.ntiles) if P.ntiles else None
    rec = {}
    out = []
    for t, src in enumerate(frames):
        op = P.ops[t]
        if "r" in op:
            base = rec[op["r"]]
        elif "k" in op:
            base = pl.from_canvas(pl.unjpeg_gray(P.tex[op["k"]]), P.w, P.h)
        else:
            base = (np.full((P.h, P.w), 128, np.uint8),
                    np.full((P.h // 2, P.w // 2), 128, np.uint8),
                    np.full((P.h // 2, P.w // 2), 128, np.uint8))
        pmask = P.pm[op["p"][0]] if (t > 0 and "p" in op) else None
        f = base
        cur, hot = err(f, src, tau, pmask if not any(k in op for k in ("a", "m", "s", "g", "d")) else None)
        init_cur, init_hot = cur, hot
        steps = []
        if "a" in op:
            f2 = pl.affine(f, op["a"])
            nxt, hot2 = err(f2, src, tau, pmask if not any(k in op for k in ("m", "s", "g", "d")) else None)
            steps.append(("affine", "affine(%s)" % ",".join(str(x) for x in op["a"]),
                          cur, nxt, hot, hot2, {}))
            f, cur, hot = f2, nxt, hot2
        if "m" in op:
            mv = P.mv[op["m"]]
            f2 = pl.motion(f, mv)
            nxt, hot2 = err(f2, src, tau, pmask if not any(k in op for k in ("s", "g", "d")) else None)
            mag = float(np.abs(mv).mean())
            steps.append(("motion", "motion(ref=%d)" % op.get("r", op.get("k", 0)),
                          cur, nxt, hot, hot2,
                          {"mean_abs_mv": round(mag, 2),
                           "max_abs_mv": int(np.abs(mv).max())}))
            f, cur, hot = f2, nxt, hot2
        if "s" in op:
            f2 = pl.blur(f, op["s"])
            nxt, hot2 = err(f2, src, tau, pmask if not any(k in op for k in ("g", "d")) else None)
            steps.append(("blur", "blur(%d)" % op["s"], cur, nxt, hot, hot2, {}))
            f, cur, hot = f2, nxt, hot2
        if "g" in op:
            f2 = pl.gain_bias(f, op["g"][0], op["g"][1])
            nxt, hot2 = err(f2, src, tau, pmask if "d" not in op else None)
            steps.append(("gain", "gain(%d,%d)" % (op["g"][0], op["g"][1]),
                          cur, nxt, hot, hot2, {}))
            f, cur, hot = f2, nxt, hot2
        if "d" in op:
            dc = P.dc[op["d"]]
            f2 = pl.dc_offset(f, dc)
            nxt, hot2 = err(f2, src, tau, pmask)
            steps.append(("offsets", "offsets()", cur, nxt, hot, hot2,
                          {"mean_abs_dc": round(float(np.abs(dc).mean()), 2)}))
            f, cur, hot = f2, nxt, hot2
        if "p" in op:
            mask = P.pm[op["p"][0]]
            cnt = int(mask.sum())
            tl = tiles[op["p"][1]:op["p"][1] + cnt]
            f2 = pl.paste_tiles(f, mask, tl)
            nxt, hot2 = err(f2, src, tau)
            steps.append(("refresh", "refresh(%d)" % cnt, cur, nxt, hot, hot2,
                          {"blocks": cnt}))
            f, cur, hot = f2, nxt, hot2
        rec[t] = f
        out.append({"t": t, "prev": base, "final": f, "target": src, "steps": steps,
                    "init": init_cur, "init_hot": init_hot,
                    "final_mse": cur[0], "final_hot": hot,
                    "ref": op.get("r", op.get("k", 0)),
                    "has_source": ("r" in op) or ("k" in op)})
    return out


def to_record(item, cid, tau, blocks, img_paths, fmt):
    t = item["t"]
    ref_str = (" (reference frame %d)" % item["ref"]
               if (t > 0 and item["has_source"]) else "")
    imse, iy, ic = item["init"]
    ihot = item["init_hot"]
    user = ("<image><image>\nFrame %d%s. First image: reconstruction so far. Second "
            "image: target. Threshold tau=%d (%d macroblocks). Initial residual: MSE "
            "%.1f (luma %.1f, chroma %.1f); %d of %d macroblocks above threshold. "
            "Call the tools that turn the first into the second, then commit()."
            % (t, ref_str, tau, blocks, imse, iy, ic, ihot, blocks))
    msgs = [{"role": "system", "content": SYSTEM},
            {"role": "user", "content": user}]
    meta_steps = []
    if not item["steps"]:
        msgs.append({"role": "assistant",
                     "content": "Thought: %s\nAction: commit()" % THOUGHT["commit"]})
    for i, (kind, call, before, after, hot_b, hot_a, extra) in enumerate(item["steps"]):
        act_th = THOUGHT.get(kind, "").format(ref=item.get("ref", 0), hot=hot_b, tau=tau)
        if i == 0:
            th = (THOUGHT["start"].format(t=t, mse=before[0], y=before[1], c=before[2],
                                          hot=hot_b, blocks=blocks, tau=tau)
                  + " " + act_th).strip()
        else:
            th = act_th
        msgs.append({"role": "assistant",
                     "content": "Thought: %s\nAction: %s" % (th, call)})
        ext = ""
        if kind == "motion":
            ext = "; mean |mv| %.2f px, max %d px" % (extra["mean_abs_mv"],
                                                     extra["max_abs_mv"])
        elif kind == "offsets":
            ext = "; mean |offset| %.2f" % extra["mean_abs_dc"]
        elif kind == "refresh":
            ext = "; %d macroblocks replaced" % extra["blocks"]
        msgs.append({"role": "user",
                     "content": obs_text(before, after, ext) +
                                "; macroblocks above threshold %d -> %d" % (hot_b, hot_a)})
        meta_steps.append({"action": call, "mse_before": round(before[0], 4),
                           "mse_after": round(after[0], 4),
                           "reward": round(before[0] - after[0], 4),
                           "hot_before": hot_b, "hot_after": hot_a})
    if item["steps"]:
        msgs.append({"role": "assistant",
                     "content": "Thought: %s\nAction: commit()" % THOUGHT["commit"]})
    rec = {"messages": msgs, "images": img_paths}
    meta = {"id": "%s#%d" % (cid, t), "clip": cid, "frame": t,
            "init_mse": round(imse, 4), "init_luma": round(iy, 4),
            "init_chroma": round(ic, 4), "init_hot": ihot,
            "final_mse": round(item["final_mse"], 4), "steps": meta_steps,
            "n_calls": len(meta_steps)}
    return rec, meta


def one(a):
    cid, row, data, out, fmt = a
    cv2.setNumThreads(1)
    clips = json.load(open(os.path.join(data, "clips_used.json")))
    c = next(x for x in clips if x["id"] == cid)
    frames = R.load_frames(c["path"], c["w"], c["h"], c["n"])
    blob = open(os.path.join(data, row["bin"]), "rb").read()
    P = pl.Program.from_bytes(blob)
    tau = row["tau"]
    blocks = (P.h // pl.MB) * (P.w // pl.MB)
    items = replay(P, frames, tau)
    # the replay must reproduce the decoder exactly
    dec = pl.decode(P)
    for it, d in zip(items, dec):
        for x, y in zip(it["final"], d):
            if not np.array_equal(x, y):
                return cid, None, "replay mismatch at frame %d" % it["t"]
    pdir = os.path.join(out, "prev", cid)
    os.makedirs(pdir, exist_ok=True)
    recs, metas = [], []
    for it in items:
        t = it["t"]
        prev_path = os.path.join(pdir, "%04d.jpg" % t)
        bgr = cv2.cvtColor(pl.to_canvas(it["prev"]), cv2.COLOR_YUV2BGR_I420)
        cv2.imwrite(prev_path, bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
        tgt = os.path.join(data, "frames", cid, "%04d.jpg" % t)
        rec, meta = to_record(it, cid, tau, blocks, [prev_path, tgt], fmt)
        meta["tag"] = row["tag"]
        recs.append(rec)
        metas.append(meta)
    return cid, (recs, metas), None


def pick_rows(data, limit, split="train"):
    allowed = None
    sp_path = os.path.join(data, "splits.json")
    if split and split != "all" and os.path.exists(sp_path):
        sp = json.load(open(sp_path))
        allowed = {x["id"] for x in sp.get(split, [])}
    bp = {}
    p = os.path.join(data, "budget_pairs.jsonl")
    if os.path.exists(p):
        for l in open(p):
            r = json.loads(l)
            if r["budget_bytes"] == 65536:
                bp[r["id"]] = r
    rows = {}
    for l in open(os.path.join(data, "programs.jsonl")):
        r = json.loads(l)
        rows[(r["id"], r["tag"])] = r
    by_ds = {}
    for cid in sorted({k[0] for k in rows}):
        if allowed is not None and cid not in allowed:
            continue
        chosen = None
        if cid in bp:
            chosen = rows.get((cid, bp[cid]["tag"]))
        if not chosen:
            cand = [r for (i, _t), r in rows.items() if i == cid]
            if cand:
                chosen = min(cand, key=lambda r: abs(np.log(r["bpp"] / 0.15)))
        if chosen:
            ds = cid.split("__")[0]
            by_ds.setdefault(ds, []).append(chosen)
    out = []
    ds_keys = sorted(by_ds)
    pos = 0
    while ds_keys:
        progressed = False
        for k in ds_keys:
            if pos < len(by_ds[k]):
                out.append(by_ds[k][pos])
                progressed = True
                if limit and len(out) >= limit:
                    return out[:limit]
        if not progressed:
            break
        pos += 1
    return out[:limit] if limit else out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="./data/agent_data")
    ap.add_argument("--out", default="./data/agent_data/traj")
    ap.add_argument("--limit", type=int, default=500)
    ap.add_argument("--split", default="train",
                    help="train | val | ood_val | all")
    ap.add_argument("--workers", type=int, default=64)
    ap.add_argument("--format", default="react", choices=("react",))
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    rows = pick_rows(args.data, args.limit, args.split)
    print("clips", len(rows), flush=True)
    tasks = [(r["id"], r, args.data, args.out, args.format) for r in rows]
    nrec = nmeta = bad = 0
    rew = []
    with Pool(args.workers) as p, \
            open(os.path.join(args.out, "traj.jsonl"), "w") as fr, \
            open(os.path.join(args.out, "traj_meta.jsonl"), "w") as fm:
        for k, (cid, res, errs) in enumerate(p.imap_unordered(one, tasks, 2), 1):
            if errs or res is None:
                bad += 1
                if bad <= 3:
                    print("skip", cid, errs, flush=True)
                continue
            recs, metas = res
            for r in recs:
                fr.write(json.dumps(r) + "\n")
            for m in metas:
                fm.write(json.dumps(m) + "\n")
                for s in m["steps"]:
                    rew.append(s["reward"])
            nrec += len(recs)
            nmeta += len(metas)
            if k % 100 == 0:
                print("%d/%d clips, %d records" % (k, len(tasks), nrec), flush=True)
    rew = np.array(rew) if rew else np.zeros(1)
    summary = {"clips": len(tasks) - bad, "skipped": bad, "records": nrec,
               "calls_total": int(len(rew)),
               "calls_per_frame": round(len(rew) / max(nrec, 1), 2),
               "reward_per_call": {"median": float(np.median(rew)),
                                   "mean": float(rew.mean()),
                                   "frac_positive": float((rew > 0).mean())}}
    json.dump(summary, open(os.path.join(args.out, "summary.json"), "w"), indent=1)
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()

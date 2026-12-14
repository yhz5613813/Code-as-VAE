"""Build the agent training corpus: (clip, program, budget, metrics) pairs.

Runs the search encoder over a clip list and a configuration grid and, unlike
the earlier sweeps, keeps every program itself. Layout under --out:

    bin/<clip_id>/<tag>.bin      the serialised program
    rows/<clip_id>.jsonl         one row per configuration (resumable)
    programs.jsonl               all rows merged
    budget_pairs.jsonl           per clip and byte budget, the best program
    clips_used.json              the clip list actually encoded

A row carries the metrics the reward function would compute, the ops-only text
view of the program, and the path to the binary. Nothing here needs a GPU.
"""
import argparse
import json
import os
import sys
import time
import traceback
from multiprocessing import Pool

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import ladder  # noqa: E402
import proglat as pl  # noqa: E402
import proglat_text as pt  # noqa: E402
import reward as R  # noqa: E402

GRIDS = {
    # chroma-aware refresh (mask_mode "max"), four thresholds x three JPEG qualities
    "core12": [dict(kind="patch", mv=True, dc=True, tau=t, q=q, mask_mode="max")
               for t in (16, 64, 256, 1024) for q in (25, 50, 75)],
    # the grid used by the published sweeps (legacy criterion), for comparison
    "legacy9": [dict(kind="patch", mv=True, dc=True, tau=t, q=q, mask_mode="sum")
                for t in (50, 200, 800) for q in (25, 50, 75)],
    # cheap smoke grid
    "tiny": [dict(kind="patch", mv=True, dc=True, tau=t, q=50, mask_mode="max")
             for t in (64, 1024)],
    # self-contained parametric programs: no motion or offset arrays, so the ops
    # carry the actual parameters (affine, blur, gain) rather than slot indices
    "param4": [dict(kind="param", tau=t, q=q, mask_mode="max")
               for t in (64, 256, 1024) for q in (50, 75)],
}
BUDGETS = [4096, 8192, 16384, 32768, 65536, 131072, 262144, 524288]


def tag(cfg):
    base = "t%04d_q%02d_%s" % (cfg["tau"], cfg["q"], cfg.get("mask_mode", "max"))
    kind = cfg.get("kind", "patch")
    return base if kind == "patch" else "%s_%s" % (kind, base)


def encode_one(clip, cfg, out):
    frames = R.load_frames(clip["path"], clip["w"], clip["h"], clip["n"])
    n = len(frames)
    t0 = time.time()
    P, _ = ladder.encode(frames, clip["w"], clip["h"], cfg)
    blob = P.to_bytes()
    P2 = pl.Program.from_bytes(blob)          # canonical: decode from the bytes
    dec = pl.decode(P2)
    e = np.zeros(3)
    for t in range(n):
        e += ladder.mb_err_planes(dec[t], frames[t]).reshape(-1, 3).mean(0)
    e /= n
    w = np.array([P2.w * P2.h, P2.w * P2.h // 4, P2.w * P2.h // 4], float)
    mse = float((e * w).sum() / w.sum())
    d = os.path.join(out, "bin", clip["id"])
    os.makedirs(d, exist_ok=True)
    rel = os.path.join("bin", clip["id"], tag(cfg) + ".bin")
    with open(os.path.join(out, rel), "wb") as f:
        f.write(blob)
    return {"id": clip["id"], "set": clip["set"], "tag": tag(cfg), "tau": cfg["tau"],
            "kind": cfg.get("kind", "patch"),
            "q": cfg["q"], "mask_mode": cfg.get("mask_mode", "max"),
            "frames": n, "w": P2.w, "h": P2.h, "bytes": len(blob),
            "bpp": len(blob) * 8.0 / (n * P2.w * P2.h),
            "mse": mse, "mse_y": float(e[0]), "mse_u": float(e[1]), "mse_v": float(e[2]),
            "psnr": float(10 * np.log10(255 ** 2 / max(mse, 1e-9))),
            "ssim_y": float(np.mean([ladder.ssim_y(dec[t][0], frames[t][0])
                                     for t in range(0, n, max(1, n // 8))])),
            "ntiles": P2.ntiles, "n_mv": len(P2.mv), "n_dc": len(P2.dc),
            "n_pm": len(P2.pm), "bin": rel,
            "ops_text": pt.ops_text(P2),
            "seconds": round(time.time() - t0, 2)}


def work(a):
    clip, cfgs, out = a
    cv2.setNumThreads(1)
    rp = os.path.join(out, "rows", clip["id"] + ".jsonl")
    os.makedirs(os.path.dirname(rp), exist_ok=True)
    have = set()
    if os.path.exists(rp):
        for line in open(rp):
            try:
                have.add(json.loads(line)["tag"])
            except Exception:
                pass
    todo = [c for c in cfgs if tag(c) not in have]
    if not todo:
        return clip["id"], 0, None
    rows, err = [], None
    try:
        for cfg in todo:
            rows.append(encode_one(clip, cfg, out))
    except Exception:
        err = traceback.format_exc()
    with open(rp, "a") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    if err:
        with open(os.path.join(out, "errors.log"), "a") as f:
            f.write("%s\n%s\n" % (clip["id"], err))
    return clip["id"], len(rows), err


def budget_pairs(rows, budgets):
    """Per clip and budget, the program with the lowest MSE that fits."""
    by = {}
    for r in rows:
        by.setdefault(r["id"], []).append(r)
    out = []
    for cid, rs in by.items():
        for b in budgets:
            ok = [r for r in rs if r["bytes"] <= b]
            if not ok:
                continue
            best = min(ok, key=lambda r: r["mse"])
            out.append({"id": cid, "set": best["set"], "budget_bytes": b,
                        "tag": best["tag"], "bytes": best["bytes"], "mse": best["mse"],
                        "psnr": best["psnr"], "bpp": best["bpp"], "bin": best["bin"],
                        "frames": best["frames"], "w": best["w"], "h": best["h"]})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--clips", default="./data/omni_bench/yuv/clips.json")
    ap.add_argument("--out", default="./data/agent_data")
    ap.add_argument("--grid", default="core12", choices=list(GRIDS))
    ap.add_argument("--workers", type=int, default=180)
    ap.add_argument("--step", type=int, default=1)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--merge-only", action="store_true")
    ap.add_argument("--shuffle", action="store_true",
                    help="process clips in a seeded random order, so a partial run "
                         "is balanced across datasets")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    cfgs = GRIDS[args.grid]
    clips = json.load(open(args.clips))[::args.step]
    if args.shuffle:
        import random
        random.Random(12345).shuffle(clips)
    if args.limit:
        clips = clips[:args.limit]
    json.dump(clips, open(os.path.join(args.out, "clips_used.json"), "w"))
    print("clips %d, configs %d, pairs %d" % (len(clips), len(cfgs), len(clips) * len(cfgs)),
          flush=True)
    if not args.merge_only:
        t0 = time.time()
        with Pool(args.workers) as p:
            for k, (cid, nrows, err) in enumerate(
                    p.imap_unordered(work, [(c, cfgs, args.out) for c in clips], 1), 1):
                if err:
                    print("ERROR", cid, flush=True)
                if k % 200 == 0:
                    el = time.time() - t0
                    print("%d/%d  %.0f min, eta %.0f min"
                          % (k, len(clips), el / 60, el / k * (len(clips) - k) / 60), flush=True)
    rows = []
    for c in clips:
        rp = os.path.join(args.out, "rows", c["id"] + ".jsonl")
        if os.path.exists(rp):
            for line in open(rp):
                if line.strip():
                    rows.append(json.loads(line))
    with open(os.path.join(args.out, "programs.jsonl"), "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    bp = budget_pairs(rows, BUDGETS)
    with open(os.path.join(args.out, "budget_pairs.jsonl"), "w") as f:
        for r in bp:
            f.write(json.dumps(r) + "\n")
    per = {}
    for r in rows:
        per[r["set"]] = per.get(r["set"], 0) + 1
    done = len({r["id"] for r in rows})
    print(json.dumps({"programs": len(rows), "clips_with_programs": done,
                      "clips_requested": len(clips),
                      "budget_pairs": len(bp), "by_set": per,
                      "total_program_bytes": int(sum(r["bytes"] for r in rows))}, indent=1))


if __name__ == "__main__":
    main()

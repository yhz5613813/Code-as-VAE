"""Tests for the agent-data pipeline: text round-trip, reward agreement, splits."""
import glob
import json
import os
import sys

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
cv2.setNumThreads(1)
import ladder  # noqa: E402
import proglat as pl  # noqa: E402
import proglat_text as pt  # noqa: E402
import reward as R  # noqa: E402

FAILS = []


def check(name, ok, detail=""):
    if not ok:
        FAILS.append(name)
    print("%-56s %s  %s" % (name, "PASS" if ok else "FAIL", detail))


def main():
    data = sys.argv[1] if len(sys.argv) > 1 else "./data/agent_data"
    rows = []
    p = os.path.join(data, "programs.jsonl")
    if os.path.exists(p):
        rows = [json.loads(l) for l in open(p) if l.strip()]
    if not rows:
        for f in glob.glob(os.path.join(data, "rows", "*.jsonl"))[:40]:
            rows += [json.loads(l) for l in open(f) if l.strip()]
    check("found stored programs", len(rows) > 0, "%d rows" % len(rows))
    if not rows:
        return 1

    # 1. every stored binary parses as text and back to identical bytes
    bad = 0
    for r in rows[:: max(1, len(rows) // 60)]:
        blob = open(os.path.join(data, r["bin"]), "rb").read()
        t = pt.to_text(blob, "inline")
        if pt.from_text(t).to_bytes() != blob:
            bad += 1
    check("text round-trip is byte-identical", bad == 0, "%d failures" % bad)

    # 2. the reward reproduces the stored metrics
    clips = {c["id"]: c for c in json.load(open(os.path.join(data, "clips_used.json")))}
    worst_b = worst_m = 0
    n = 0
    for r in rows[:: max(1, len(rows) // 25)]:
        c = clips.get(r["id"])
        if not c:
            continue
        frames = R.load_frames(c["path"], c["w"], c["h"], c["n"])
        blob = open(os.path.join(data, r["bin"]), "rb").read()
        s = R.score(blob, frames)
        worst_b = max(worst_b, abs(s["bytes"] - r["bytes"]))
        worst_m = max(worst_m, abs(s["mse"] - r["mse"]) / max(r["mse"], 1e-9))
        n += 1
    check("reward bytes match the stored bytes", worst_b == 0, "max diff %d (n=%d)" % (worst_b, n))
    check("reward MSE matches the stored MSE", worst_m < 1e-6, "max rel diff %.2e" % worst_m)

    # 3. the ops-only view is the short one, and a program without arrays is rejected
    r0 = rows[0]
    blob = open(os.path.join(data, r0["bin"]), "rb").read()
    full = pt.to_text(blob, "inline")
    ops = pt.ops_text(pl.Program.from_bytes(blob))
    check("ops view is much shorter than the inline view",
          len(ops) < len(full) / 5, "%d vs %d chars" % (len(ops), len(full)))
    c0 = clips[r0["id"]]
    fr0 = R.load_frames(c0["path"], c0["w"], c0["h"], c0["n"])
    s = R.score(pt.to_text(blob, "none"), fr0)
    check("a program without its arrays is rejected", not s["valid"], s["reason"][:60])

    # 4. malformed candidates are rejected with a reason, never crash
    for bad_text in ("", "proglat 2", full.replace("op 0 ", "op 5 "),
                     full.replace("frames %d" % r0["frames"], "frames 3"),
                     full[: len(full) // 2]):
        s = R.score(bad_text, fr0)
        if s["valid"]:
            check("malformed candidate rejected: %r" % bad_text[:20], False)
            break
    else:
        check("malformed candidates are rejected with a reason", True)

    # 5. budget logic
    b = r0["bytes"]
    s_in = R.score(blob, fr0, budget=b)
    s_out = R.score(blob, fr0, budget=max(1, b // 2))
    check("within_budget is correct", s_in["within_budget"] and not s_out["within_budget"])
    check("over-budget reward is worse than in-budget",
          s_out["reward_constrained"] < s_in["reward_constrained"],
          "%.2f vs %.2f" % (s_out["reward_constrained"], s_in["reward_constrained"]))

    # 6. splits are disjoint by video
    sp = os.path.join(data, "splits.json")
    if os.path.exists(sp):
        S = json.load(open(sp))
        tv = {t["video"] for t in S["train"]}
        vv = {t["video"] for t in S["val"]}
        ov = {t["video"] for t in S["ood_val"]}
        check("splits disjoint by video", not (tv & vv) and not (tv & ov) and not (vv & ov),
              "%d/%d/%d videos" % (len(tv), len(vv), len(ov)))
        ids = {t["id"] for t in S["train"] + S["val"] + S["ood_val"]}
        check("every encoded clip is in exactly one split",
              ids == set(clips), "%d vs %d" % (len(ids), len(clips)))
        mmeb = [t for t in S["train"] + S["val"] + S["ood_val"] if t["id"].startswith("omni_")]
        if mmeb:
            check("all MMEB-derived clips tagged with their eval rows",
                  all(t["mmeb_eval_rows"] for t in mmeb), "%d clips" % len(mmeb))

    # 7. synthetic samples decode to their stored frames exactly
    sy = os.path.join(data, "synth", "programs.jsonl")
    if os.path.exists(sy):
        srows = [json.loads(l) for l in open(sy)][:40]
        worst = 0
        for r in srows:
            blob = open(os.path.join(data, "synth", r["bin"]), "rb").read()
            dec = pl.decode(pl.Program.from_bytes(blob))
            fr = R.load_frames(os.path.join(data, "synth", r["frames_path"]), r["w"], r["h"],
                               r["frames"])
            for a, b_ in zip(dec, fr):
                for x, y in zip(a, b_):
                    worst = max(worst, int(np.abs(x.astype(np.int16) - y).max()))
        check("synthetic frames are exactly what the program renders", worst == 0,
              "max abs diff %d (n=%d)" % (worst, len(srows)))

    # 8. trajectories: alignment, refresh consistency, strict CoT non-leakage, splits
    tj = os.path.join(data, "traj", "traj_qwen4.jsonl")
    tm = os.path.join(data, "traj", "traj_meta.jsonl")
    if os.path.exists(tj) and os.path.exists(tm):
        import qwen4_cot as Q
        qrows = [json.loads(l) for l in open(tj)]
        mrows = [json.loads(l) for l in open(tm)]
        check("traj_qwen4 and traj_meta aligned in count", len(qrows) == len(mrows),
              "%d vs %d" % (len(qrows), len(mrows)))
        bad_align = sum(
            1 for r, m in zip(qrows, mrows)
            if m["clip"] not in r["images"][0] or ("/%04d.jpg" % m["frame"]) not in r["images"][0]
        )
        check("traj_qwen4 aligned 1-to-1 with traj_meta", bad_align == 0,
              "%d mismatches" % bad_align)
        bad_hot = sum(
            1 for m in mrows if m["frame"] > 0
            for s in m["steps"]
            if s["action"].startswith("refresh(") and s["hot_before"] != int(s["action"][8:-1])
        )
        check("refresh count matches hot_before on t>0", bad_hot == 0,
              "%d mismatches" % bad_hot)
        bad_leak = 0
        for r, m in zip(qrows[::max(1, len(qrows) // 500)], mrows[::max(1, len(mrows) // 500)]):
            info = Q.parse(r, m)
            msgs = r["messages"]
            asst_idx = [k for k, msg in enumerate(msgs) if msg["role"] == "assistant"]
            for turn, mi in zip(info["turns"], asst_idx):
                seen = "\n".join(msg["content"] for msg in msgs[:mi])
                th = msgs[mi]["content"].split("Action:", 1)[0].replace("Thought:", "").strip()
                got, _why = Q.validate(th, seen, turn["action"], turn["post"])
                if got is None:
                    bad_leak += 1
        check("qwen4 CoT passes strict student-history non-leakage", bad_leak == 0,
              "%d failures" % bad_leak)

    print("\n%s" % ("ALL PASS" if not FAILS else "FAILURES: %s" % FAILS))
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main())

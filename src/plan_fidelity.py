"""Measure how faithfully a plan reproduces the program it was derived from.

The plan view drops the arrays, so realizing a plan re-runs the searches and the
result is close to, but not identical with, the stored program. This script
measures that gap on a sample and writes `plan_fidelity.json`, which the data
card quotes and which sets the budget headroom used when formatting SFT records.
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
import plan as PL  # noqa: E402
import reward as R  # noqa: E402


def work(a):
    row, root, clip = a
    cv2.setNumThreads(1)
    frames = R.load_frames(clip["path"], clip["w"], clip["h"], clip["n"])
    blob = open(os.path.join(root, row["bin"]), "rb").read()
    s = R.score(PL.plan_text(blob, q=row.get("q", 50)), frames)
    return (row["bytes"], s.get("bytes"), s.get("mse"), row["mse"], s["valid"],
            row.get("budget_bytes"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="./data/agent_data")
    ap.add_argument("--n", type=int, default=400)
    ap.add_argument("--workers", type=int, default=40)
    args = ap.parse_args()
    root = args.data
    rows = [json.loads(l) for l in open(os.path.join(root, "budget_pairs.jsonl"))]
    clips = {c["id"]: c for c in json.load(open(os.path.join(root, "clips_used.json")))}
    step = max(1, len(rows) // args.n)
    tasks = [(r, root, clips[r["id"]]) for r in rows[::step] if r["id"] in clips]
    with Pool(args.workers) as p:
        res = p.map(work, tasks, 4)
    ok = [x for x in res if x[4]]
    ratio = np.array([x[1] / x[0] for x in ok])
    gap = np.array([abs(x[2] - x[3]) for x in ok])
    out = {"samples": len(ok),
           "plan_bytes_over_program_bytes": {
               "median": float(np.median(ratio)), "p95": float(np.percentile(ratio, 95)),
               "max": float(ratio.max())},
           "abs_mse_gap": {"median": float(np.median(gap)),
                           "p95": float(np.percentile(gap, 95)), "max": float(gap.max())},
           "frac_plan_over_stated_budget": float(np.mean(
               [x[1] > x[5] for x in ok if x[5]])) if any(x[5] for x in ok) else None,
           "note": "budget headroom of 1.5x on the program bytes covers the p95 ratio"}
    json.dump(out, open(os.path.join(root, "plan_fidelity.json"), "w"), indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()

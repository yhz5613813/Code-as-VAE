"""Plan-space metrics: what a plan actually costs when it is realized.

The plan view is a lossy description of a program (a refresh count is not the
same as the teacher's threshold mask), so the honest numbers for training are the
ones measured on the *realized plan*. This script

  1. writes the plan text of every stored program and scores it, and
  2. rebuilds the budget-conditioned pairs in plan space: per clip and byte
     budget, the plan with the lowest realized MSE that fits.

Outputs `programs_plan.jsonl` and `budget_pairs_plan.jsonl` next to the corpus.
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

BUDGETS = [4096, 8192, 16384, 32768, 65536, 131072, 262144, 524288]


def work(a):
    row, root, clip = a
    cv2.setNumThreads(1)
    try:
        frames = R.load_frames(clip["path"], clip["w"], clip["h"], clip["n"])
        blob = open(os.path.join(root, row["bin"]), "rb").read()
        ptxt = PL.plan_text(blob, q=row.get("q", 50))
        s = R.score(ptxt, frames)
    except Exception as e:
        return dict(row, plan_text="", plan_valid=False,
                    plan_reason="%s: %s" % (type(e).__name__, str(e)[:120]))
    return dict(row, plan_text=ptxt, plan_valid=bool(s["valid"]),
                plan_bytes=s.get("bytes"), plan_bpp=s.get("bpp"),
                plan_mse=s.get("mse"), plan_psnr=s.get("psnr"),
                plan_reason=s.get("reason", ""))


def plan_pairs(rows, budgets):
    by = {}
    for r in rows:
        if r.get("plan_valid"):
            by.setdefault(r["id"], []).append(r)
    out = []
    for cid, rs in by.items():
        for b in budgets:
            ok = [r for r in rs if r["plan_bytes"] <= b]
            if not ok:
                continue
            best = min(ok, key=lambda r: r["plan_mse"])
            out.append({"id": cid, "set": best["set"], "budget_bytes": b,
                        "tag": best["tag"], "kind": best.get("kind", "patch"),
                        "frames": best["frames"], "w": best["w"], "h": best["h"],
                        "bin": best["bin"], "plan_text": best["plan_text"],
                        "plan_bytes": best["plan_bytes"], "plan_bpp": best["plan_bpp"],
                        "plan_mse": best["plan_mse"], "plan_psnr": best["plan_psnr"],
                        "program_bytes": best["bytes"], "program_mse": best["mse"]})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="./data/agent_data")
    ap.add_argument("--workers", type=int, default=60)
    ap.add_argument("--step", type=int, default=1)
    args = ap.parse_args()
    root = args.data
    rows = [json.loads(l) for l in open(os.path.join(root, "programs.jsonl"))]
    rows = rows[::args.step]
    clips = {c["id"]: c for c in json.load(open(os.path.join(root, "clips_used.json")))}
    tasks = [(r, root, clips[r["id"]]) for r in rows if r["id"] in clips]
    with Pool(args.workers) as p:
        out = p.map(work, tasks, 8)
    with open(os.path.join(root, "programs_plan.jsonl"), "w") as f:
        for r in out:
            f.write(json.dumps(r) + "\n")
    pairs = plan_pairs(out, BUDGETS)
    with open(os.path.join(root, "budget_pairs_plan.jsonl"), "w") as f:
        for r in pairs:
            f.write(json.dumps(r) + "\n")
    valid = [r for r in out if r.get("plan_valid")]
    ratio = np.array([r["plan_bytes"] / r["bytes"] for r in valid])
    dmse = np.array([abs(r["plan_mse"] - r["mse"]) for r in valid])
    print(json.dumps({"rows": len(out), "plan_valid": len(valid),
                      "plan_pairs": len(pairs),
                      "plan_bytes_over_program_bytes": {
                          "median": float(np.median(ratio)),
                          "p95": float(np.percentile(ratio, 95))},
                      "abs_mse_gap": {"median": float(np.median(dmse)),
                                      "p95": float(np.percentile(dmse, 95))}}, indent=1))


if __name__ == "__main__":
    main()

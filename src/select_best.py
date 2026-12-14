"""Rejection sampling: score candidate programs and keep the best per clip.

Input is a jsonl of candidates ({id, program, budget?}) where `program` is the
text a model emitted or a path to a binary. Output is the scored jsonl plus an
SFT jsonl of the winners, with a flag for whether a winner beat the teacher.

This closes the loop without a GPU: a generator (any model, any sampler) writes
candidates, this script scores them with the exact reward and selects.
"""
import argparse
import json
import os
import sys
from multiprocessing import Pool

import cv2

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import reward as R  # noqa: E402


def _work(a):
    cand, clip, budget = a
    cv2.setNumThreads(1)
    frames = R.load_frames(clip["path"], clip["w"], clip["h"], clip["n"])
    s = R.score(cand, frames, budget)
    s["id"] = clip["id"]
    s["budget"] = budget
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--candidates", required=True)
    ap.add_argument("--clips", default="./data/agent_data/clips_used.json")
    ap.add_argument("--teacher", default="./data/agent_data/budget_pairs.jsonl")
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=64)
    ap.add_argument("--plans", action="store_true",
                    help="candidates are plans rather than programs (auto-detected "
                         "by the 'plan' prefix either way)")
    args = ap.parse_args()

    clips = {c["id"]: c for c in json.load(open(args.clips))}
    tasks, skipped = [], 0
    for line in open(args.candidates):
        if not line.strip():
            continue
        r = json.loads(line)
        c = clips.get(r["id"])
        if not c:
            skipped += 1
            continue
        prog = r.get("program")
        if isinstance(prog, str) and os.path.exists(prog):
            prog = open(prog, "rb").read()
        tasks.append((prog, c, r.get("budget")))
    with Pool(args.workers) as p:
        scored = p.map(_work, tasks, 8)

    teacher = {}
    if os.path.exists(args.teacher):
        for l in open(args.teacher):
            r = json.loads(l)
            teacher[(r["id"], r.get("budget_bytes"))] = r

    best = {}
    for s in scored:
        if not s["valid"]:
            continue
        key = (s["id"], s["budget"])
        cur = best.get(key)
        if cur is None or s["mse"] < cur["mse"]:
            best[key] = s

    wins = beats = 0
    with open(args.out, "w") as f:
        for key, s in best.items():
            t = teacher.get(key)
            rec = {"id": s["id"], "budget_bytes": s["budget"], "bytes": s["bytes"],
                   "mse": s["mse"], "psnr": s["psnr"], "reward": s["reward_constrained"],
                   "teacher_bytes": t["bytes"] if t else None,
                   "teacher_mse": t["mse"] if t else None,
                   "beats_teacher": bool(t and s["mse"] < t["mse"])}
            wins += 1
            beats += rec["beats_teacher"]
            f.write(json.dumps(rec) + "\n")
    valid = sum(1 for s in scored if s["valid"])
    print(json.dumps({"candidates": len(scored), "valid": valid,
                      "invalid": len(scored) - valid, "clips_with_a_winner": wins,
                      "winners_beating_the_teacher": beats, "skipped_unknown_clip": skipped,
                      "invalid_reasons": sorted({s["reason"] for s in scored
                                                if not s["valid"]})[:5]}, indent=1))


if __name__ == "__main__":
    main()

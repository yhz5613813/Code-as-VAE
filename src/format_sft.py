"""Turn the corpus into chat-style SFT records for a multimodal trainer.

Formats
  llamafactory  {"messages": [...], "images": [paths]}      (LLaMA-Factory)
  swift         {"messages": [...], "images": [paths]}      (ms-swift)
  plain         {"prompt": str, "target": str, "images": [paths], "meta": {...}}

Views of the target program
  plan    choices and global parameters only (about 2 kB for 64 frames); the
          arrays are produced by the deterministic tool `plan.realize`, so the
          output is scoreable with `plan.score_plan`
  ops     the per-frame instruction list, with array slot indices
  refs    ops plus the names of the side files holding the arrays
  inline  the whole program, arrays included (tens of kB; needs long context)

Frames are subsampled to --max-frames (evenly spaced) because a 64-frame clip is
13k+ image tokens; the target still covers every frame.
"""
import argparse
import json
import os
import random
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import plan as PL  # noqa: E402
import proglat as pl  # noqa: E402
import proglat_text as pt  # noqa: E402

SYSTEM = (
    "You write programs for a video interpreter. The program has one op per frame. "
    "An op names a source (a keyframe texture k, or an earlier frame r) and a chain of "
    "primitives: a global affine warp a, a per-16x16 motion field m, a blur s, a luma "
    "gain/bias g, a per-block luma offset d, and p, which pastes texture tiles from an "
    "atlas over the macroblocks whose mask bit is set. The interpreter executes the ops "
    "in order and the result must match the clip."
)


def frame_paths(d, cid, n, max_frames):
    step = max(1, n // max_frames)
    idx = list(range(0, n, step))[:max_frames]
    return [os.path.join(d, "frames", cid, "%04d.jpg" % i) for i in idx], idx


def target_text(root, row, view):
    if view == "ops":
        return row["ops_text"]
    blob = open(os.path.join(root, row["bin"]), "rb").read()
    if view == "plan":
        return PL.plan_text(blob, q=row.get("q", 50))
    return pt.to_text(blob, "refs" if view == "refs" else "inline")


LADDER = [4096, 8192, 16384, 32768, 65536, 131072, 262144, 524288, 1048576]


def stated_budget(row, headroom):
    want = max(row.get("budget_bytes", row["bytes"]), row["bytes"] * headroom)
    for b in LADDER:
        if b >= want:
            return b
    return int(want)


def make_record(root, row, view, max_frames, fmt, budget=None, headroom=1.6):
    cid = row["id"]
    imgs, idx = frame_paths(root, cid, row["frames"], max_frames)
    if budget is None:
        budget = stated_budget(row, headroom)
    user = ("<image>" * len(imgs) +
            "\nThese are %d of the %d frames of a %dx%d clip (frames %s). "
            "Write a program of at most %d bytes that reproduces all %d frames."
            % (len(imgs), row["frames"], row["w"], row["h"],
               ", ".join(str(i) for i in idx[:6]) + (", ..." if len(idx) > 6 else ""),
               budget, row["frames"]))
    tgt = target_text(root, row, view)
    meta = {"id": cid, "set": row.get("set"), "bytes": row["bytes"],
            "budget_bytes": budget, "mse": row["mse"], "frames": row["frames"],
            "view": view, "images": len(imgs)}
    if fmt == "plain":
        return {"prompt": SYSTEM + "\n\n" + user, "target": tgt, "images": imgs,
                "meta": meta}
    return {"messages": [{"role": "system", "content": SYSTEM},
                         {"role": "user", "content": user},
                         {"role": "assistant", "content": tgt}],
            "images": imgs, "meta": meta}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="./data/agent_data")
    ap.add_argument("--stage", default="real", choices=("real", "budget", "synth"))
    ap.add_argument("--view", default="plan", choices=("plan", "ops", "refs", "inline"))
    ap.add_argument("--format", default="llamafactory",
                    choices=("llamafactory", "swift", "plain"))
    ap.add_argument("--max-frames", type=int, default=16)
    ap.add_argument("--split", default="", help="train | val | ood_val (real/budget only)")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--budget-headroom", type=float, default=1.6,
                    help="the stated budget is raised to the next ladder value above "
                         "bytes*headroom, because a realized plan can be larger than "
                         "the program it was derived from")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    root = args.data
    if args.stage == "synth":
        rows = [json.loads(l) for l in open(os.path.join(root, "synth", "programs.jsonl"))]
        root = os.path.join(root, "synth")
        for r in rows:
            r["bin"] = r["bin"]
    elif args.stage == "budget":
        rows = [json.loads(l) for l in open(os.path.join(root, "budget_pairs.jsonl"))]
        byid = {}
        for l in open(os.path.join(root, "programs.jsonl")):
            r = json.loads(l)
            byid[(r["id"], r["tag"])] = r
        rows = [dict(byid[(r["id"], r["tag"])], budget_bytes=r["budget_bytes"])
                for r in rows if (r["id"], r["tag"]) in byid]
    else:
        rows = [json.loads(l) for l in open(os.path.join(root, "programs.jsonl"))]

    if args.split:
        sp = json.load(open(os.path.join(args.data, "splits.json")))
        keep = {t["id"] for t in sp[args.split]}
        rows = [r for r in rows if r["id"] in keep]
    random.Random(args.seed).shuffle(rows)
    if args.limit:
        rows = rows[:args.limit]

    n = 0
    with open(args.out, "w") as f:
        for r in rows:
            try:
                rec = make_record(root, r, args.view, args.max_frames, args.format,
                                  r.get("budget_bytes"), args.budget_headroom)
            except FileNotFoundError:
                continue
            if args.format != "plain":
                rec.pop("meta", None) if args.format == "llamafactory" else None
            f.write(json.dumps(rec) + "\n")
            n += 1
    tl = [len(json.loads(l).get("target", json.loads(l)["messages"][-1]["content"]))
          for l in open(args.out)][:2000]
    print(json.dumps({"records": n, "stage": args.stage, "view": args.view,
                      "format": args.format, "max_frames": args.max_frames,
                      "target_chars_median": int(np.median(tl)) if tl else 0,
                      "target_chars_p90": int(np.percentile(tl, 90)) if tl else 0}))


if __name__ == "__main__":
    main()

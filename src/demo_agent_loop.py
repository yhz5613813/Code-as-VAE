"""A worked example of the loop: prompt -> candidate -> exact reward.

Run it to see what the model will be asked to do and what it gets back:

    python3 demo_agent_loop.py [clip_id]

It prints the prompt, the teacher's program (ops view), the reward for the
teacher's program, and the rewards for a few corrupted variants, so the reward
signal is visible before any training happens.
"""
import json
import os
import re
import sys

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
cv2.setNumThreads(1)
import plan as PL  # noqa: E402
import proglat as pl  # noqa: E402
import proglat_text as pt  # noqa: E402
import reward as R  # noqa: E402

DATA = "./data/agent_data"


def main():
    cid = sys.argv[1] if len(sys.argv) > 1 else None
    rows = [json.loads(l) for l in open(os.path.join(DATA, "programs.jsonl"))]
    if cid:
        rows = [r for r in rows if r["id"] == cid]
    # a mid-rate program, so both directions of the reward are visible
    rows.sort(key=lambda r: abs(np.log(r["bpp"] / 0.15)))
    r = rows[0]
    clips = {c["id"]: c for c in json.load(open(os.path.join(DATA, "clips_used.json")))}
    c = clips[r["id"]]
    frames = R.load_frames(c["path"], c["w"], c["h"], c["n"])
    blob = open(os.path.join(DATA, r["bin"]), "rb").read()
    budget = int(r["bytes"] * 1.5)

    print("clip      %s  (%s, %d frames, %dx%d)"
          % (r["id"], r["set"], r["frames"], r["w"], r["h"]))
    print("frames    %s/frames/%s/0000.jpg ..." % (DATA, r["id"]))
    print("budget    %d bytes\n" % budget)
    ops = r["ops_text"].splitlines()
    print("prompt (abridged):")
    print("  Write a program of at most %d bytes that reproduces all %d frames.\n" % (
        budget, r["frames"]))
    print("target, ops view (%d lines, %d chars):" % (len(ops), len(r["ops_text"])))
    for l in ops[:6]:
        print("   " + l)
    if len(ops) > 6:
        print("   ... %d more" % (len(ops) - 6))
    ptxt = PL.plan_text(blob, q=r["q"])
    print("\ntarget, plan view (%d chars) — the recommended one:" % len(ptxt))
    for l in ptxt.splitlines()[:8]:
        print("   " + l)

    print("\nrewards")
    base = R.score(blob, frames, budget)
    print("  %-34s bytes %7d  mse %7.2f  psnr %5.2f  constrained %9.2f  rd %8.2f"
          % ("teacher program", base["bytes"], base["mse"], base["psnr"],
             base["reward_constrained"], base["reward_rd"]))

    txt = pt.to_text(blob, "inline")

    def drop_field(text, field):
        """Remove one field from every op line, leaving the program valid."""
        out = []
        for l in text.splitlines():
            if l.startswith("op "):
                l = re.sub(r" %s=\S+" % field, "", l)
            out.append(l)
        return "\n".join(out)

    variants = [("same program as text", txt),
                ("drop every per-block offset", drop_field(txt, "d")),
                ("drop every texture refresh", drop_field(txt, "p")),
                ("drop every motion field", drop_field(txt, "m")),
                ("truncated text", txt[: len(txt) // 2]),
                ("not a program", "print('hello')")]
    sp = PL.score_plan(ptxt, frames, budget)
    print("  %-34s bytes %7d  mse %7.2f  psnr %5.2f  constrained %9.2f  rd %8.2f"
          % ("teacher plan, realized", sp["bytes"], sp["mse"], sp["psnr"],
             sp["reward_constrained"], sp["reward_rd"]))
    for name, t in variants:
        s = R.score(t, frames, budget)
        if s["valid"]:
            print("  %-34s bytes %7d  mse %7.2f  psnr %5.2f  constrained %9.2f  rd %8.2f"
                  % (name, s["bytes"], s["mse"], s["psnr"], s["reward_constrained"],
                     s["reward_rd"]))
        else:
            print("  %-34s INVALID: %s" % (name, s["reason"][:60]))


if __name__ == "__main__":
    main()

"""Rendered clips: procedurally generated content, to be encoded by the teacher.

This is the middle of the curriculum. The frames are simple (shapes, UI, charts,
particles, sprites, text), so the teacher's plan is short and faithful, and the
model sees easy visual content with a target it can actually produce. The pure
synthetic set cannot do this: its motion and offset arrays are random rather than
searched, so a plan cannot reproduce it.
"""
import argparse
import json
import os
import sys

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import synth_family as SF  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="./data/agent_data_rendered")
    ap.add_argument("--per-family", type=int, default=100)
    ap.add_argument("--frames", type=int, default=64)
    args = ap.parse_args()
    os.makedirs(os.path.join(args.out, "yuv"), exist_ok=True)
    clips = []
    for fam in sorted(SF.FAMS):
        for seed in range(args.per_family):
            frames, _params = SF.build(fam, seed)
            frames = frames[:args.frames]
            cid = "rend_%s_%03d" % (fam, seed)
            path = os.path.join(args.out, "yuv", cid + ".yuv")
            with open(path, "wb") as f:
                for img in frames:
                    f.write(cv2.cvtColor(img, cv2.COLOR_BGR2YUV_I420).reshape(-1).tobytes())
            clips.append({"id": cid, "set": "rendered_" + fam, "path": path,
                          "w": SF.W, "h": SF.H, "n": len(frames)})
        print(fam, args.per_family, flush=True)
    json.dump(clips, open(os.path.join(args.out, "clips.json"), "w"), indent=1)
    print("total", len(clips))


if __name__ == "__main__":
    main()

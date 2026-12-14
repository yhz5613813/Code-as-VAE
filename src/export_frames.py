"""Export each clip's frames as JPEGs, for trainers that want images.

Writes <out>/frames/<clip_id>/0000.jpg ... and a manifest. The raw I420 files stay
the reference for scoring; the JPEGs are only the model's input view.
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
import proglat as pl  # noqa: E402


def one(a):
    c, out, q = a
    cv2.setNumThreads(1)
    fb = c["w"] * c["h"] * 3 // 2
    raw = np.fromfile(c["path"], np.uint8)
    raw = raw[:len(raw) // fb * fb].reshape(-1, fb)[:c["n"]]
    d = os.path.join(out, "frames", c["id"])
    os.makedirs(d, exist_ok=True)
    for t, f in enumerate(raw):
        i420 = f.reshape(c["h"] * 3 // 2, c["w"])
        bgr = cv2.cvtColor(i420, cv2.COLOR_YUV2BGR_I420)
        cv2.imwrite(os.path.join(d, "%04d.jpg" % t), bgr,
                    [int(cv2.IMWRITE_JPEG_QUALITY), q])
    return {"id": c["id"], "set": c["set"], "frames": len(raw), "w": c["w"], "h": c["h"],
            "dir": os.path.join("frames", c["id"]), "source": c["path"]}


def one_synth(a):
    r, out, q = a
    cv2.setNumThreads(1)
    fb = r["w"] * r["h"] * 3 // 2
    raw = np.fromfile(os.path.join(out, r["frames_path"]), np.uint8)
    raw = raw[:len(raw) // fb * fb].reshape(-1, fb)
    d = os.path.join(out, "frames", r["id"])
    os.makedirs(d, exist_ok=True)
    for t, f in enumerate(raw):
        bgr = cv2.cvtColor(f.reshape(r["h"] * 3 // 2, r["w"]), cv2.COLOR_YUV2BGR_I420)
        cv2.imwrite(os.path.join(d, "%04d.jpg" % t), bgr,
                    [int(cv2.IMWRITE_JPEG_QUALITY), q])
    return {"id": r["id"], "set": "synthetic", "frames": len(raw), "w": r["w"],
            "h": r["h"], "dir": os.path.join("frames", r["id"])}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--clips", default="./data/agent_data/clips_used.json")
    ap.add_argument("--out", default="./data/agent_data")
    ap.add_argument("--quality", type=int, default=92)
    ap.add_argument("--workers", type=int, default=120)
    ap.add_argument("--synth", action="store_true",
                    help="export the synthetic samples instead of the real clips")
    args = ap.parse_args()
    if args.synth:
        rows = [json.loads(l) for l in open(os.path.join(args.out, "programs.jsonl"))]
        with Pool(args.workers) as p:
            rows = list(p.imap(one_synth, [(r, args.out, args.quality) for r in rows], 16))
        with open(os.path.join(args.out, "frames_manifest.jsonl"), "w") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")
        print(json.dumps({"clips": len(rows), "frames": int(sum(r["frames"] for r in rows))}))
        return
    clips = json.load(open(args.clips))
    with Pool(args.workers) as p:
        rows = list(p.imap(one, [(c, args.out, args.quality) for c in clips], 16))
    with open(os.path.join(args.out, "frames_manifest.jsonl"), "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    print(json.dumps({"clips": len(rows), "frames": int(sum(r["frames"] for r in rows))}))


if __name__ == "__main__":
    main()

"""Program latent vs an actual MP4 file, at matched quality.

For each clip: take the teacher's program at a mid operating point, then search
the x264 CRF whose decoded PSNR matches it, encode that as a real .mp4 (with the
container and the encoder's SEI, i.e. what you would actually ship), and compare
sizes. Also reports the container overhead, so the comparison is not confused by
the difference between a raw elementary stream and a file on disk.
"""
import argparse
import json
import os
import subprocess
import sys
from multiprocessing import Pool

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import reward as R  # noqa: E402

FF = "/data/miniconda3/envs/env-3.11.13/lib/python3.11/site-packages/imageio_ffmpeg/binaries/ffmpeg-linux-x86_64-v9.0.2"


def enc(path, w, h, n, crf, out, mp4):
    args = [FF, "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "yuv420p",
            "-s", "%dx%d" % (w, h), "-r", "8", "-i", path, "-frames:v", str(n),
            "-c:v", "libx264", "-crf", str(crf), "-preset", "medium",
            "-tune", "psnr", "-pix_fmt", "yuv420p"]
    if not mp4:
        args += ["-bsf:v", "filter_units=remove_types=6", "-f", "h264"]
    args += [out]
    subprocess.run(args, check=True)
    return os.path.getsize(out)


def dec_psnr(mp4, w, h, n, src):
    d = subprocess.run([FF, "-v", "error", "-i", mp4, "-f", "rawvideo",
                        "-pix_fmt", "yuv420p", "-"], capture_output=True).stdout
    fb = w * h * 3 // 2
    rec = np.frombuffer(d, np.uint8)
    k = min(n, len(rec) // fb)
    a = np.fromfile(src, np.uint8)[:k * fb].astype(np.float64)
    b = rec[:k * fb].astype(np.float64)
    mse = float(((a - b) ** 2).mean())
    return 10 * np.log10(255 ** 2 / max(mse, 1e-9))


def one(a):
    clip, prog_bytes, prog_psnr, tmp = a
    cv2.setNumThreads(1)
    w, h, n = clip["w"], clip["h"], clip["n"]
    best = None
    lo, hi = 8, 51
    for _ in range(7):
        mid = (lo + hi) // 2
        out = os.path.join(tmp, "%s_crf%d.mp4" % (clip["id"][:40], mid))
        sz = enc(clip["path"], w, h, n, mid, out, True)
        p = dec_psnr(out, w, h, n, clip["path"])
        if best is None or abs(p - prog_psnr) < abs(best[1] - prog_psnr):
            best = (mid, p, sz, out)
        if p > prog_psnr:
            lo = mid + 1
        else:
            hi = mid - 1
        if lo > hi:
            break
    crf, psnr, mp4_bytes, out = best
    raw_bytes = enc(clip["path"], w, h, n, crf, out + ".h264", False)
    os.remove(out)
    os.remove(out + ".h264")
    return {"id": clip["id"], "set": clip["set"], "program_bytes": prog_bytes,
            "program_psnr": prog_psnr, "x264_crf": crf, "mp4_psnr": psnr,
            "mp4_bytes": mp4_bytes, "h264_bytes": raw_bytes,
            "ratio_program_over_mp4": prog_bytes / mp4_bytes,
            "container_overhead": mp4_bytes - raw_bytes}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="./data/agent_data")
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--tau", type=int, default=64)
    ap.add_argument("--q", type=int, default=50)
    ap.add_argument("--workers", type=int, default=40)
    args = ap.parse_args()
    clips = {c["id"]: c for c in json.load(open(os.path.join(args.data, "clips_used.json")))}
    rows = [json.loads(l) for l in open(os.path.join(args.data, "programs.jsonl"))]
    want = "t%04d_q%02d_max" % (args.tau, args.q)
    sel = [r for r in rows if r["tag"] == want and r["id"] in clips]
    sel.sort(key=lambda r: r["id"])
    step = max(1, len(sel) // args.n)
    sel = sel[::step][:args.n]
    tmp = "/tmp/vs_mp4"
    os.makedirs(tmp, exist_ok=True)
    tasks = [(clips[r["id"]], r["bytes"], r["psnr"], tmp) for r in sel]
    with Pool(args.workers) as p:
        res = p.map(one, tasks, 4)
    ratio = np.array([r["ratio_program_over_mp4"] for r in res])
    over = np.array([r["container_overhead"] for r in res])
    out = {"clips": len(res), "operating_point": {"tau": args.tau, "q": args.q},
           "program_bytes_median": float(np.median([r["program_bytes"] for r in res])),
           "mp4_bytes_median": float(np.median([r["mp4_bytes"] for r in res])),
           "ratio_program_over_mp4": {"median": float(np.median(ratio)),
                                      "p10": float(np.percentile(ratio, 10)),
                                      "p90": float(np.percentile(ratio, 90))},
           "container_overhead_bytes": {"median": float(np.median(over)),
                                        "as_fraction_of_mp4": float(
                                            np.median(over / np.array([r["mp4_bytes"] for r in res])))},
           "psnr_gap_db": {"median": float(np.median([r["program_psnr"] - r["mp4_psnr"]
                                                      for r in res]))},
           "clips_where_program_is_smaller": int((ratio < 1).sum())}
    json.dump({"summary": out, "per_clip": res},
              open(os.path.join(args.data, "vs_mp4.json"), "w"), indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()

"""Benchmark sweep: program-latent ladder vs H.264/HEVC/AV1/MJPEG.

One JSON per (clip, method, configuration) under --out, skipped when present.
Tasks are (clip, group) so a failure costs only that group. Rate is measured in
bits per pixel of the raw stream (container headers excluded wherever possible).
"""
import argparse
import json
import os
import subprocess
import sys
import time
import traceback

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
cv2.setNumThreads(1)

import ladder  # noqa: E402
import proglat as pl  # noqa: E402

FF = "/data/miniconda3/envs/env-3.11.13/lib/python3.11/site-packages/imageio_ffmpeg/binaries/ffmpeg-linux-x86_64-v9.0.2"

KEY_GRID = [dict(kind="key", level=0, K=k, q=q) for k in (1, 2, 4, 8, 16, 32) for q in (25, 50, 75)]
for lvl, ks in ((1, (2, 4, 8, 16)), (2, (2, 4, 8, 16)), (3, (2, 4, 8)), (4, (2, 4, 8))):
    KEY_GRID += [dict(kind="key", level=lvl, K=k, q=q) for k in ks for q in (25, 50, 75)]

PATCH_GRID = ([dict(kind="patch", mv=False, dc=False, tau=t, q=q)
               for t in (25, 50, 100, 200, 400, 800) for q in (25, 50, 75)]
              + [dict(kind="patch", mv=True, dc=False, tau=t, q=q)
                 for t in (50, 150, 400) for q in (50,)]
              + [dict(kind="patch", mv=True, dc=True, tau=t, q=q)
                 for t in (25, 50, 100, 200, 400, 800) for q in (25, 50, 75)])

# best rung only, for corpora too large for the whole ladder
CORE_GRID = [dict(kind="patch", mv=True, dc=True, tau=t, q=q)
             for t in (50, 200, 800) for q in (25, 50, 75)]

HL_QPS = (20, 26, 32, 38, 44, 51)
X264_CRFS = (18, 22, 26, 30, 34, 38, 44, 48, 51)
X265_CRFS = (18, 24, 30, 36, 42, 48, 51)
AV1_CRFS = (20, 28, 36, 44, 52, 60)
MJPEG_QS = (2, 4, 8, 14, 22, 31)


def tag(cfg):
    if cfg.get("kind", "key") == "key":
        return "L%d_K%d_q%d" % (cfg["level"], cfg["K"], cfg["q"])
    return "P%d%d_tau%d_q%d" % (int(cfg["mv"]), int(cfg["dc"]), cfg["tau"], cfg["q"])


def load(path, w, h, n):
    fb = w * h * 3 // 2
    raw = np.fromfile(path, np.uint8)
    raw = raw[:len(raw) // fb * fb].reshape(-1, fb)[:n]
    return [pl.from_canvas(f.reshape(h * 3 // 2, w), w, h) for f in raw]


def planes_to_canvas(ps):
    return [pl.to_canvas(p) for p in ps]


def score(rec, src):
    m = [ladder.mse_all(a, b) for a, b in zip(rec, src)]
    my = [ladder.mse_all(a[:1], b[:1]) for a, b in zip(rec, src)]
    ss = [ladder.ssim_y(a[0], b[0]) for a, b in zip(rec, src)]
    return {"mse": float(np.mean(m)), "mse_y": float(np.mean(my)),
            "mse_max": float(np.max(m)), "ssim_y": float(np.mean(ss))}


def run_program(clip, out, cfgs):
    frames = load(clip["path"], clip["w"], clip["h"], clip["n"])
    for cfg in cfgs:
        fp = os.path.join(out, "prog__%s__%s.json" % (clip["id"], tag(cfg)))
        if os.path.exists(fp):
            continue
        t0 = time.time()
        row, blob = ladder.run(frames, clip["w"], clip["h"], cfg)
        row.update({"id": clip["id"], "set": clip["set"], "method": "program",
                    "tag": tag(cfg), "w": clip["w"], "h": clip["h"], "n": clip["n"],
                    "bpp": len(blob) * 8.0 / (clip["n"] * clip["w"] * clip["h"]),
                    "seconds": round(time.time() - t0, 1)})
        json.dump(row, open(fp, "w"))


def run_h264lite(clip, out):
    for qp in HL_QPS:
        fp = os.path.join(out, "hl__%s__qp%d.json" % (clip["id"], qp))
        if os.path.exists(fp):
            continue
        d = os.path.join(out, "_tmp", clip["id"], "qp%d" % qp)
        t0 = time.time()
        subprocess.run([sys.executable, os.path.join(HERE, "run.py"),
                        "--src", clip["path"], "--src-width", str(clip["w"]),
                        "--src-height", str(clip["h"]), "--fps", "8",
                        "--frames", str(clip["n"]), "--qp", str(qp),
                        "--out", d], cwd=HERE, check=True,
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        m = json.load(open(os.path.join(d, "metrics.json")))
        fb = clip["w"] * clip["h"] * 3 // 2
        ysz = clip["w"] * clip["h"]
        rec = np.fromfile(os.path.join(d, "recon.yuv"), np.uint8).reshape(-1, fb)
        src = np.fromfile(clip["path"], np.uint8)[:len(rec) * fb].reshape(-1, fb)
        ssims = [ladder.ssim_y(src[i, :ysz].reshape(clip["h"], clip["w"]),
                               rec[i, :ysz].reshape(clip["h"], clip["w"]))
                 for i in range(0, len(rec), max(1, len(rec) // 8))]
        row = {"id": clip["id"], "set": clip["set"], "method": "h264lite", "qp": qp,
               "bytes": m["bitstream_bytes"],
               "bpp": m["bitstream_bytes"] * 8.0 / (clip["n"] * clip["w"] * clip["h"]),
               "mse": m["mse_mean_all"], "mse_y": m["mse_y"], "mse_max": m["mse_max_all"],
               "ssim_y": float(np.mean(ssims)), "seconds": round(time.time() - t0, 1)}
        json.dump(row, open(fp, "w"))
        subprocess.run(["rm", "-rf", d])


def ff_enc(clip, out, name, codec, params, ext=".h264"):
    """Encode a raw bitstream with ffmpeg, decode it, score against the source."""
    fp = os.path.join(out, "%s__%s__%s.json" % (name, clip["id"],
                                                "_".join("%s%s" % kv for kv in params)))
    if os.path.exists(fp):
        return
    t0 = time.time()
    stream = os.path.join(out, "_tmp", "%s_%s%s" % (name, clip["id"], ext))
    os.makedirs(os.path.dirname(stream), exist_ok=True)
    args = [FF, "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "yuv420p",
            "-s", "%dx%d" % (clip["w"], clip["h"]), "-r", "8", "-i", clip["path"],
            "-frames:v", str(clip["n"]), "-c:v", codec]
    for k, v in params:
        args += ["-" + k, str(v)] if v is not None else ["-" + k]
    if ext == ".h264":
        args += ["-bsf:v", "filter_units=remove_types=6"]
    elif ext == ".hevc":
        args += ["-bsf:v", "filter_units=remove_types=39-40"]
    args += [stream]
    subprocess.run(args, check=True)
    dec = subprocess.run([FF, "-v", "error", "-f", "h264" if ext == ".h264" else
                          ("hevc" if ext == ".hevc" else "ivf" if ext == ".ivf" else "mjpeg"),
                          "-i", stream, "-f", "rawvideo", "-pix_fmt", "yuv420p", "-"],
                         capture_output=True)
    raw = np.frombuffer(dec.stdout, np.uint8)
    fb = clip["w"] * clip["h"] * 3 // 2
    n = min(clip["n"], len(raw) // fb)
    src = np.fromfile(clip["path"], np.uint8)[:n * fb]
    rec = raw[:n * fb]
    mse = float(((rec.astype(np.float64) - src) ** 2).mean())
    ysz = clip["w"] * clip["h"]
    sy = src.reshape(n, fb)[:, :ysz].astype(np.float64)
    ry = rec.reshape(n, fb)[:, :ysz].astype(np.float64)
    mse_y = float(((sy - ry) ** 2).mean())
    ssims = [ladder.ssim_y(sy[i].reshape(clip["h"], clip["w"]).astype(np.uint8),
                           ry[i].reshape(clip["h"], clip["w"]).astype(np.uint8))
             for i in range(0, n, max(1, n // 8))]
    size = os.path.getsize(stream)
    row = {"id": clip["id"], "set": clip["set"], "method": name,
           "params": dict(params), "bytes": size,
           "bpp": size * 8.0 / (n * clip["w"] * clip["h"]),
           "mse": mse, "mse_y": mse_y, "ssim_y": float(np.mean(ssims)),
           "seconds": round(time.time() - t0, 1)}
    json.dump(row, open(fp, "w"))
    os.remove(stream)


def work(args):
    clip, group, out = args
    cv2.setNumThreads(1)
    os.makedirs(out, exist_ok=True)
    try:
        if group == "key":
            run_program(clip, out, KEY_GRID)
        elif group == "patch":
            run_program(clip, out, PATCH_GRID)
        elif group == "core":
            run_program(clip, out, CORE_GRID)
        elif group == "hl":
            run_h264lite(clip, out)
        elif group == "x264":
            for crf in X264_CRFS:
                ff_enc(clip, out, "x264", "libx264",
                       [("crf", crf), ("preset", "medium"), ("tune", "psnr")], ".h264")
        elif group == "x264b":
            for crf in X264_CRFS:
                ff_enc(clip, out, "x264b", "libx264",
                       [("crf", crf), ("preset", "veryfast"), ("tune", "psnr"),
                        ("bf", 0), ("refs", 1), ("x264-params",
                                                 "rc-lookahead=0:keyint=32:scenecut=0")], ".h264")
        elif group == "x265":
            for crf in X265_CRFS:
                ff_enc(clip, out, "x265", "libx265",
                       [("crf", crf), ("preset", "medium"), ("tune", "psnr"),
                        ("x265-params", "log-level=error")], ".hevc")
        elif group == "av1":
            for crf in AV1_CRFS:
                ff_enc(clip, out, "av1", "libsvtav1",
                       [("crf", crf), ("preset", 8)], ".ivf")
        elif group == "mjpeg":
            for q in MJPEG_QS:
                ff_enc(clip, out, "mjpeg", "mjpeg", [("qscale:v", q)], ".mjpeg")
    except Exception:
        with open(os.path.join(out, "errors.log"), "a") as f:
            f.write("%s %s\n%s\n" % (clip["id"], group, traceback.format_exc()))
    return clip["id"], group


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--clips", default="./data/mmeb_bench/yuv/clips.json")
    ap.add_argument("--out", default="./data/mmeb_bench/results")
    ap.add_argument("--groups", default="key,patch,hl,x264,x264b,x265,av1,mjpeg")
    ap.add_argument("--workers", type=int, default=120)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--sets", default="")
    args = ap.parse_args()
    os.makedirs(os.path.join(args.out, "_tmp"), exist_ok=True)
    clips = json.load(open(args.clips))
    if args.sets:
        keep = set(args.sets.split(","))
        clips = [c for c in clips if c["set"] in keep]
    if args.limit:
        clips = clips[:args.limit]
    tasks = [(c, g, args.out) for c in clips for g in args.groups.split(",")]
    print("tasks", len(tasks), flush=True)
    from multiprocessing import Pool
    t0 = time.time()
    with Pool(args.workers, initializer=lambda: os.nice(19)) as p:
        for k, _ in enumerate(p.imap_unordered(work, tasks, 1)):
            if (k + 1) % 100 == 0:
                el = time.time() - t0
                print("%d/%d  %.0f min elapsed, eta %.0f min" %
                      (k + 1, len(tasks), el / 60, el / (k + 1) * (len(tasks) - k - 1) / 60),
                      flush=True)


if __name__ == "__main__":
    main()

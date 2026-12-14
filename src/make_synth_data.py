"""Synthetic interpreter-semantics data: (frames, program) pairs where the
frames are exactly what the program renders.

A random program is sampled from the same primitive set the encoder uses
(show a texture, affine warp, block motion, per-block offsets, paste tiles),
executed, and the resulting frames become the input. Any program that renders
the same pixels is a correct answer, so this stage teaches what each primitive
does rather than one canonical target.

Sizes are small (8-24 frames, 128x96 to 192x128) so the model learns the
interpreter before it sees 64-frame 320x240 clips.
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
import proglat_text as pt  # noqa: E402

SIZES = [(128, 96), (160, 128), (192, 128)]


def rand_image(rng, w, h):
    """A structured random I420 canvas (not white noise, so JPEG survives it)."""
    y = np.zeros((h, w), np.uint8)
    for _ in range(int(rng.integers(3, 12))):
        x0, y0 = int(rng.integers(0, w)), int(rng.integers(0, h))
        x1, y1 = min(w, x0 + int(rng.integers(8, w // 2))), min(h, y0 + int(rng.integers(8, h // 2)))
        y[y0:y1, x0:x1] = int(rng.integers(20, 235))
    if rng.random() < 0.5:
        y = cv2.GaussianBlur(y, (0, 0), float(rng.uniform(0.5, 3.0)))
    u = np.full((h // 2, w // 2), int(rng.integers(60, 200)), np.uint8)
    v = np.full((h // 2, w // 2), int(rng.integers(60, 200)), np.uint8)
    if rng.random() < 0.6:
        u = cv2.resize(np.random.default_rng(int(rng.integers(1 << 30))).integers(
            60, 200, (max(2, h // 16), max(2, w // 16)), dtype=np.uint8), (w // 2, h // 2))
    return (y, u, v)


def smooth_field(rng, M, N, amp, octaves=2):
    """Low-frequency random field, quantised to int8."""
    f = np.zeros((M, N), np.float32)
    for o in range(octaves):
        g = rng.normal(0, 1, (max(2, M >> (octaves - o)), max(2, N >> (octaves - o)))).astype(np.float32)
        f += cv2.resize(g, (N, M), interpolation=cv2.INTER_CUBIC) * (amp / (o + 1))
    return f


def rand_program(rng, w, h, n):
    P = pl.Program(w, h, n)
    M, N = h // pl.MB, w // pl.MB
    ntex = int(rng.integers(1, 3))
    P.tex = [pl.jpeg_gray(pl.to_canvas(rand_image(rng, w, h)), int(rng.integers(40, 95)))
             for _ in range(ntex)]
    tiles = []
    pm_slots = 0
    for t in range(n):
        op = {}
        if t == 0 or rng.random() < 0.08:
            op["k"] = int(rng.integers(0, ntex))
        else:
            op["r"] = t - 1 if rng.random() < 0.85 else int(rng.integers(0, t))
        if "k" in op and rng.random() < 0.5:
            a = [int(round((1 + rng.normal(0, 0.02)) * pl.AFF_LIN)), int(round(rng.normal(0, 0.02) * pl.AFF_LIN)),
                 int(round(rng.normal(0, 3) * pl.AFF_TR)), int(round(rng.normal(0, 0.02) * pl.AFF_LIN)),
                 int(round((1 + rng.normal(0, 0.02)) * pl.AFF_LIN)), int(round(rng.normal(0, 3) * pl.AFF_TR))]
            op["a"] = a
        if rng.random() < 0.75:
            dx = smooth_field(rng, M, N, float(rng.uniform(0.5, 5.0)))
            dy = smooth_field(rng, M, N, float(rng.uniform(0.5, 5.0)))
            gx, gy = int(rng.integers(-4, 5)), int(rng.integers(-4, 5))
            mv = np.stack([np.clip(np.rint(dx + gx), -20, 20),
                           np.clip(np.rint(dy + gy), -20, 20)], -1).astype(np.int8)
            op["m"] = len(P.mv)
            P.mv.append(mv)
        if rng.random() < 0.5:
            dc = np.clip(np.rint(smooth_field(rng, M, N, float(rng.uniform(1, 12)))), -60, 60).astype(np.int8)
            op["d"] = len(P.dc)
            P.dc.append(dc)
        if rng.random() < 0.6:
            p = float(rng.uniform(0.02, 0.5))
            mask = rng.random((M, N)) < p
            if mask.any():
                need = int(mask.sum())
                src = rand_image(rng, w, h)
                cut = pl.cut_tiles(src, np.ones((M, N), bool))
                pick = rng.integers(0, len(cut), need)
                tiles.append(cut[pick])
                op["p"] = [pm_slots, P.ntiles]
                P.pm.append(mask)
                pm_slots += 1
                P.ntiles += need
        if rng.random() < 0.3:
            op["s"] = int(rng.choice([5, 10, 15]))
        if rng.random() < 0.3:
            op["g"] = [int(rng.integers(230, 290)), int(rng.integers(-30, 31))]
        P.ops.append(op)
    if tiles:
        P.atlas = pl.jpeg_gray(pl.tiles_to_atlas(np.concatenate(tiles)),
                               int(rng.integers(40, 95)))
    return P


def one(a):
    i, seed, out = a
    cv2.setNumThreads(1)
    rng = np.random.default_rng(seed)
    w, h = SIZES[int(rng.integers(0, len(SIZES)))]
    n = int(rng.integers(8, 25))
    for _ in range(20):
        P = rand_program(rng, w, h, n)
        try:
            pt.check_structure(P)
            blob = P.to_bytes()
            P2 = pl.Program.from_bytes(blob)
            dec = pl.decode(P2)
        except Exception:
            continue
        if any(f[0].std() < 1.0 for f in dec):
            continue                      # avoid degenerate all-flat clips
        cid = "syn_%06d" % i
        np.stack([pl.to_canvas(f).reshape(-1) for f in dec]).tofile(
            os.path.join(out, "frames", cid + ".yuv"))
        with open(os.path.join(out, "bin", cid + ".bin"), "wb") as f:
            f.write(blob)
        prims = sorted({k for op in P2.ops for k in op})
        return {"id": cid, "set": "synthetic", "frames": n, "w": w, "h": h,
                "bytes": len(blob), "bpp": len(blob) * 8.0 / (n * w * h),
                "mse": 0.0, "psnr": float("inf"), "primitives": prims,
                "ntiles": P2.ntiles, "n_mv": len(P2.mv), "n_dc": len(P2.dc),
                "n_pm": len(P2.pm), "bin": os.path.join("bin", cid + ".bin"),
                "frames_path": os.path.join("frames", cid + ".yuv"),
                "ops_text": pt.ops_text(P2), "seed": seed}
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="./data/agent_data/synth")
    ap.add_argument("--n", type=int, default=8000)
    ap.add_argument("--workers", type=int, default=120)
    ap.add_argument("--seed0", type=int, default=1000000)
    args = ap.parse_args()
    os.makedirs(os.path.join(args.out, "frames"), exist_ok=True)
    os.makedirs(os.path.join(args.out, "bin"), exist_ok=True)
    tasks = [(i, args.seed0 + i, args.out) for i in range(args.n)]
    rows = []
    with Pool(args.workers) as p:
        for k, r in enumerate(p.imap_unordered(one, tasks, 16), 1):
            if r:
                rows.append(r)
            if k % 1000 == 0:
                print("%d/%d kept %d" % (k, args.n, len(rows)), flush=True)
    rows.sort(key=lambda r: r["id"])
    with open(os.path.join(args.out, "programs.jsonl"), "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    cnt = {}
    for r in rows:
        for p_ in r["primitives"]:
            cnt[p_] = cnt.get(p_, 0) + 1
    print(json.dumps({"samples": len(rows), "primitive_coverage": cnt,
                      "frames_total": int(sum(r["frames"] for r in rows)),
                      "bytes_total": int(sum(r["bytes"] for r in rows))}, indent=1))


if __name__ == "__main__":
    main()

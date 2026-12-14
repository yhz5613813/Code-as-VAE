"""Compare the legacy refresh criterion with the per-plane one on a clip sample.

Reports rate and per-plane MSE so the tau grid for the new criterion can be
chosen to span the same rate range.
"""
import json
import os
import sys
from multiprocessing import Pool

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import ladder  # noqa: E402
import proglat as pl  # noqa: E402


def load(c):
    fb = c["w"] * c["h"] * 3 // 2
    raw = np.fromfile(c["path"], np.uint8)
    raw = raw[:len(raw) // fb * fb].reshape(-1, fb)[:c["n"]]
    return [pl.from_canvas(f.reshape(c["h"] * 3 // 2, c["w"]), c["w"], c["h"]) for f in raw]


def one(c):
    cv2.setNumThreads(1)
    fr = load(c)
    w, h, n = c["w"], c["h"], len(fr)
    out = []
    for mode, taus in (("sum", (25, 50, 100, 200, 400, 800)),
                       ("max", (4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048))):
        for tau in taus:
            P, _ = ladder.encode_patch(fr, w, h, 50, tau, True, True, mask_mode=mode)
            blob = P.to_bytes()
            dec = pl.decode(pl.Program.from_bytes(blob))
            e = np.zeros(3)
            for t in range(n):
                d = ladder.mb_err_planes(dec[t], fr[t])
                e += d.reshape(-1, 3).mean(0)
            e /= n
            out.append({"id": c["id"], "mode": mode, "tau": tau,
                        "bytes": len(blob), "bpp": len(blob) * 8.0 / (n * w * h),
                        "mse_y": float(e[0]), "mse_u": float(e[1]), "mse_v": float(e[2]),
                        "mse_all": float((e * np.array([256, 64, 64])).sum() / 384)})
    return out


def main():
    clips = json.load(open(sys.argv[1] if len(sys.argv) > 1
                           else "./data/omni_bench/yuv/clips.json"))
    step = int(os.environ.get("STEP", "57"))
    sub = clips[::step]
    print("clips", len(sub), flush=True)
    with Pool(int(os.environ.get("WORKERS", "64"))) as p:
        rows = [r for rs in p.imap_unordered(one, sub) for r in rs]
    json.dump(rows, open("./data/omni_bench/teacher_ab.json", "w"), indent=1)
    for mode in ("sum", "max"):
        print("\nmode=%s  (median over %d clips)" % (mode, len(sub)))
        print("%6s %8s %8s %8s %8s %8s" % ("tau", "bpp", "mse_all", "mse_y", "mse_u", "mse_v"))
        for tau in sorted(set(r["tau"] for r in rows if r["mode"] == mode)):
            v = [r for r in rows if r["mode"] == mode and r["tau"] == tau]
            print("%6d %8.4f %8.1f %8.1f %8.1f %8.1f" % (
                tau, np.median([x["bpp"] for x in v]), np.median([x["mse_all"] for x in v]),
                np.median([x["mse_y"] for x in v]), np.median([x["mse_u"] for x in v]),
                np.median([x["mse_v"] for x in v])))
    # matched-rate comparison: for each legacy point, interpolate the new curve
    print("\nmatched-rate comparison (legacy tau -> new criterion at the same bpp)")
    for tau in (25, 50, 100, 200, 400, 800):
        d = []
        for cid in set(r["id"] for r in rows):
            a = [r for r in rows if r["id"] == cid and r["mode"] == "sum" and r["tau"] == tau]
            b = sorted([r for r in rows if r["id"] == cid and r["mode"] == "max"],
                       key=lambda r: r["bpp"])
            if not a or len(b) < 2:
                continue
            xs = np.log([r["bpp"] for r in b])
            if not (xs[0] <= np.log(a[0]["bpp"]) <= xs[-1]):
                continue
            got = {k: float(np.interp(np.log(a[0]["bpp"]), xs, [r[k] for r in b]))
                   for k in ("mse_all", "mse_y", "mse_u", "mse_v")}
            d.append((a[0]["mse_all"] / max(got["mse_all"], 1e-9),
                      a[0]["mse_u"] / max(got["mse_u"], 1e-9)))
        if d:
            print("  legacy tau=%4d: new criterion lowers overall MSE by %.0f%%, "
                  "chroma MSE by %.0f%% (n=%d)" % (
                      tau, 100 * (1 - 1 / np.median([x[0] for x in d])),
                      100 * (1 - 1 / np.median([x[1] for x in d])), len(d)))


if __name__ == "__main__":
    main()

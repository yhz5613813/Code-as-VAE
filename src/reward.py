"""Reward for a candidate program: parse, execute, measure.

The reward is exact and cheap (about 0.1 s for a 64-frame clip), which is what
makes rejection sampling and RL practical here. Nothing in this module needs a
GPU or a learned model.

Two scalars are provided:

  constrained  -MSE inside the byte budget, penalised outside it. This is the
               reward to use when the prompt states a budget.
  rd           -(log2 bytes + lambda * log10(1 + MSE)): a rate-distortion
               trade-off for prompts that do not state one.
"""
import argparse
import json
import os
import sys
import traceback
from multiprocessing import Pool

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import ladder  # noqa: E402
import proglat as pl  # noqa: E402
import proglat_text as pt  # noqa: E402

DEFAULT_LAMBDA = 2.0
OVER_BUDGET_PENALTY = 4.0     # log2 bytes over budget -> multiplied into the loss


def load_frames(path, w, h, n):
    fb = w * h * 3 // 2
    raw = np.fromfile(path, np.uint8)
    raw = raw[:len(raw) // fb * fb].reshape(-1, fb)[:n]
    return [pl.from_canvas(f.reshape(h * 3 // 2, w), w, h) for f in raw]


def score(candidate, frames, budget=None, lam=DEFAULT_LAMBDA, want_ssim=False):
    """Score one candidate. Never raises: failures come back as valid=False."""
    if isinstance(candidate, str) and candidate.lstrip().startswith("plan"):
        import plan as PL
        return PL.score_plan(candidate, frames, budget, lam=lam, want_ssim=want_ssim)
    out = {"valid": False, "reason": "", "bytes": 0, "bpp": 0.0, "mse": None,
           "mse_y": None, "mse_u": None, "mse_v": None, "psnr": None,
           "ssim_y": None, "within_budget": None, "reward_constrained": None,
           "reward_rd": None}
    try:
        if isinstance(candidate, pl.Program):
            P = candidate
        elif isinstance(candidate, (bytes, bytearray)):
            P = pl.Program.from_bytes(bytes(candidate))
        else:
            P = pt.from_text(candidate)
        pt.check_structure(P)
    except Exception as e:
        out["reason"] = "%s: %s" % (type(e).__name__, str(e)[:200])
        return out
    n = len(frames)
    if (P.w, P.h) != (frames[0][0].shape[1], frames[0][0].shape[0]):
        out["reason"] = "size %dx%d does not match the clip" % (P.w, P.h)
        return out
    if P.n != n:
        out["reason"] = "program has %d frames, clip has %d" % (P.n, n)
        return out
    try:
        dec = pl.decode(P)
    except Exception as e:
        out["reason"] = "decode failed: %s: %s" % (type(e).__name__, str(e)[:200])
        return out
    blob = P.to_bytes()
    e = np.zeros(3)
    for t in range(n):
        e += ladder.mb_err_planes(dec[t], frames[t]).reshape(-1, 3).mean(0)
    e /= n
    w = np.array([P.w * P.h, P.w * P.h // 4, P.w * P.h // 4], float)
    mse = float((e * w).sum() / w.sum())
    out.update({"valid": True, "bytes": len(blob),
                "bpp": len(blob) * 8.0 / (n * P.w * P.h),
                "mse": mse, "mse_y": float(e[0]), "mse_u": float(e[1]),
                "mse_v": float(e[2]), "psnr": float(10 * np.log10(255 ** 2 / max(mse, 1e-9)))})
    if want_ssim:
        out["ssim_y"] = float(np.mean([ladder.ssim_y(dec[t][0], frames[t][0])
                                       for t in range(0, n, max(1, n // 8))]))
    out["reward_rd"] = float(-(np.log2(max(len(blob), 1)) + lam * np.log10(1.0 + mse)))
    if budget:
        out["within_budget"] = len(blob) <= budget
        over = max(0.0, np.log2(max(len(blob), 1) / float(budget)))
        out["reward_constrained"] = float(-mse * (1.0 + OVER_BUDGET_PENALTY * over))
    return out


def _work(a):
    cand, clip, budget, lam = a
    cv2.setNumThreads(1)
    frames = load_frames(clip["path"], clip["w"], clip["h"], clip["n"])
    r = score(cand, frames, budget, lam)
    r["id"] = clip["id"]
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--candidates", required=True,
                    help="jsonl with {id, program} where program is text or a path")
    ap.add_argument("--clips", default="./data/omni_bench/yuv/clips.json")
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=64)
    ap.add_argument("--lambda", dest="lam", type=float, default=DEFAULT_LAMBDA)
    args = ap.parse_args()
    clips = {c["id"]: c for c in json.load(open(args.clips))}
    tasks = []
    for line in open(args.candidates):
        if not line.strip():
            continue
        r = json.loads(line)
        c = clips.get(r["id"])
        if not c:
            continue
        prog = r.get("program")
        if isinstance(prog, str) and os.path.exists(prog):
            prog = open(prog, "rb").read()
        tasks.append((prog, c, r.get("budget"), args.lam))
    with Pool(args.workers) as p:
        res = p.map(_work, tasks, 8)
    with open(args.out, "w") as f:
        for r in res:
            f.write(json.dumps(r) + "\n")
    ok = [r for r in res if r["valid"]]
    print(json.dumps({"scored": len(res), "valid": len(ok),
                      "invalid_reasons": sorted(set(r["reason"] for r in res
                                                   if not r["valid"]))[:5]}))


if __name__ == "__main__":
    main()

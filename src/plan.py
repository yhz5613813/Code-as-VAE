"""Plan view of a program, and the tool that turns a plan back into a program.

A *plan* is what an agent can reasonably write from the frames: per frame, which
source to predict from, whether to search for block motion, whether to fit
per-block offsets, the global affine / blur / gain, and how many macroblocks to
refresh. It contains no array slots, because those are not predictable from the
input. A plan is about 1 kB for a 64-frame clip.

`realize` executes a plan: it runs the same deterministic searches the encoder
uses, restricted to the choices the plan makes, and produces an ordinary program
that `reward.score` can measure. So a plan written by a model is scoreable.

Plan text:

    plan 2
    size 320 240
    frames 64
    q 50
    op 0 refresh=300
    op 1 r=0 motion offset refresh=12
    op 2 r=1 a=4090,-12,48,7,4088,-31 s=5 g=262,3 motion refresh=40
"""
import re

import cv2
import numpy as np

import ladder
import proglat as pl

MB = pl.MB


class PlanError(ValueError):
    pass


def plan_text(prog, q=None):
    """The predictable part of a program: choices and global parameters only."""
    if isinstance(prog, (bytes, bytearray)):
        prog = pl.Program.from_bytes(bytes(prog))
    out = ["plan 2", "size %d %d" % (prog.w, prog.h), "frames %d" % prog.n]
    if q is not None:
        out.append("q %d" % q)
    for t, op in enumerate(prog.ops):
        parts = []
        if "k" in op:
            parts.append("k=%d" % op["k"])
        if "r" in op:
            parts.append("r=%d" % op["r"])
        if "a" in op:
            parts.append("a=%s" % ",".join(str(x) for x in op["a"]))
        if "s" in op:
            parts.append("s=%d" % op["s"])
        if "g" in op:
            parts.append("g=%s" % ",".join(str(x) for x in op["g"]))
        if "m" in op:
            parts.append("motion")
        if "d" in op:
            parts.append("offset")
        if "p" in op:
            mask = prog.pm[op["p"][0]]
            if mask.size <= 128:
                # few enough blocks to write the mask exactly
                parts.append("refresh=%s" % "".join("1" if b else "0"
                                                    for b in mask.ravel()))
            else:
                parts.append("refresh=%d" % int(mask.sum()))
        out.append("op %d %s" % (t, " ".join(parts)))
    return "\n".join(out) + "\n"


def parse_plan(text):
    if isinstance(text, (bytes, bytearray)):
        text = text.decode("utf-8", "replace")
    lines = [l.strip() for l in text.splitlines() if l.strip()]
    if not lines or not lines[0].startswith("plan "):
        raise PlanError("first line must be 'plan <version>'")
    plan = {"q": 50, "ops": {}}
    w = h = n = None
    for l in lines[1:]:
        p = l.split()
        if p[0] == "size":
            w, h = int(p[1]), int(p[2])
        elif p[0] == "frames":
            n = int(p[1])
        elif p[0] == "q":
            plan["q"] = int(p[1])
        elif p[0] == "op":
            t = int(p[1])
            op = {}
            for tok in p[2:]:
                if tok == "motion":
                    op["motion"] = True
                elif tok == "offset":
                    op["offset"] = True
                elif "=" in tok:
                    k, v = tok.split("=", 1)
                    if k in ("k", "r", "s"):
                        op[k] = int(v)
                    elif k in ("a", "g"):
                        op[k] = [int(x) for x in v.split(",")]
                    elif k == "refresh":
                        op["refresh"] = v          # resolved in realize, which knows M*N
                    else:
                        raise PlanError("op %d: unknown field %r" % (t, k))
                else:
                    raise PlanError("op %d: unknown token %r" % (t, tok))
            plan["ops"][t] = op
        else:
            raise PlanError("unknown line %r" % l[:40])
    if w is None or h is None or n is None:
        raise PlanError("missing size or frames")
    if sorted(plan["ops"]) != list(range(n)):
        raise PlanError("ops must cover frames 0..%d exactly" % (n - 1))
    plan["w"], plan["h"], plan["n"] = w, h, n
    plan["ops"] = [plan["ops"][t] for t in range(n)]
    return plan


def realize(plan, frames, rad=20, lam=4, mask_mode="max"):
    """Execute a plan into a program (the tool an agent calls)."""
    if isinstance(plan, str):
        plan = parse_plan(plan)
    w, h, n = plan["w"], plan["h"], plan["n"]
    if len(frames) != n:
        raise PlanError("plan has %d frames, clip has %d" % (n, len(frames)))
    M, N = h // MB, w // MB
    q = plan["q"]
    P = pl.Program(w, h, n)
    raw, rec = [], []
    for t, src in enumerate(frames):
        spec = plan["ops"][t]
        has_src = ("r" in spec) or ("k" in spec)
        if t == 0 or not has_src:
            pred = (np.full((h, w), 128, np.uint8),
                    np.full((h // 2, w // 2), 128, np.uint8),
                    np.full((h // 2, w // 2), 128, np.uint8))
            mask = np.ones((M, N), bool)
            op = {}
        else:
            op = {}
            if "k" in spec:
                i = spec["k"]
                while len(P.tex) <= i:
                    P.tex.append(None)
                if P.tex[i] is None:
                    # a keyframe texture is the current frame, stored once
                    P.tex[i] = pl.jpeg_gray(pl.to_canvas(src), q)
                base = pl.from_canvas(pl.unjpeg_gray(P.tex[i]), w, h)
                op["k"] = i
            else:
                base = rec[spec["r"]]
                op["r"] = spec["r"]
            f = base
            if "a" in spec:
                op["a"] = spec["a"]
                f = pl.affine(f, spec["a"])
            mv = None
            if spec.get("motion"):
                mv = ladder.sad_search(f[0], src[0], rad, lam)
            if "s" in spec:
                op["s"] = spec["s"]
            if "g" in spec:
                op["g"] = spec["g"]
            if spec.get("offset"):
                pass
            # prediction before offsets, exactly as the encoder builds it
            f_tmp = pl.run_op(op, base, mv, None)
            dc = None
            if spec.get("offset"):
                dc = ladder.fit_dc(f_tmp[0], src[0])
                f_tmp = pl.dc_offset(f_tmp, dc)
            rv = spec.get("refresh", 0)
            mask = None
            if isinstance(rv, str) and len(rv) == M * N and set(rv) <= {"0", "1"}:
                mask = np.array([c == "1" for c in rv], bool).reshape(M, N)
            else:
                try:
                    k = int(rv)
                except (TypeError, ValueError):
                    raise PlanError("op %d: refresh must be a count or a %d-bit mask"
                                    % (t, M * N))
                if k <= 0:
                    mask = np.zeros((M, N), bool)
                elif k >= M * N:
                    mask = np.ones((M, N), bool)
                else:
                    e = ladder.mb_err_planes(f_tmp, src)
                    score = e.max(-1) if mask_mode == "max" else e[..., 0]
                    idx = np.argsort(score.ravel())[::-1][:k]
                    mask = np.zeros(M * N, bool)
                    mask[idx] = True
                    mask = mask.reshape(M, N)
            # the encoder zeroes motion and offsets on the refreshed blocks
            if mv is not None:
                mv = mv.copy()
                mv[mask] = 0
                if mv.any():
                    op["m"] = len(P.mv)
                    P.mv.append(mv)
                else:
                    mv = None
            if dc is not None:
                dc = dc.copy()
                dc[mask] = 0
                if dc.any():
                    op["d"] = len(P.dc)
                    P.dc.append(dc)
                else:
                    dc = None
            pred = pl.run_op(op, base, mv, dc)
        if mask.any():
            tl = pl.cut_tiles(src, mask)
            dec = pl.atlas_to_tiles(pl.unjpeg_gray(pl.jpeg_gray(pl.tiles_to_atlas(tl), q)),
                                    len(tl))
            op["p"] = [len(P.pm), P.ntiles]
            P.pm.append(mask)
            raw.append(tl)
            P.ntiles += len(tl)
            pred = pl.paste_tiles(pred, mask, dec)
        P.ops.append(op)
        rec.append(pred)
    if raw:
        P.atlas = pl.jpeg_gray(pl.tiles_to_atlas(np.concatenate(raw)), q)
    for i, b in enumerate(P.tex):
        if b is None:
            P.tex[i] = pl.jpeg_gray(pl.to_canvas(
                (np.full((h, w), 128, np.uint8), np.full((h // 2, w // 2), 128, np.uint8),
                 np.full((h // 2, w // 2), 128, np.uint8))), q)
    return P


def score_plan(plan, frames, budget=None, lam=None, want_ssim=False, **kw):
    """Reward of a plan: realize it, then score the resulting program."""
    import reward as R
    try:
        P = realize(plan, frames, **{k: v for k, v in kw.items()
                                     if k in ("rad", "lam", "mask_mode")})
    except Exception as e:
        return {"valid": False, "reason": "%s: %s" % (type(e).__name__, str(e)[:200])}
    kw2 = {} if lam is None else {"lam": lam}
    return R.score(P, frames, budget, want_ssim=want_ssim, **kw2)

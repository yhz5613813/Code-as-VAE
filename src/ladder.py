"""Encoders for the program-latent ladder (see proglat.py for the interpreter).

    L0  hold        K keyframe textures, every frame shows its nearest keyframe
    L1  +camera     global Euclidean warp, blur and luma gain/bias per frame
    L2  +motion     per-16x16 integer motion field from the keyframe
    L3  +chain      the source may be the adjacent already-decoded frame
    L4  +dc         per-macroblock luma offset
    P*  patches     causal chain from one start frame; macroblocks whose
                    prediction error exceeds tau are overwritten with a texture
                    tile (conditional replenishment).  Variants: P0 no motion,
                    no offsets; P1 motion; P2 motion + offsets.

None of the levels codes a transform residual.
"""
import cv2
import numpy as np

import proglat as pl

MB = pl.MB


# ------------------------------------------------------------------ metrics

def mse_all(a, b):
    sse = n = 0.0
    for x, y in zip(a, b):
        d = x.astype(np.float64) - y.astype(np.float64)
        sse += float((d * d).sum())
        n += d.size
    return sse / n


def ssim_y(a, b):
    a = a.astype(np.float64)
    b = b.astype(np.float64)
    c1, c2 = (0.01 * 255) ** 2, (0.03 * 255) ** 2
    g = lambda x: cv2.GaussianBlur(x, (11, 11), 1.5)
    ma, mb = g(a), g(b)
    va, vb, cab = g(a * a) - ma * ma, g(b * b) - mb * mb, g(a * b) - ma * mb
    s = ((2 * ma * mb + c1) * (2 * cab + c2)) / ((ma * ma + mb * mb + c1) * (va + vb + c2))
    return float(s[5:-5, 5:-5].mean())


def score(rec, frames):
    m = [mse_all(r, f) for r, f in zip(rec, frames)]
    my = [mse_all(r[:1], f[:1]) for r, f in zip(rec, frames)]
    ss = [ssim_y(r[0], f[0]) for r, f in zip(rec, frames)]
    return {"mse": float(np.mean(m)), "mse_y": float(np.mean(my)),
            "mse_max": float(np.max(m)), "ssim_y": float(np.mean(ss))}


# ------------------------------------------------------------------- search

def sad_search(ref, cur, rad=20, lam=4):
    """Full-search integer motion per macroblock, mildly biased to short vectors."""
    h, w = cur.shape
    M, N = h // MB, w // MB
    pad = cv2.copyMakeBorder(ref, rad, rad, rad, rad, cv2.BORDER_REPLICATE)
    best = np.full((M, N), 1 << 30, np.int32)
    mv = np.zeros((M, N, 2), np.int8)
    shifts = sorted(((dy, dx) for dy in range(-rad, rad + 1) for dx in range(-rad, rad + 1)),
                    key=lambda s: abs(s[0]) + abs(s[1]))
    for dy, dx in shifts:
        d = cv2.absdiff(pad[rad + dy:rad + dy + h, rad + dx:rad + dx + w], cur)
        # exact 16x16 block sums: box sum anchored at the block origin
        sad = cv2.boxFilter(d, cv2.CV_32S, (MB, MB), anchor=(0, 0), normalize=False,
                            borderType=cv2.BORDER_CONSTANT)[::MB, ::MB] \
            + lam * (abs(dx) + abs(dy))
        m = sad < best
        if m.any():
            best[m] = sad[m]
            mv[m, 0] = dx
            mv[m, 1] = dy
    return mv


def ecc(key_y, cur_y):
    W = np.eye(2, 3, dtype=np.float32)
    try:
        _, W = cv2.findTransformECC(cur_y, key_y, W, cv2.MOTION_EUCLIDEAN,
                                    (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 40, 1e-4),
                                    None, 5)
    except cv2.error:
        return None
    return W


def quant_aff(W):
    return [int(round(float(W[0, 0]) * pl.AFF_LIN)), int(round(float(W[0, 1]) * pl.AFF_LIN)),
            int(round(float(W[0, 2]) * pl.AFF_TR)),
            int(round(float(W[1, 0]) * pl.AFF_LIN)), int(round(float(W[1, 1]) * pl.AFF_LIN)),
            int(round(float(W[1, 2]) * pl.AFF_TR))]


IDENT = [int(pl.AFF_LIN), 0, 0, 0, int(pl.AFF_LIN), 0]


def sad_y(a, b):
    return int(cv2.absdiff(a, b).sum(dtype=np.int64))


def fit_gain(pred_y, src_y):
    x = pred_y[::2, ::2].astype(np.float64).ravel()
    y = src_y[::2, ::2].astype(np.float64).ravel()
    vx = x.var()
    g = float(((x - x.mean()) * (y - y.mean())).mean() / vx) if vx > 1e-6 else 1.0
    g = float(np.clip(g, 0.85, 1.15))
    b = float(np.clip(y.mean() - g * x.mean(), -40, 40))
    return int(round(g * 256)), int(round(b * 2))


def fit_dc(pred_y, src_y, dead=1.5):
    M, N = pred_y.shape[0] // MB, pred_y.shape[1] // MB
    d = (src_y.astype(np.float64) - pred_y).reshape(M, MB, N, MB).mean((1, 3))
    d[np.abs(d) < dead] = 0
    return np.clip(np.rint(d), -127, 127).astype(np.int8)


def mb_err(pred, src):
    """Legacy refresh criterion: squared error summed over all planes, divided
    by the luma sample count. Chroma has a quarter of the samples, so a block
    whose chroma is badly wrong contributes little and never gets refreshed."""
    M, N = src[0].shape[0] // MB, src[0].shape[1] // MB
    e = np.zeros((M, N), np.float64)
    for p, s, b in zip(pred, src, (MB, 8, 8)):
        d = p.astype(np.float64) - s
        e += (d * d).reshape(M, b, N, b).sum((1, 3))
    return e / (MB * MB * 1.5)


def mb_err_planes(pred, src):
    """Per-macroblock MSE of each plane separately -> [M, N, 3] (Y, U, V)."""
    M, N = src[0].shape[0] // MB, src[0].shape[1] // MB
    out = np.zeros((M, N, 3), np.float64)
    for i, (p, s, b) in enumerate(zip(pred, src, (MB, 8, 8))):
        d = p.astype(np.float64) - s
        out[..., i] = (d * d).reshape(M, b, N, b).mean((1, 3))
    return out


def refresh_mask(pred, src, tau, mode="max"):
    """Which macroblocks to refresh.

    mode "max"  : per-plane MSE, refresh if any plane exceeds tau (default)
    mode "sum"  : the legacy sample-count-weighted sum (mb_err)
    mode "luma" : luma only
    """
    if mode == "sum":
        return mb_err(pred, src) > tau
    e = mb_err_planes(pred, src)
    if mode == "luma":
        return e[..., 0] > tau
    return e.max(-1) > tau


def uniform_keys(n, K):
    if K <= 1:
        return [0]
    if K >= n:
        return list(range(n))
    return sorted(set(int(round(x)) for x in np.linspace(0, n - 1, K)))


# ------------------------------------------------------- keyframe ladder L0-4

def encode_key(frames, w, h, level, K, q, rad=20, lam=4):
    n = len(frames)
    P = pl.Program(w, h, n)
    keys = uniform_keys(n, K)
    P.tex = [pl.jpeg_gray(pl.to_canvas(frames[t]), q) for t in keys]
    tex = [pl.from_canvas(pl.unjpeg_gray(b), w, h) for b in P.tex]
    near = [int(np.argmin([abs(t - k) for k in keys])) for t in range(n)]
    order = sorted(range(n), key=lambda t: (abs(t - keys[near[t]]), t))
    rec = [None] * n
    ops = [None] * n
    for t in order:
        ki = near[t]
        kt = keys[ki]
        if t == kt or level == 0:
            ops[t] = {"k": ki}
            rec[t] = tex[ki]
            continue
        src = frames[t]
        cands = [({"k": ki}, None)]
        W = ecc(tex[ki][0], src[0])
        if W is not None:
            for Mx in (W, cv2.invertAffineTransform(W)):
                a = quant_aff(Mx)
                if a != IDENT:
                    cands.append(({"k": ki, "a": a}, None))
        if level >= 2:
            mv = sad_search(tex[ki][0], src[0], rad, lam)
            if mv.any():
                cands.append(({"k": ki}, mv))
        if level >= 3:
            adj = t - 1 if t > kt else t + 1
            if adj != kt and rec[adj] is not None:
                mv = sad_search(rec[adj][0], src[0], rad, lam)
                cands.append(({"r": adj}, mv if mv.any() else None))
        best = None
        for op, mv in cands:
            base = tex[op["k"]] if "k" in op else rec[op["r"]]
            f = pl.run_op(op, base, mv)
            s = sad_y(f[0], src[0])
            if best is None or s < best[0]:
                best = (s, op, mv, base, f)
        s0, op, mv, base, f = best
        for s10 in (5, 10, 15):
            op2 = dict(op, s=s10)
            f2 = pl.run_op(op2, base, mv)
            s2 = sad_y(f2[0], src[0])
            if s2 < s0:
                s0, op, f = s2, op2, f2
        g256, b2 = fit_gain(f[0], src[0])
        if (g256, b2) != (256, 0):
            op2 = dict(op, g=[g256, b2])
            f2 = pl.run_op(op2, base, mv)
            if sad_y(f2[0], src[0]) < s0:
                op, f = op2, f2
        dc = None
        if level >= 4:
            dc = fit_dc(f[0], src[0])
            if dc.any():
                f = pl.dc_offset(f, dc)
            else:
                dc = None
        op = dict(op)
        if mv is not None:
            op["m"] = len(P.mv)
            P.mv.append(mv)
        if dc is not None:
            op["d"] = len(P.dc)
            P.dc.append(dc)
        ops[t] = op
        rec[t] = f
    P.ops = ops
    return P, rec


# ------------------------------------------------------------ patch programs

def encode_patch(frames, w, h, q, tau, use_mv=True, use_dc=True, rad=20, lam=4,
                mask_mode="max"):
    n = len(frames)
    M, N = h // MB, w // MB
    P = pl.Program(w, h, n)
    raw = []
    rec = []
    for t, src in enumerate(frames):
        op = {}
        if t == 0:
            pred = (np.full((h, w), 128, np.uint8),
                    np.full((h // 2, w // 2), 128, np.uint8),
                    np.full((h // 2, w // 2), 128, np.uint8))
            mask = np.ones((M, N), bool)
        else:
            prev = rec[-1]
            op["r"] = t - 1
            mv = sad_search(prev[0], src[0], rad, lam) if use_mv else None
            pred = pl.run_op(op, prev, mv)
            dc = fit_dc(pred[0], src[0]) if use_dc else None
            if dc is not None:
                pred = pl.dc_offset(pred, dc)
            mask = refresh_mask(pred, src, tau, mask_mode)
            if mv is not None:
                mv[mask] = 0
                if mv.any():
                    op["m"] = len(P.mv)
                    P.mv.append(mv)
                else:
                    mv = None
            if dc is not None:
                dc[mask] = 0
                if dc.any():
                    op["d"] = len(P.dc)
                    P.dc.append(dc)
                else:
                    dc = None
            pred = pl.run_op(op, prev, mv, dc)
        if mask.any():
            tl = pl.cut_tiles(src, mask)
            dec = pl.atlas_to_tiles(pl.unjpeg_gray(pl.jpeg_gray(pl.tiles_to_atlas(tl), q)), len(tl))
            op["p"] = [len(P.pm), P.ntiles]
            P.pm.append(mask)
            raw.append(tl)
            P.ntiles += len(tl)
            pred = pl.paste_tiles(pred, mask, dec)
        P.ops.append(op)
        rec.append(pred)
    P.atlas = pl.jpeg_gray(pl.tiles_to_atlas(np.concatenate(raw)), q)
    return P, rec


def encode_parametric(frames, w, h, q, tau, mask_mode="max"):
    """A program with no stored arrays: every op is a global affine, a blur, a
    gain/bias and a texture refresh. Fully self-contained and about 1 kB of text
    for 64 frames, so a model can emit the whole thing."""
    n = len(frames)
    M, N = h // MB, w // MB
    P = pl.Program(w, h, n)
    raw, rec = [], []
    for t, src in enumerate(frames):
        op = {}
        if t == 0:
            pred = (np.full((h, w), 128, np.uint8),
                    np.full((h // 2, w // 2), 128, np.uint8),
                    np.full((h // 2, w // 2), 128, np.uint8))
            mask = np.ones((M, N), bool)
        else:
            prev = rec[-1]
            op["r"] = t - 1
            cands = [({}, prev)]
            W = ecc(prev[0], src[0])
            if W is not None:
                for Mx in (W, cv2.invertAffineTransform(W)):
                    a = quant_aff(Mx)
                    if a != IDENT:
                        cands.append(({"a": a}, prev))
            best = None
            for extra, base in cands:
                f = pl.run_op(dict(op, **extra), base)
                sc = sad_y(f[0], src[0])
                if best is None or sc < best[0]:
                    best = (sc, extra, base, f)
            s0, extra, base, f = best
            op.update(extra)
            for s10 in (5, 10, 15):
                op2 = dict(op, s=s10)
                f2 = pl.run_op(op2, base)
                s2 = sad_y(f2[0], src[0])
                if s2 < s0:
                    s0, op, f = s2, op2, f2
            g256, b2 = fit_gain(f[0], src[0])
            if (g256, b2) != (256, 0):
                op2 = dict(op, g=[g256, b2])
                f2 = pl.run_op(op2, base)
                if sad_y(f2[0], src[0]) < s0:
                    op, f = op2, f2
            pred = f
            mask = refresh_mask(pred, src, tau, mask_mode)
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
    return P, rec


def encode(frames, w, h, cfg):
    if cfg["kind"] == "param":
        return encode_parametric(frames, w, h, cfg["q"], cfg["tau"],
                                 cfg.get("mask_mode", "max"))
    if cfg["kind"] == "key":
        return encode_key(frames, w, h, cfg["level"], cfg["K"], cfg["q"])
    return encode_patch(frames, w, h, cfg["q"], cfg["tau"],
                        cfg.get("mv", True), cfg.get("dc", True),
                        mask_mode=cfg.get("mask_mode", "max"))


def run(frames, w, h, cfg):
    """Encode, serialise, decode from bytes, score. Returns (row, blob)."""
    P, rec = encode(frames, w, h, cfg)
    blob = P.to_bytes()
    out = pl.decode(pl.Program.from_bytes(blob))
    drift = max(int(np.abs(a.astype(np.int16) - b).max())
                for r, o in zip(rec, out) for a, b in zip(r, o))
    row = dict(cfg)
    row.update(score(out, frames))
    row.update({"bytes": len(blob), "bpp": len(blob) * 8.0 / (len(frames) * w * h),
                "drift": drift, "parts": P.parts(), "ntiles": P.ntiles})
    return row, blob

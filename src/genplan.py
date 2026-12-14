"""Self-contained generative video program (`genplan 2`) compiler and Frame-0-only decoder.

Unlike `plan 2` (which requires future target frames during `realize` to search motion
vectors and cut texture tiles), `genplan 2` embeds explicit regional motion boxes
`m=y0,x0,y1,x1,dy,dx;...`, luma offset boxes `d=y0,x0,y1,x1,dv;...`, global affine `a=...`,
blur `s=...`, and gain `g=...` directly in the program text.

Consequently, `decode_genplan(text, frame0)` executes 100% blind from `frame0` alone
(zero access to future frames `frames[1:]`) and synthesizes a full N-frame video!
"""
from __future__ import annotations

from typing import Any, Dict, List, Tuple

import cv2
import numpy as np

import ladder
import proglat as pl


class GenPlanError(ValueError):
    pass


def decompose_field_into_boxes(
    field: np.ndarray,
    max_boxes: int = 4,
    min_mag: float = 1.0,
) -> List[Tuple[int, ...]]:
    """Decompose a (M, N, C) integer field into <= max_boxes rectangular boxes: (y0, x0, y1, x1, v0, ...)."""
    M, N = field.shape[:2]
    C = 1 if field.ndim == 2 else field.shape[2]
    res = field.reshape(M, N, C).astype(np.float32).copy()
    boxes: List[Tuple[int, ...]] = []

    med = np.round(np.median(res.reshape(-1, C), axis=0)).astype(int)
    if np.abs(med).sum() >= min_mag:
        boxes.append((0, 0, M, N, *med.tolist()))
        res -= med.reshape(1, 1, C)

    for _ in range(max_boxes - len(boxes)):
        mag = np.linalg.norm(res, axis=-1)
        mag_s = cv2.boxFilter(mag, -1, (3, 3))
        if mag_s.max() < min_mag:
            break
        cy, cx = np.unravel_index(np.argmax(mag_s), (M, N))
        seed_v = res[cy, cx].copy()
        y0, y1 = max(0, cy - 1), min(M, cy + 2)
        x0, x1 = max(0, cx - 1), min(N, cx + 2)
        for _step in range(5):
            expanded = False
            if y0 > 0 and np.linalg.norm(res[y0 - 1, x0:x1] - seed_v, axis=-1).mean() < 3.5:
                y0 -= 1
                expanded = True
            if y1 < M and np.linalg.norm(res[y1, x0:x1] - seed_v, axis=-1).mean() < 3.5:
                y1 += 1
                expanded = True
            if x0 > 0 and np.linalg.norm(res[y0:y1, x0 - 1] - seed_v, axis=-1).mean() < 3.5:
                x0 -= 1
                expanded = True
            if x1 < N and np.linalg.norm(res[y0:y1, x1] - seed_v, axis=-1).mean() < 3.5:
                x1 += 1
                expanded = True
            if not expanded:
                break
        mean_v = np.round(res[y0:y1, x0:x1].mean(axis=(0, 1))).astype(int)
        if np.abs(mean_v).sum() == 0:
            res[y0:y1, x0:x1] = 0
            continue
        boxes.append((int(y0), int(x0), int(y1), int(x1), *[int(x) for x in mean_v.tolist()]))
        res[y0:y1, x0:x1] -= mean_v.reshape(1, 1, C)
    return boxes


def warp_with_boxes(
    base: Tuple[np.ndarray, np.ndarray, np.ndarray],
    mv_boxes: List[Tuple[int, ...]],
    dc_boxes: List[Tuple[int, ...]],
    affine_params: List[int] | None = None,
    blur_s: int | None = None,
    gain_params: List[int] | None = None,
    M: int = 15,
    N: int = 20,
    w: int = 320,
    h: int = 240,
    scale: float = 1.0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    f = base
    if affine_params and len(affine_params) == 6:
        if scale == 1.0:
            f = pl.affine(f, affine_params)
        else:
            id_a = [4096, 0, 0, 0, 4096, 0]
            interp_a = [int(round(id_a[i] + scale * (affine_params[i] - id_a[i]))) for i in range(6)]
            f = pl.affine(f, interp_a)

    mv_rec = np.zeros((M, N, 2), dtype=np.float32)
    for box in mv_boxes:
        if len(box) >= 6:
            y0, x0, y1, x1, dy, dx = box[:6]
            dy_c = float(np.clip(dy, -6, 6))
            dx_c = float(np.clip(dx, -6, 6))
            mv_rec[max(0, y0):min(M, y1), max(0, x0):min(N, x1), 0] += dy_c * scale
            mv_rec[max(0, y0):min(M, y1), max(0, x0):min(N, x1), 1] += dx_c * scale
    mv_rec = np.clip(mv_rec, -8.0, 8.0)

    y, u, v = f
    if np.abs(mv_rec).max() > 0:
        flow_y = cv2.GaussianBlur(cv2.resize(mv_rec[..., 0], (w, h), interpolation=cv2.INTER_LINEAR), (11, 11), 0)
        flow_x = cv2.GaussianBlur(cv2.resize(mv_rec[..., 1], (w, h), interpolation=cv2.INTER_LINEAR), (11, 11), 0)
        gx, gy = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
        y = cv2.remap(y, gx + flow_x, gy + flow_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        hw, hh = w // 2, h // 2
        gux, guy = np.meshgrid(np.arange(hw, dtype=np.float32), np.arange(hh, dtype=np.float32))
        fuy = cv2.resize(flow_y * 0.5, (hw, hh), interpolation=cv2.INTER_LINEAR)
        fux = cv2.resize(flow_x * 0.5, (hw, hh), interpolation=cv2.INTER_LINEAR)
        u = cv2.remap(u, gux + fux, guy + fuy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        v = cv2.remap(v, gux + fux, guy + fuy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    else:
        y, u, v = y.copy(), u.copy(), v.copy()

    out = (y, u, v)
    if blur_s and blur_s > 0:
        out = pl.blur(out, max(1, int(round(blur_s * scale))))
    if gain_params and len(gain_params) == 2:
        g_val = int(round(256 + scale * (gain_params[0] - 256)))
        b_val = int(round(scale * gain_params[1]))
        out = pl.gain_bias(out, g_val, b_val)

    if dc_boxes:
        y, u, v = out
        dc_rec = np.zeros((M, N), dtype=np.float32)
        for box in dc_boxes:
            if len(box) >= 5:
                y0, x0, y1, x1, dv = box[:5]
                dv_clamped = float(np.clip(dv, -8, 8))
                dc_rec[max(0, y0):min(M, y1), max(0, x0):min(N, x1)] += dv_clamped * scale
        dc_rec = np.clip(dc_rec, -10.0, 10.0)
        dc_full = cv2.GaussianBlur(cv2.resize(dc_rec, (w, h), interpolation=cv2.INTER_LINEAR), (11, 11), 0)
        y = np.clip(y.astype(np.float32) + dc_full, 0, 255).astype(np.uint8)
        out = (y, u, v)

    return out


def compile_genplan(frames: List[Tuple[np.ndarray, np.ndarray, np.ndarray]]) -> str:
    """Compile ground-truth video frames into a compact `genplan 2` text program."""
    cv2.setNumThreads(1)
    h, w = frames[0][0].shape
    M, N = h // 16, w // 16
    n = len(frames)
    stride = 2 if n > 32 else 1
    lines = ["genplan 2", f"size {w} {h}", f"frames {n}", f"stride {stride}", "op 0 keyframe"]
    rec: List[Any] = [None] * n
    rec[0] = frames[0]
    prev_k = 0
    key_steps = list(range(stride, n, stride))
    if key_steps[-1] != n - 1:
        key_steps.append(n - 1)

    for t in key_steps:
        ref_idx = prev_k
        base = rec[ref_idx]
        mv = ladder.sad_search(base[0], frames[t][0], rad=16, lam=16)
        best_mv = decompose_field_into_boxes(mv, max_boxes=4, min_mag=1.0)
        warped = warp_with_boxes(base, best_mv, [], M=M, N=N, w=w, h=h, scale=1.0)
        dc = ladder.fit_dc(warped[0], frames[t][0])
        best_dc = decompose_field_into_boxes(dc, max_boxes=3, min_mag=3.0)
        best_cand = warp_with_boxes(base, best_mv, best_dc, M=M, N=N, w=w, h=h, scale=1.0)
        best_ref = ref_idx

        span = t - prev_k
        for s in range(1, span):
            alpha = s / float(span)
            rec[prev_k + s] = warp_with_boxes(
                rec[best_ref],
                best_mv,
                best_dc,
                M=M,
                N=N,
                w=w,
                h=h,
                scale=alpha if best_ref == prev_k else 1.0,
            )
        rec[t] = best_cand
        prev_k = t

        parts = [f"op {t}", f"r={best_ref}"]
        if best_mv:
            parts.append("m=" + ";".join(f"{a},{b},{c},{d},{e},{f}" for a, b, c, d, e, f in best_mv))
        if best_dc:
            parts.append("d=" + ";".join(f"{a},{b},{c},{d},{e}" for a, b, c, d, e in best_dc))
        lines.append(" ".join(parts))

    return "\n".join(lines) + "\n"


def _parse_boxes(spec_str: str, expected_len: int) -> List[Tuple[int, ...]]:
    out = []
    for item in spec_str.split(";"):
        item = item.strip()
        if not item:
            continue
        vals = [int(x) for x in item.split(",") if x.strip().lstrip("-").isdigit()]
        if len(vals) == expected_len:
            out.append(tuple(vals))
    return out


def decode_genplan(text: str, frame0: Tuple[np.ndarray, np.ndarray, np.ndarray]) -> List[Tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Decode a `genplan 2` program into `n` video frames using ONLY `frame0` (zero future frames!)."""
    cv2.setNumThreads(1)
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    if not lines or not lines[0].startswith("genplan"):
        raise GenPlanError("First line must start with 'genplan'")

    h, w = frame0[0].shape
    M, N = h // 16, w // 16
    n = 64
    ops: Dict[int, Dict[str, Any]] = {}

    for ln in lines[1:]:
        parts = ln.split()
        if not parts:
            continue
        if parts[0] == "size" and len(parts) >= 3:
            w, h = int(parts[1]), int(parts[2])
            M, N = h // 16, w // 16
        elif parts[0] == "frames" and len(parts) >= 2:
            n = int(parts[1])
        elif parts[0] == "op" and len(parts) >= 2:
            try:
                t = int(parts[1])
            except ValueError:
                continue
            if t < 0 or t >= n:
                continue
            spec: Dict[str, Any] = {"r": max(0, t - 1), "m": [], "d": [], "a": None, "s": None, "g": None}
            for tok in parts[2:]:
                if "=" not in tok:
                    continue
                k, v = tok.split("=", 1)
                if k == "r":
                    try:
                        spec["r"] = int(v)
                    except ValueError:
                        pass
                elif k == "m":
                    spec["m"] = _parse_boxes(v, 6)
                elif k == "d":
                    spec["d"] = _parse_boxes(v, 5)
                elif k == "a":
                    vals = [int(x) for x in v.split(",") if x.strip().lstrip("-").isdigit()]
                    if len(vals) == 6:
                        spec["a"] = vals
                elif k == "s":
                    try:
                        spec["s"] = int(v)
                    except ValueError:
                        pass
                elif k == "g":
                    vals = [int(x) for x in v.split(",") if x.strip().lstrip("-").isdigit()]
                    if len(vals) == 2:
                        spec["g"] = vals
            ops[t] = spec

    rec: List[Any] = [None] * n
    rec[0] = (frame0[0].copy(), frame0[1].copy(), frame0[2].copy())
    sorted_t = sorted(t for t in ops.keys() if t > 0)
    if not sorted_t:
        return [rec[0] for _ in range(n)]

    prev_k = 0
    for t in sorted_t:
        spec = ops[t]
        ref_idx = max(0, min(int(spec.get("r", prev_k)), prev_k))
        if rec[ref_idx] is None:
            ref_idx = prev_k
        base = rec[ref_idx]
        mv_boxes = spec.get("m", [])
        dc_boxes = spec.get("d", [])
        a_val = spec.get("a")
        s_val = spec.get("s")
        g_val = spec.get("g")

        cand = warp_with_boxes(base, mv_boxes, dc_boxes, a_val, s_val, g_val, M=M, N=N, w=w, h=h, scale=1.0)
        # Anchor global luma drift relative to Frame 0 so multi-step recursive ops never wash out
        f0_mean = float(frame0[0].mean())
        c_mean = float(cand[0].mean())
        if abs(c_mean - f0_mean) > 12.0:
            shift = np.clip(f0_mean - c_mean, -25.0, 25.0)
            cand = (np.clip(cand[0].astype(np.float32) + shift, 0, 255).astype(np.uint8), cand[1], cand[2])

        span = t - prev_k
        for s in range(1, span):
            alpha = s / float(span)
            inter = warp_with_boxes(
                rec[ref_idx],
                mv_boxes,
                dc_boxes,
                a_val,
                s_val,
                g_val,
                M=M,
                N=N,
                w=w,
                h=h,
                scale=alpha if ref_idx == prev_k else 1.0,
            )
            im_mean = float(inter[0].mean())
            if abs(im_mean - f0_mean) > 12.0:
                shift = np.clip(f0_mean - im_mean, -25.0, 25.0)
                inter = (np.clip(inter[0].astype(np.float32) + shift, 0, 255).astype(np.uint8), inter[1], inter[2])
            rec[prev_k + s] = inter
        rec[t] = cand
        prev_k = t

    for t in range(prev_k + 1, n):
        rec[t] = rec[prev_k]

    return rec

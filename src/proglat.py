"""Program-latent v2: container and interpreter.

A program is a list of per-frame ops executed on planar YUV 4:2:0 frames.
Every op names a source and a short chain of deterministic primitives:

    k   index of a keyframe texture (gray JPEG of the I420 canvas), or
    r   index of another frame of the same program (any order, must be a DAG)
    a   global affine warp of the source     [a, b, tx, c, d, ty] (quantised)
    m   slot of a per-16x16 integer motion field in the packed "mv" stream
    s   gaussian blur sigma x10
    g   [gain x256, bias x2] applied to luma
    d   slot of a per-MB luma offset map in the packed "dc" stream
    p   [slot in the packed mask stream, first tile index]: paste texture
        tiles from the atlas over the macroblocks whose mask bit is set

Assets: keyframe JPEGs, one tile atlas JPEG, and three packed streams.  Tiles
and keyframes are gray JPEGs whose 8x8 blocks coincide with plane/tile
boundaries, so every tile decodes independently of its neighbours.

rate = len(Program.to_bytes());  decode() is the fixed decoder.
"""
import json
import lzma
import zlib

import cv2
import numpy as np

MB = 16
OP_ORDER = ("k", "r", "a", "m", "s", "g", "d", "p")
TILE_H = 24                 # 16 rows of Y, then 8 rows holding U | V
PER_ROW = 20                # tiles per atlas row -> 320 px wide
AFF_LIN = 4096.0            # quantiser for the linear part of an affine
AFF_TR = 16.0               # quantiser for the translation


# ------------------------------------------------------------------ packing

def canon_op(op):
    """Fixed key order, so a program's bytes depend only on its content."""
    return {k: op[k] for k in OP_ORDER if k in op}


def pack(raw):
    z = zlib.compress(raw, 9)
    x = lzma.compress(raw, format=lzma.FORMAT_ALONE, preset=9)
    return b"Z" + z if len(z) <= len(x) else b"L" + x


def unpack(blob):
    if blob[:1] == b"Z":
        return zlib.decompress(blob[1:])
    return lzma.decompress(blob[1:], format=lzma.FORMAT_ALONE)


def jpeg_gray(img, q):
    ok, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), int(q)])
    if not ok:
        raise RuntimeError("jpeg encode failed")
    return buf.tobytes()


def unjpeg_gray(blob):
    return cv2.imdecode(np.frombuffer(blob, np.uint8), cv2.IMREAD_GRAYSCALE)


# ------------------------------------------------------- planes <-> canvases

def to_canvas(planes):
    y, u, v = planes
    h, w = y.shape
    c = np.empty((h * 3 // 2, w), np.uint8)
    c[:h] = y
    c[h:, :w // 2] = u
    c[h:, w // 2:] = v
    return c


def from_canvas(c, w, h):
    return (c[:h].copy(), c[h:, :w // 2].copy(), c[h:, w // 2:].copy())


def tiles_to_atlas(tiles):
    """tiles: uint8 [T, 24, 16] -> atlas image (rows of PER_ROW tiles)."""
    t = len(tiles)
    rows = max(1, -(-t // PER_ROW))
    a = np.full((rows * PER_ROW, TILE_H, MB), 128, np.uint8)
    if t:
        a[:t] = tiles
    return a.reshape(rows, PER_ROW, TILE_H, MB).transpose(0, 2, 1, 3) \
            .reshape(rows * TILE_H, PER_ROW * MB)


def atlas_to_tiles(img, t):
    rows = img.shape[0] // TILE_H
    a = img.reshape(rows, TILE_H, PER_ROW, MB).transpose(0, 2, 1, 3)
    return a.reshape(rows * PER_ROW, TILE_H, MB)[:t]


def cut_tiles(planes, mask):
    """Extract [T, 24, 16] tiles for the masked macroblocks (raster order)."""
    y, u, v = planes
    M, N = mask.shape
    yb = y.reshape(M, MB, N, MB).transpose(0, 2, 1, 3)[mask]
    ub = u.reshape(M, 8, N, 8).transpose(0, 2, 1, 3)[mask]
    vb = v.reshape(M, 8, N, 8).transpose(0, 2, 1, 3)[mask]
    t = np.empty((len(yb), TILE_H, MB), np.uint8)
    t[:, :MB] = yb
    t[:, MB:, :8] = ub
    t[:, MB:, 8:] = vb
    return t


def paste_tiles(planes, mask, tiles):
    y, u, v = (p.copy() for p in planes)
    M, N = mask.shape
    yv = y.reshape(M, MB, N, MB).transpose(0, 2, 1, 3)
    uv = u.reshape(M, 8, N, 8).transpose(0, 2, 1, 3)
    vv = v.reshape(M, 8, N, 8).transpose(0, 2, 1, 3)
    yv[mask] = tiles[:, :MB]
    uv[mask] = tiles[:, MB:, :8]
    vv[mask] = tiles[:, MB:, 8:]
    return (y, u, v)


# ---------------------------------------------------------------- primitives

def _gather(plane, dx, dy, bs):
    """out[y, x] = plane[y + dy(block), x + dx(block)] with edge clamping."""
    h, w = plane.shape
    yy = np.arange(h)[:, None] + np.repeat(dy, bs, 0)[:h].repeat(bs, 1)[:, :w]
    xx = np.arange(w)[None, :] + np.repeat(dx, bs, 0)[:h].repeat(bs, 1)[:, :w]
    np.clip(yy, 0, h - 1, out=yy)
    np.clip(xx, 0, w - 1, out=xx)
    return plane[yy, xx]


def motion(planes, mv):
    """Block copy. Luma integer-pel; chroma bilinear at half-pel positions."""
    y, u, v = planes
    dx = mv[..., 0].astype(np.int32)
    dy = mv[..., 1].astype(np.int32)
    yo = _gather(y, dx, dy, MB)
    fx, fy = dx >> 1, dy >> 1
    cx, cy = fx + (dx & 1), fy + (dy & 1)
    if not ((dx & 1).any() or (dy & 1).any()):
        return (yo, _gather(u, fx, fy, 8), _gather(v, fx, fy, 8))
    out = [yo]
    for c in (u, v):
        s = (_gather(c, fx, fy, 8).astype(np.uint16) + _gather(c, cx, fy, 8)
             + _gather(c, fx, cy, 8) + _gather(c, cx, cy, 8) + 2) >> 2
        out.append(s.astype(np.uint8))
    return tuple(out)


def affine(planes, a):
    y, u, v = planes
    m = np.array([[a[0] / AFF_LIN, a[1] / AFF_LIN, a[2] / AFF_TR],
                  [a[3] / AFF_LIN, a[4] / AFF_LIN, a[5] / AFF_TR]], np.float64)
    mc = m.copy()
    mc[:, 2] /= 2.0
    f = dict(flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    return (cv2.warpAffine(y, m, (y.shape[1], y.shape[0]), **f),
            cv2.warpAffine(u, mc, (u.shape[1], u.shape[0]), **f),
            cv2.warpAffine(v, mc, (v.shape[1], v.shape[0]), **f))


def blur(planes, s10):
    if s10 <= 0:
        return planes
    out = []
    for i, p in enumerate(planes):
        s = s10 / 10.0 if i == 0 else s10 / 20.0
        k = int(2 * round(3 * s) + 1)
        out.append(cv2.GaussianBlur(p, (k, k), s) if k >= 3 else p)
    return tuple(out)


def gain_bias(planes, g256, b2):
    if g256 == 256 and b2 == 0:
        return planes
    y = planes[0].astype(np.float32) * (g256 / 256.0) + b2 / 2.0
    return (np.clip(np.rint(y), 0, 255).astype(np.uint8), planes[1], planes[2])


def dc_offset(planes, dc):
    y = planes[0].astype(np.int16) + np.repeat(dc.astype(np.int16), MB, 0).repeat(MB, 1)
    return (np.clip(y, 0, 255).astype(np.uint8), planes[1], planes[2])


def run_op(op, base, mv=None, dc=None):
    """Everything in an op except the tile paste."""
    f = base
    if "a" in op:
        f = affine(f, op["a"])
    if mv is not None:
        f = motion(f, mv)
    if op.get("s"):
        f = blur(f, op["s"])
    if "g" in op:
        f = gain_bias(f, op["g"][0], op["g"][1])
    if dc is not None:
        f = dc_offset(f, dc)
    return f


# ------------------------------------------------------------------ container

class Program:
    def __init__(self, w, h, n):
        self.w, self.h, self.n = w, h, n
        self.ops = []            # one dict per frame
        self.tex = []            # keyframe JPEG blobs
        self.mv = []             # int8 [M, N, 2] per slot
        self.dc = []             # int8 [M, N] per slot
        self.pm = []             # bool [M, N] per slot
        self.atlas = b""         # JPEG blob
        self.ntiles = 0

    def _streams(self):
        s = {}
        if self.mv:
            s["mv"] = pack(np.stack(self.mv).astype(np.int8).tobytes())
        if self.dc:
            s["dc"] = pack(np.stack(self.dc).astype(np.int8).tobytes())
        if self.pm:
            s["pm"] = pack(np.packbits(np.stack(self.pm).reshape(len(self.pm), -1),
                                       axis=1).tobytes())
        if self.ntiles:
            s["atlas"] = self.atlas
        return s

    def parts(self):
        """Byte breakdown of the serialised program."""
        meta = self._meta(self._streams())
        d = {"meta": 4 + len(meta), "tex": sum(4 + len(t) for t in self.tex)}
        for k, v in self._streams().items():
            d[k] = 4 + len(v)
        return d

    def _meta(self, streams):
        meta = {"v": 2, "w": self.w, "h": self.h, "n": self.n,
                "ops": [canon_op(o) for o in self.ops],
                "nt": len(self.tex), "st": list(streams),
                "c": [len(self.mv), len(self.dc), len(self.pm), self.ntiles]}
        return zlib.compress(json.dumps(meta, separators=(",", ":")).encode(), 9)

    def to_bytes(self):
        streams = self._streams()
        body = self._meta(streams)
        out = bytearray(len(body).to_bytes(4, "big") + body)
        for b in self.tex + [streams[k] for k in streams]:
            out += len(b).to_bytes(4, "big") + b
        return bytes(out)

    @staticmethod
    def from_bytes(blob):
        mlen = int.from_bytes(blob[:4], "big")
        meta = json.loads(zlib.decompress(blob[4:4 + mlen]).decode())
        p = Program(meta["w"], meta["h"], meta["n"])
        p.ops = meta["ops"]
        off = 4 + mlen
        blobs = []
        for _ in range(meta["nt"] + len(meta["st"])):
            n = int.from_bytes(blob[off:off + 4], "big")
            blobs.append(blob[off + 4:off + 4 + n])
            off += 4 + n
        p.tex = blobs[:meta["nt"]]
        M, N = p.h // MB, p.w // MB
        nmv, ndc, npm, nt = meta["c"]
        for name, b in zip(meta["st"], blobs[meta["nt"]:]):
            if name == "mv":
                a = np.frombuffer(unpack(b), np.int8).reshape(nmv, M, N, 2)
                p.mv = list(a)
            elif name == "dc":
                a = np.frombuffer(unpack(b), np.int8).reshape(ndc, M, N)
                p.dc = list(a)
            elif name == "pm":
                a = np.frombuffer(unpack(b), np.uint8).reshape(npm, -1)
                p.pm = list(np.unpackbits(a, axis=1)[:, :M * N].reshape(npm, M, N).astype(bool))
            elif name == "atlas":
                p.atlas, p.ntiles = b, nt
        return p


# -------------------------------------------------------------------- decoder

def decode(prog):
    """Execute the program -> list of (Y, U, V) uint8 frames."""
    w, h = prog.w, prog.h
    tex = {}
    tiles = atlas_to_tiles(unjpeg_gray(prog.atlas), prog.ntiles) if prog.ntiles else None
    memo = {}

    def get(t):
        if t in memo:
            return memo[t]
        op = prog.ops[t]
        if "k" in op:
            k = op["k"]
            if k not in tex:
                tex[k] = from_canvas(unjpeg_gray(prog.tex[k]), w, h)
            base = tex[k]
        elif "r" in op:
            base = get(op["r"])
        else:
            base = (np.full((h, w), 128, np.uint8),
                    np.full((h // 2, w // 2), 128, np.uint8),
                    np.full((h // 2, w // 2), 128, np.uint8))
        f = run_op(op, base, prog.mv[op["m"]] if "m" in op else None,
                   prog.dc[op["d"]] if "d" in op else None)
        if "p" in op:
            mask = prog.pm[op["p"][0]]
            cnt = int(mask.sum())
            f = paste_tiles(f, mask, tiles[op["p"][1]:op["p"][1] + cnt])
        memo[t] = f
        return f

    return [get(t) for t in range(prog.n)]

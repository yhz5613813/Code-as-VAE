"""Text form of a program: the target an agent has to emit, and the parser that
turns what it emits back into an executable program.

Layout (line oriented, lossless):

    proglat 2
    size 320 240
    frames 64
    tex 0 <base64 of the JPEG>
    op 0 k=0
    op 1 r=0 m=0 d=3 p=0,12
    stream mv <base64>
    stream dc <base64>
    stream pm <base64>
    stream atlas <base64>

`arrays` selects how much of the heavy data is inlined:

    "inline"  everything (lossless, large: tens of kB of base64)
    "none"    ops only — the plan, without the arrays it refers to
    "refs"    ops plus the names of side files holding the arrays

`from_text` accepts the "inline" form and raises ProgramError with a message on
anything malformed, so it can be used as the validity check of a reward.
"""
import base64
import binascii

import proglat as pl


class ProgramError(ValueError):
    pass


def _b64(b):
    return base64.b64encode(b).decode("ascii")


def _unb64(s):
    try:
        return base64.b64decode(s, validate=True)
    except (binascii.Error, ValueError) as e:
        raise ProgramError("bad base64: %s" % e)


def op_fields(op):
    out = []
    for k in pl.OP_ORDER:
        if k not in op:
            continue
        v = op[k]
        out.append("%s=%s" % (k, ",".join(str(x) for x in v) if isinstance(v, list) else v))
    return " ".join(out)


def parse_op_fields(s, t):
    op = {}
    for tok in s.split():
        if "=" not in tok:
            raise ProgramError("op %d: token %r has no '='" % (t, tok))
        k, v = tok.split("=", 1)
        if k not in pl.OP_ORDER:
            raise ProgramError("op %d: unknown field %r" % (t, k))
        if k in ("k", "r", "m", "d", "s"):
            try:
                op[k] = int(v)
            except ValueError:
                raise ProgramError("op %d: field %s needs an integer, got %r" % (t, k, v))
        elif k in ("a", "g", "p"):
            try:
                op[k] = [int(x) for x in v.split(",")]
            except ValueError:
                raise ProgramError("op %d: field %s needs integers, got %r" % (t, k, v))
    if "k" in op and "r" in op:
        raise ProgramError("op %d: has both k and r" % t)
    return op


def to_text(prog, arrays="inline"):
    if isinstance(prog, (bytes, bytearray)):
        prog = pl.Program.from_bytes(bytes(prog))
    w, h, n = prog.w, prog.h, prog.n
    out = ["proglat 2", "size %d %d" % (w, h), "frames %d" % n]
    if arrays == "inline":
        for i, b in enumerate(prog.tex):
            out.append("tex %d %s" % (i, _b64(b)))
    else:
        for i in range(len(prog.tex)):
            out.append("tex %d" % i)
    for t, op in enumerate(prog.ops):
        out.append("op %d %s" % (t, op_fields(pl.canon_op(op))))
    streams = prog._streams()
    for name in streams:
        if arrays == "inline":
            out.append("stream %s %s" % (name, _b64(streams[name])))
        elif arrays == "refs":
            out.append("stream %s %s.bin" % (name, name))
        else:
            out.append("stream %s" % name)
    return "\n".join(out) + "\n"


def ops_text(prog):
    """Just the per-frame instructions — the short, plannable part."""
    if isinstance(prog, (bytes, bytearray)):
        prog = pl.Program.from_bytes(bytes(prog))
    return "\n".join("op %d %s" % (t, op_fields(pl.canon_op(op)))
                     for t, op in enumerate(prog.ops))


def from_text(text, arrays=None):
    """Parse the inline text form into a Program.

    `arrays` may supply the streams by name ({name: bytes}) when the text was
    written with arrays="refs"/"none".
    """
    if isinstance(text, (bytes, bytearray)):
        text = text.decode("utf-8", "replace")
    lines = [l.strip() for l in text.splitlines() if l.strip()]
    if not lines or lines[0] != "proglat 2":
        raise ProgramError("first line must be 'proglat 2'")
    w = h = n = None
    tex, ops, streams = {}, {}, {}
    for l in lines[1:]:
        parts = l.split()
        head = parts[0]
        try:
            if head == "size":
                w, h = int(parts[1]), int(parts[2])
            elif head == "frames":
                n = int(parts[1])
            elif head == "tex":
                i = int(parts[1])
                if len(parts) > 2:
                    tex[i] = _unb64(parts[2])
                elif arrays and "tex%d" % i in arrays:
                    tex[i] = arrays["tex%d" % i]
                else:
                    raise ProgramError("tex %d: no data" % i)
            elif head == "op":
                t = int(parts[1])
                ops[t] = parse_op_fields(" ".join(parts[2:]), t)
            elif head == "stream":
                name = parts[1]
                if len(parts) > 2 and not parts[2].endswith(".bin"):
                    streams[name] = _unb64(parts[2])
                elif arrays and name in arrays:
                    streams[name] = arrays[name]
                else:
                    raise ProgramError("stream %s: no data" % name)
            else:
                raise ProgramError("unknown line %r" % l[:40])
        except (IndexError, ValueError) as e:
            if isinstance(e, ProgramError):
                raise
            raise ProgramError("bad line %r: %s" % (l[:40], e))
    if w is None or h is None or n is None:
        raise ProgramError("missing size or frames line")
    if w % pl.MB or h % pl.MB:
        raise ProgramError("size %dx%d is not a multiple of %d" % (w, h, pl.MB))
    if sorted(ops) != list(range(n)):
        raise ProgramError("ops must cover frames 0..%d exactly" % (n - 1))
    P = pl.Program(w, h, n)
    P.ops = [ops[t] for t in range(n)]
    P.tex = [tex[i] for i in range(len(tex))]
    M, N = h // pl.MB, w // pl.MB
    if "mv" in streams:
        a = pl.unpack(streams["mv"])
        if len(a) % (M * N * 2):
            raise ProgramError("mv stream length %d is not a multiple of %d"
                               % (len(a), M * N * 2))
        import numpy as np
        P.mv = list(np.frombuffer(a, np.int8).reshape(-1, M, N, 2))
    if "dc" in streams:
        a = pl.unpack(streams["dc"])
        if len(a) % (M * N):
            raise ProgramError("dc stream length %d is not a multiple of %d" % (len(a), M * N))
        import numpy as np
        P.dc = list(np.frombuffer(a, np.int8).reshape(-1, M, N))
    if "pm" in streams:
        import numpy as np
        a = pl.unpack(streams["pm"])
        nslots = len(a) // ((M * N + 7) // 8)
        P.pm = list(np.unpackbits(np.frombuffer(a, np.uint8).reshape(nslots, -1),
                                  axis=1)[:, :M * N].reshape(nslots, M, N).astype(bool))
    if "atlas" in streams:
        P.atlas = streams["atlas"]
        P.ntiles = max((op["p"][1] + int(P.pm[op["p"][0]].sum())
                        for op in P.ops if "p" in op), default=0)
    return P


def check_structure(P):
    """Static checks that do not need the source frames."""
    M, N = P.h // pl.MB, P.w // pl.MB
    for t, op in enumerate(P.ops):
        if "r" in op and not (0 <= op["r"] < t):
            raise ProgramError("op %d: r=%d is not an earlier frame" % (t, op["r"]))
        if "k" in op and not (0 <= op["k"] < len(P.tex)):
            raise ProgramError("op %d: k=%d has no texture" % (t, op["k"]))
        if "m" in op and not (0 <= op["m"] < len(P.mv)):
            raise ProgramError("op %d: m=%d has no motion field" % (t, op["m"]))
        if "d" in op and not (0 <= op["d"] < len(P.dc)):
            raise ProgramError("op %d: d=%d has no offset map" % (t, op["d"]))
        if "p" in op:
            if not (0 <= op["p"][0] < len(P.pm)):
                raise ProgramError("op %d: mask slot %d missing" % (t, op["p"][0]))
            need = op["p"][1] + int(P.pm[op["p"][0]].sum())
            if need > P.ntiles:
                raise ProgramError("op %d: needs %d tiles, atlas has %d"
                                   % (t, need, P.ntiles))
        if "a" in op and len(op["a"]) != 6:
            raise ProgramError("op %d: affine needs 6 numbers" % t)
        if "g" in op and len(op["g"]) != 2:
            raise ProgramError("op %d: gain/bias needs 2 numbers" % t)
    return True

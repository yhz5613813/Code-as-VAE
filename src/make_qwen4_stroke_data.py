"""Generate detailed chronological video descriptions using `Qwen/Qwen4-35B-A3B-FP8`
across 2x TP=2 SGLang servers (ports 31050, 31060) and simultaneously compile
high-precision `stroke_kf 2` brush-stroke keyframe programs on 64 CPU workers.

Outputs:
  - ./data/agent_data/gen_sft/captions_qwen4_35b.json
  - ./data/agent_data/gen_sft/stroke_kf2_qwen4_train.jsonl
  - ./data/agent_data/gen_sft/stroke_kf2_qwen4_val.jsonl
and persists copies to `./data/agent_data/gen_sft/`.
"""
from __future__ import annotations

import base64
from concurrent.futures import ThreadPoolExecutor
import json
from multiprocessing import Pool
import os
import shutil
import sys
import time
from typing import Dict, List, Tuple
import urllib.request

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import stroke_kf as SK  # noqa: E402

OUT_DIR = "./data/agent_data/gen_sft"
CFS_DIR = "./data/agent_data/gen_sft"
PORTS = (31050, 31060)
OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))

STROKE_KF2_SYS_PROMPT = (
    "You are a 2-stage generative video brush-stroke keyframe synthesizer. "
    "Given Frame 0 (<image>) and a detailed chronological description of the video's motion, lighting, "
    "and newly appearing objects, write a self-contained `stroke_kf 2` program that paints anchor keyframes "
    "starting solely from Frame 0 using:\n"
    "  - `m=y0,x0,y1,x1,dy,dx;...` coarse regional optical-flow warps from the previous keyframe\n"
    "  - `w=by,bx,dB,dG,dR;...` 16x16 macroblock color-wash brush strokes for lighting/exposure & coarse object color\n"
    "  - `b=by,bx,B,G,R,tid,amp;...` 8x8 oriented-gradient & Frame-0 texture-clone micro-brush strokes for high-frequency detail\n"
    "These synthesized keyframes are then fed into the Stage-1 Code-as-VAE model to reconstruct the full video."
)


def _to_b64(path: str) -> str:
    with open(path, "rb") as f:
        return "data:image/jpeg;base64," + base64.b64encode(f.read()).decode("ascii")


def _caption_one(args: Tuple[int, str, str]) -> Tuple[str, str]:
    idx, cid, cdir = args
    port = PORTS[idx % len(PORTS)]
    all_imgs = sorted(os.path.join(cdir, fn) for fn in os.listdir(cdir) if fn.endswith(".jpg"))
    s_idxs = sorted(set(int(round(x)) for x in np.linspace(0, len(all_imgs) - 1, 6)))
    imgs = [all_imgs[i] for i in s_idxs]
    content = [{"type": "image_url", "image_url": {"url": _to_b64(p)}} for p in imgs]
    content.append({
        "type": "text",
        "text": (
            f"These {len(imgs)} frames {s_idxs} are sampled chronologically from a {len(all_imgs)}-frame 320x240 video clip. "
            "Write a concise, dense chronological description (120-180 words) covering: "
            "(1) initial scene & lighting in Frame 0, (2) camera motion/exposure shifts, and "
            "(3) exact [x,y] pixel regions, colors, and trajectories of every moving or newly appearing object across keyframes."
        ),
    })
    payload = {
        "model": "qwen4-35b-a3b",
        "messages": [{"role": "user", "content": content}],
        "temperature": 0.6,
        "max_tokens": 320,
        "chat_template_kwargs": {"reasoning_effort": "off"},
    }
    for attempt in range(3):
        try:
            req = urllib.request.Request(
                f"http://127.0.0.1:{port}/v1/chat/completions",
                data=json.dumps(payload).encode("utf-8"),
                headers={"Content-Type": "application/json"},
            )
            with OPENER.open(req, timeout=90) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            txt = (data["choices"][0]["message"].get("content") or "").strip()
            if txt:
                return cid, txt
        except Exception:
            port = PORTS[(idx + attempt + 1) % len(PORTS)]
            time.sleep(0.5)
    return cid, ""


def _compile_one_clip(args: Tuple[str, str]) -> Tuple[str, str, float]:
    cid, cdir = args
    cv2.setNumThreads(1)
    paths = sorted(os.path.join(cdir, fn) for fn in os.listdir(cdir) if fn.endswith(".jpg"))
    frames = [SK.bgr_to_i420(cv2.imread(p)) for p in paths]
    code = SK.compile_stroke_keyframes(frames, n_anchors=6, max_wash=60, max_micro_strokes=64)
    rec = SK.decode_stroke_keyframes(code, frames[0])
    n = len(frames)
    anchor_ts = sorted(set(int(round(x)) for x in np.linspace(0, n - 1, 7)))[1:]
    kf_mse = float(np.mean([np.mean((frames[tk][0].astype(float) - rec[tk][0].astype(float)) ** 2) for tk in anchor_ts]))
    return cid, code, kf_mse


def main() -> None:
    os.makedirs(OUT_DIR, exist_ok=True)
    os.makedirs(CFS_DIR, exist_ok=True)

    train_in = os.path.join(OUT_DIR, "stroke_sft_train.jsonl")
    val_in = os.path.join(OUT_DIR, "stroke_sft_val.jsonl")

    clip_map: Dict[str, str] = {}
    train_cids: List[str] = []
    val_cids: List[str] = []

    with open(train_in) as f:
        for line in f:
            r = json.loads(line)
            cdir = os.path.dirname(r["images"][0])
            cid = os.path.basename(cdir)
            clip_map[cid] = cdir
            train_cids.append(cid)

    with open(val_in) as f:
        for line in f:
            r = json.loads(line)
            cdir = os.path.dirname(r["images"][0])
            cid = os.path.basename(cdir)
            clip_map[cid] = cdir
            val_cids.append(cid)

    unique_items = sorted(clip_map.items())
    print(f"Total unique clips: {len(unique_items)} (train rows={len(train_cids)}, val rows={len(val_cids)})", flush=True)

    # Load existing Qwen4 captions if partially generated
    cap_path = os.path.join(OUT_DIR, "captions_qwen4_35b.json")
    captions: Dict[str, str] = {}
    if os.path.exists(cap_path):
        try:
            captions = json.load(open(cap_path))
        except Exception:
            captions = {}

    todo_caps = [(i, cid, cdir) for i, (cid, cdir) in enumerate(unique_items) if not captions.get(cid)]
    print(f"Captions already cached: {len(captions)}, remaining for Qwen4-35B-A3B: {len(todo_caps)}", flush=True)

    t0 = time.time()
    # Run CPU stroke_kf 2 compilation and GPU Qwen4-35B-A3B captioning concurrently!
    pool = Pool(64)
    compile_async = pool.map_async(_compile_one_clip, unique_items)

    if todo_caps:
        done = 0
        with ThreadPoolExecutor(max_workers=20) as ex:
            for cid, txt in ex.map(_caption_one, todo_caps):
                if txt:
                    captions[cid] = txt
                done += 1
                if done % 100 == 0 or done == len(todo_caps):
                    el = time.time() - t0
                    print(f"[Qwen4-35B-A3B Captions] {done}/{len(todo_caps)} ({done/max(el,1e-3):.2f} clips/s)", flush=True)
                    with open(cap_path, "w") as out_f:
                        json.dump(captions, out_f, ensure_ascii=False, indent=1)

    print("Waiting for 64-worker CPU `stroke_kf 2` compilation to finish...", flush=True)
    compiled_list = compile_async.get()
    pool.close()
    pool.join()

    codes: Dict[str, str] = {}
    kf_mses: Dict[str, float] = {}
    for cid, code, mse in compiled_list:
        codes[cid] = code
        kf_mses[cid] = mse

    val_mses = [kf_mses[c] for c in val_cids if c in kf_mses]
    train_mses = [kf_mses[c] for c in set(train_cids) if c in kf_mses]
    print(
        f"[stroke_kf 2 Keyframe MSE] Train Mean={np.mean(train_mses):.1f} (Median={np.median(train_mses):.1f}) | "
        f"Val Mean={np.mean(val_mses):.1f} (Median={np.median(val_mses):.1f}, Mean PSNR={np.mean([10*np.log10(255**2/max(m,1e-5)) for m in val_mses]):.2f} dB)",
        flush=True,
    )

    # Save JSONL files
    for split_name, cid_list, out_fn in [
        ("train", train_cids, "stroke_kf2_qwen4_train.jsonl"),
        ("val", val_cids, "stroke_kf2_qwen4_val.jsonl"),
    ]:
        out_p = os.path.join(OUT_DIR, out_fn)
        written = 0
        with open(out_p, "w") as f:
            for cid in cid_list:
                cdir = clip_map[cid]
                f0_img = os.path.join(cdir, "0000.jpg")
                n_frames = len([fn for fn in os.listdir(cdir) if fn.endswith(".jpg")])
                cap = captions.get(cid, "")
                code = codes.get(cid, "")
                if not cap or not code:
                    continue
                user_msg = (
                    f"<image>\nInitial Frame 0 of a {n_frames}-frame 320x240 video clip.\n"
                    f"Target Video Description (by Qwen4):\n{cap}\n\n"
                    f"Synthesize the `stroke_kf 2` brush-stroke keyframes for this {n_frames}-frame clip."
                )
                rec = {
                    "messages": [
                        {"role": "system", "content": STROKE_KF2_SYS_PROMPT},
                        {"role": "user", "content": user_msg},
                        {"role": "assistant", "content": code},
                    ],
                    "images": [f0_img],
                }
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                written += 1
        shutil.copy2(out_p, os.path.join(CFS_DIR, out_fn))
        print(f"Wrote {written} records to {out_p} and synced to CFS.", flush=True)

    shutil.copy2(cap_path, os.path.join(CFS_DIR, "captions_qwen4_35b.json"))
    shutil.copy2(os.path.join(HERE, "stroke_kf.py"), "./data/agent_data/code/stroke_kf.py")
    shutil.copy2(__file__, "./data/agent_data/code/make_qwen4_stroke_data.py")
    print(f"ALL DONE in {time.time() - t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()

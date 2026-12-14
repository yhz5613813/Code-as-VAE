"""End-to-end 2-Stage Blind Video Generation Evaluator:
  Stage A (`Qwen3.5-9B-stroke-kf2-qwen4` on port 31090):
    Input: ONLY Frame 0 (<image>) + Qwen4 chronological description
    Output: `stroke_kf 2` brush-stroke keyframe program -> decoded blind from Frame 0
  Stage B (`Qwen3.5-9B-agent-grpo` on port 31091):
    Input: 16 sampled Stage-A synthesized keyframes
    Output: `plan 2` / `proglat` compressed program -> reconstructed video
"""
from __future__ import annotations

import base64
from concurrent.futures import ThreadPoolExecutor
import json
import os
import shutil
import subprocess
import sys
import time
import urllib.request

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import format_sft as FS  # noqa: E402
import plan as PL  # noqa: E402
import proglat as pl  # noqa: E402
import stroke_kf as SK  # noqa: E402

OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))
STAGE_A_URL = "http://127.0.0.1:31090/v1/chat/completions"
STAGE_B_URL = "http://127.0.0.1:31091/v1/chat/completions"
OUT_DIR = "./outputs/demo_videos/two_stage_qwen4_gen"
FF = "/usr/local/bin/ffmpeg"


def to_b64(p: str) -> str:
    with open(p, "rb") as f:
        return "data:image/jpeg;base64," + base64.b64encode(f.read()).decode("ascii")


def img_to_b64(bgr: np.ndarray) -> str:
    _, buf = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
    return "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode("ascii")


def load_frames_safe(cdir: str):
    paths = sorted(os.path.join(cdir, fn) for fn in os.listdir(cdir) if fn.endswith(".jpg"))
    return [SK.bgr_to_i420(cv2.imread(p)) for p in paths]


def eval_one(r: dict) -> dict:
    cdir = os.path.dirname(r["images"][0])
    cid = os.path.basename(cdir)
    frames_gt = load_frames_safe(cdir)
    n = len(frames_gt)
    f0 = frames_gt[0]
    w, h = f0[0].shape[1], f0[0].shape[0]

    sys_a = r["messages"][0]["content"].replace("(<image>)", "(Frame 0)").replace("<image>", "Frame 0")
    usr_a = r["messages"][1]["content"].replace("<image>\n", "").replace("<image>", "Frame 0")

    payload_a = {
        "model": "qwen35-stroke-kf2",
        "messages": [
            {"role": "system", "content": sys_a},
            {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": to_b64(r["images"][0])}},
                    {"type": "text", "text": usr_a},
                ],
            },
        ],
        "temperature": 0.1,
        "max_tokens": 4096,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    req_a = urllib.request.Request(
        STAGE_A_URL,
        data=json.dumps(payload_a).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with OPENER.open(req_a, timeout=120) as resp:
        pred_stroke_code = json.loads(resp.read().decode("utf-8"))["choices"][0]["message"]["content"].strip()

    stage_a_frames = SK.decode_stroke_keyframes(pred_stroke_code, f0)

    step = max(1, n // 16)
    idx = list(range(0, n, step))[:16]
    content_b = [{"type": "image_url", "image_url": {"url": img_to_b64(SK.i420_to_bgr(stage_a_frames[i]))}} for i in idx]
    budget = 65536
    idx_str = ", ".join(str(i) for i in idx[:6]) + (", ..." if len(idx) > 6 else "")
    prompt_b = (
        f"\nThese are {len(idx)} of the {n} frames of a {w}x{h} clip (frames {idx_str}). "
        f"Write a program of at most {budget} bytes that reproduces all {n} frames."
    )
    content_b.append({"type": "text", "text": prompt_b})
    payload_b = {
        "model": "qwen35-agent",
        "messages": [
            {"role": "system", "content": FS.SYSTEM},
            {"role": "user", "content": content_b},
        ],
        "temperature": 0.0,
        "max_tokens": 2048,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    req_b = urllib.request.Request(
        STAGE_B_URL,
        data=json.dumps(payload_b).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with OPENER.open(req_b, timeout=120) as resp:
        pred_plan = json.loads(resp.read().decode("utf-8"))["choices"][0]["message"]["content"].strip()

    try:
        clean_plan = pred_plan
        if "```" in clean_plan:
            clean_plan = clean_plan.split("```")[1]
            if clean_plan.startswith("proglat") or clean_plan.startswith("plan"):
                clean_plan = "\n".join(clean_plan.splitlines()[1:]) if not clean_plan.startswith("plan ") else clean_plan
        prog_b = PL.realize(clean_plan.strip(), stage_a_frames)
        stage_b_frames = pl.decode(prog_b)
        b_valid = True
        b_bytes = len(prog_b.to_bytes())
    except Exception:
        stage_b_frames = stage_a_frames
        b_valid = False
        b_bytes = 0

    gt_stroke_code = r["messages"][-1]["content"]
    oracle_a_frames = SK.decode_stroke_keyframes(gt_stroke_code, f0)
    anchor_ts = sorted(set(int(round(x)) for x in np.linspace(0, n - 1, 7)))[1:]
    oracle_kf_mse = float(np.mean([np.mean((frames_gt[tk][0].astype(float) - oracle_a_frames[tk][0].astype(float)) ** 2) for tk in anchor_ts]))

    f0_mse = float(np.mean([np.mean((frames_gt[t][0].astype(float) - f0[0].astype(float)) ** 2) for t in range(1, n)]))
    sa_mse = float(np.mean([np.mean((frames_gt[t][0].astype(float) - stage_a_frames[t][0].astype(float)) ** 2) for t in range(1, n)]))
    sb_vs_sa_mse = float(np.mean([np.mean((stage_a_frames[t][0].astype(float) - stage_b_frames[t][0].astype(float)) ** 2) for t in range(n)]))
    sb_vs_sa_psnr = float(10 * np.log10(255**2 / max(sb_vs_sa_mse, 1e-5)))

    mp4_path = os.path.join(OUT_DIR, f"{cid}_{n}f.mp4")
    tmp_dir = os.path.join(OUT_DIR, f"_tmp_{cid}")
    os.makedirs(tmp_dir, exist_ok=True)
    for t in range(n):
        im_gt = SK.i420_to_bgr(frames_gt[t])
        im_ora = SK.i420_to_bgr(oracle_a_frames[t])
        im_sa = SK.i420_to_bgr(stage_a_frames[t])
        im_sb = SK.i420_to_bgr(stage_b_frames[t])
        for im, lbl in [
            (im_gt, f"Ground Truth (t={t}/{n-1})"),
            (im_ora, f"StrokeKF2 Target (KF MSE {oracle_kf_mse:.0f})"),
            (im_sa, "StageA: Blind Gen Keyframes"),
            (im_sb, f"StageB: GRPO Recon ({sb_vs_sa_psnr:.1f}dB)"),
        ]:
            cv2.rectangle(im, (0, 0), (265, 22), (0, 0, 0), -1)
            cv2.putText(im, lbl, (5, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 255, 180), 1, cv2.LINE_AA)
        panel = np.hstack([im_gt, im_ora, im_sa, im_sb])
        cv2.imwrite(os.path.join(tmp_dir, f"{t:04d}.jpg"), panel)

    subprocess.run(
        [FF, "-y", "-framerate", "8", "-i", os.path.join(tmp_dir, "%04d.jpg"), "-c:v", "libo264rt", "-b:v", "2500k", "-pix_fmt", "yuv420p", mp4_path],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    shutil.rmtree(tmp_dir, ignore_errors=True)
    with open(os.path.join(OUT_DIR, f"{cid}.stroke_kf2.txt"), "w") as f:
        f.write(pred_stroke_code + "\n")

    return {
        "cid": cid,
        "n": n,
        "f0_mse": f0_mse,
        "oracle_kf_mse": oracle_kf_mse,
        "sa_mse": sa_mse,
        "sb_vs_sa_mse": sb_vs_sa_mse,
        "sb_vs_sa_psnr": sb_vs_sa_psnr,
        "b_valid": b_valid,
        "b_bytes": b_bytes,
        "mp4": mp4_path,
    }


def main() -> None:
    os.makedirs(OUT_DIR, exist_ok=True)
    with open("./data/agent_data/gen_sft/stroke_kf2_qwen4_val.jsonl") as f:
        val_rows = [json.loads(line) for line in f]

    selected = []
    for r in val_rows:
        cdir = os.path.dirname(r["images"][0])
        cid = os.path.basename(cdir)
        if any(k in cid for k in ["96047", "P17_juice", "P32_coffee", "P35_sandwich", "P37_cereal", "1FIGA", "FtRGOg", "ufrTSC", "rend_"]):
            selected.append(r)
        if len(selected) >= 16:
            break

    t0 = time.time()
    with ThreadPoolExecutor(max_workers=8) as ex:
        results = list(ex.map(eval_one, selected))

    json.dump(results, open(os.path.join(OUT_DIR, "eval_summary.json"), "w"), indent=2)
    print(f"Evaluated {len(results)} clips in {time.time() - t0:.1f}s:")
    for r in results:
        print(
            f"  {r['cid']:30s} ({r['n']:2d}f) | StaticF0: {r['f0_mse']:7.1f} | TargetKF: {r['oracle_kf_mse']:6.1f} "
            f"| BlindGen: {r['sa_mse']:6.1f} | StageB_GRPO: {r['sb_vs_sa_psnr']:5.2f} dB ({r['b_bytes']} B) | {r['mp4']}"
        )


if __name__ == "__main__":
    main()

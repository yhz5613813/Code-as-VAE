"""Head-to-head evaluation comparing SFT (Qwen3.5-9B-agent-sft) vs GRPO (Qwen3.5-9B-agent-grpo)
using the live SGLang server (`http://127.0.0.1:31090`) with hot weight switching.

Evaluates:
1. 64 unseen `plan` validation clips:
   - Valid executable rate (%)
   - Reconstructed PSNR (dB)
   - Compressed bitstream size (Bytes) & Compression ratio
   - Rate-Distortion score (`reward_rd`) and GRPO `ProglatRDReward`
2. 48 unseen `traj_multiturn` interactive tool-calling clips:
   - Multi-turn closed-loop MSE reduction (`init_mse -> final_mse`, % drop)
   - Remaining macroblocks above threshold (`init_hot -> final_hot`, % zeroed)
   - Average interactive turns & refreshed macroblocks budget
   - Anti-leakage CoT integrity rate (`qwen4_cot.validate`)
3. Renders side-by-side comparison MP4s & keyframe grids (`Original | SFT | GRPO`).
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import json
import os
import re
import shutil
import subprocess
import sys
import time
from typing import Any, Dict, List
import urllib.request

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import make_trajectories as MT  # noqa: E402
import plan as PL  # noqa: E402
import proglat as pl  # noqa: E402
import proglat_rl_plugin as P  # noqa: E402
import qwen4_cot as QC  # noqa: E402
import reward as R  # noqa: E402

SGL_URL = "http://127.0.0.1:31090"
ADMIN_KEY = "rl-admin-key"
FF = "/usr/local/bin/ffmpeg"


def switch_sglang_weights(model_dir: str) -> float:
    t0 = time.time()
    req = urllib.request.Request(
        f"{SGL_URL}/update_weights_from_disk",
        data=json.dumps({"model_path": model_dir, "flush_cache": True}).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {ADMIN_KEY}",
        },
    )
    with urllib.request.urlopen(req, timeout=180) as resp:
        res = json.loads(resp.read().decode("utf-8"))
    assert res.get("success", True), f"Failed to switch weights: {res}"
    dt = time.time() - t0
    print(f"[SGLang] Switched weights to {model_dir} in {dt:.2f}s", flush=True)
    return dt


def eval_single_plan(row: Dict[str, Any]) -> Dict[str, Any]:
    msgs = [m for m in row["messages"] if m["role"] != "assistant"]
    imgs = row.get("images", [])
    oai_msgs = P._messages_to_oai(msgs, imgs)
    content, _ = P._call_sglang_http(SGL_URL, oai_msgs, temp=0.0, top_p=1.0, max_tokens=1536, seed=42)
    clean = re.sub(r"^<think>.*?</think>\s*", "", content or "", flags=re.DOTALL).strip()
    first_img = imgs[0]["path"] if isinstance(imgs[0], dict) else str(imgs[0])
    frames = P._get_clip_frames(first_img)
    budget = row.get("budget_bytes")
    b = budget if (budget and budget > 0) else None
    sc = R.score(clean, frames, budget=b)
    orm_rew = P._score_single_plan_worker((
        clean,
        first_img,
        int(budget or 0),
        float(row.get("ref_rd", 0.0)),
        float(row.get("ref_psnr", 0.0)),
        int(row.get("ref_bytes", 0)),
    ))
    h, w = frames[0][0].shape
    raw_bytes = len(frames) * w * h * 3
    comp_bytes = int(sc.get("bytes", 0)) if sc.get("valid") else raw_bytes
    return {
        "valid": bool(sc.get("valid", False)),
        "psnr": float(sc.get("psnr", 0.0)) if sc.get("valid") else 0.0,
        "bytes": comp_bytes,
        "raw_bytes": raw_bytes,
        "compression_ratio": float(raw_bytes / max(comp_bytes, 1)) if sc.get("valid") else 1.0,
        "reward_rd": float(sc.get("reward_rd", 0.0)) if sc.get("valid") else -5.0,
        "within_budget": bool(sc.get("within_budget", True)) if sc.get("valid") else False,
        "orm_reward": float(orm_rew),
        "plan_text": clean,
        "first_img": first_img,
        "ref_psnr": float(row.get("ref_psnr", 0.0)),
        "ref_bytes": int(row.get("ref_bytes", 0)),
        "ref_rd": float(row.get("ref_rd", 0.0)),
    }


def eval_single_multiturn_traj(row: Dict[str, Any]) -> Dict[str, Any]:
    msgs = [dict(m) for m in row["messages"] if m["role"] != "assistant"]
    img_paths = [img["path"] if isinstance(img, dict) else str(img) for img in row.get("images", [])]
    prev_frame = P._load_single_i420(img_paths[0])
    target_frame = P._load_single_i420(img_paths[1])
    tau = int(row.get("tau") or 64)

    cur_frame = prev_frame
    init_err, init_hot = MT.err(cur_frame, target_frame, tau)
    num_tool_calls = 0
    total_refreshed = 0
    committed = False
    valid_cot_turns = 0
    total_asst_turns = 0
    actions_taken: List[str] = []

    for turn_idx in range(4):
        oai_msgs = P._messages_to_oai(msgs, img_paths)
        content, _ = P._call_sglang_http(SGL_URL, oai_msgs, temp=0.0, top_p=1.0, max_tokens=220, seed=42 + turn_idx)
        msgs.append({"role": "assistant", "content": content})
        total_asst_turns += 1

        comp = re.sub(r"^<think>.*?</think>\s*", "", content or "", flags=re.DOTALL).strip()
        pr_act = P.ACTION_FULL_RE.search(comp)
        if pr_act and "Thought:" in comp:
            th = comp.split("Action:", 1)[0].replace("Thought:", "").strip()
            seen_text = "\n".join(m["content"] for m in msgs[:-1] if isinstance(m.get("content"), str))
            v_th, _ = QC.validate(th, seen_text, pr_act.group(1), "")
            if v_th is not None:
                valid_cot_turns += 1

        m_act = P.ACTION_RE.search(comp)
        if not m_act:
            break
        t_name = m_act.group(1).strip()
        t_args = m_act.group(2).strip()
        actions_taken.append(f"{t_name}({t_args})")
        if t_name == "commit":
            committed = True
            break
        num_tool_calls += 1
        cur_frame, obs_str, blk_ref = P._execute_tool_step(cur_frame, target_frame, tau, t_name, t_args)
        total_refreshed += blk_ref
        msgs.append({"role": "user", "content": obs_str})

    final_err, final_hot = MT.err(cur_frame, target_frame, tau)
    i_mse = float(init_err[0])
    f_mse = float(final_err[0])
    g_mse = float(row.get("gt_final_mse") or f_mse)

    rinfo = {
        "is_multiturn_traj": True,
        "init_mse": i_mse,
        "final_mse": f_mse,
        "init_hot": int(init_hot),
        "final_hot": int(final_hot),
        "num_tool_calls": num_tool_calls,
        "blocks_refreshed": total_refreshed,
        "committed": committed,
    }
    orm_rd = P.ProglatRDReward()(
        completions=[msgs[-1]["content"]],
        task_type=["traj_multiturn"],
        rollout_infos=[rinfo],
        init_mse=[i_mse],
        gt_final_mse=[g_mse],
    )[0]

    return {
        "init_mse": i_mse,
        "final_mse": f_mse,
        "gt_final_mse": g_mse,
        "mse_reduction_pct": float((i_mse - f_mse) / max(i_mse, 1e-6) * 100.0),
        "init_hot": int(init_hot),
        "final_hot": int(final_hot),
        "zero_hot_achieved": int(final_hot == 0),
        "num_turns": total_asst_turns,
        "num_tool_calls": num_tool_calls,
        "blocks_refreshed": total_refreshed,
        "committed": int(committed),
        "cot_integrity": float(valid_cot_turns / max(total_asst_turns, 1)),
        "orm_reward": float(orm_rd),
        "actions": " -> ".join(actions_taken),
        "messages": msgs,
    }


def evaluate_model_on_val(model_name: str, model_dir: str, val_rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    switch_sglang_weights(model_dir)
    plan_rows = [r for r in val_rows if r.get("task_type") == "plan"]
    traj_rows = [r for r in val_rows if r.get("task_type") == "traj_multiturn"]

    t0 = time.time()
    with ThreadPoolExecutor(max_workers=16) as ex:
        plan_res = list(ex.map(eval_single_plan, plan_rows))
        traj_res = list(ex.map(eval_single_multiturn_traj, traj_rows))
    dt = time.time() - t0

    valid_plans = [r for r in plan_res if r["valid"]]
    summary = {
        "model": model_name,
        "eval_time_sec": round(dt, 2),
        "plan_count": len(plan_res),
        "plan_valid_rate": round(len(valid_plans) / max(len(plan_res), 1) * 100.0, 2),
        "plan_mean_psnr": round(float(np.mean([r["psnr"] for r in valid_plans])), 3),
        "plan_median_psnr": round(float(np.median([r["psnr"] for r in valid_plans])), 3),
        "plan_mean_bytes": round(float(np.mean([r["bytes"] for r in valid_plans])), 1),
        "plan_mean_compression_ratio": round(float(np.mean([r["compression_ratio"] for r in valid_plans])), 2),
        "plan_mean_reward_rd": round(float(np.mean([r["reward_rd"] for r in valid_plans])), 4),
        "plan_mean_orm_reward": round(float(np.mean([r["orm_reward"] for r in plan_res])), 4),
        "plan_within_budget_rate": round(float(np.mean([r["within_budget"] for r in valid_plans])) * 100.0, 2),
        "traj_count": len(traj_res),
        "traj_mean_init_mse": round(float(np.mean([r["init_mse"] for r in traj_res])), 2),
        "traj_mean_final_mse": round(float(np.mean([r["final_mse"] for r in traj_res])), 2),
        "traj_mean_mse_reduction_pct": round(float(np.mean([r["mse_reduction_pct"] for r in traj_res])), 2),
        "traj_zero_hot_rate_pct": round(float(np.mean([r["zero_hot_achieved"] for r in traj_res])) * 100.0, 2),
        "traj_mean_final_hot": round(float(np.mean([r["final_hot"] for r in traj_res])), 2),
        "traj_mean_turns": round(float(np.mean([r["num_turns"] for r in traj_res])), 2),
        "traj_mean_refreshed_blocks": round(float(np.mean([r["blocks_refreshed"] for r in traj_res])), 2),
        "traj_commit_rate_pct": round(float(np.mean([r["committed"] for r in traj_res])) * 100.0, 2),
        "traj_cot_integrity_pct": round(float(np.mean([r["cot_integrity"] for r in traj_res])) * 100.0, 2),
        "traj_mean_orm_reward": round(float(np.mean([r["orm_reward"] for r in traj_res])), 4),
    }
    print(json.dumps(summary, indent=2), flush=True)
    return {"summary": summary, "plan_details": plan_res, "traj_details": traj_res}


def i420_to_bgr(frame):
    y, u, v = frame
    h, w = y.shape
    yuv = np.zeros((h * 3 // 2, w), dtype=np.uint8)
    yuv[:h, :] = y
    yuv[h:h + h // 4, :] = u.reshape(h // 4, w)
    yuv[h + h // 4:, :] = v.reshape(h // 4, w)
    return cv2.cvtColor(yuv, cv2.COLOR_YUV2BGR_I420)


def render_comparison_video(clip_name: str, frames, sft_plan: str, grpo_plan: str, out_dir: str):
    os.makedirs(out_dir, exist_ok=True)
    sft_prog = PL.realize(sft_plan, frames)
    sft_rec = pl.decode(sft_prog)
    sft_sc = R.score(sft_prog, frames)

    grpo_prog = PL.realize(grpo_plan, frames)
    grpo_rec = pl.decode(grpo_prog)
    grpo_sc = R.score(grpo_prog, frames)

    h, w = frames[0][0].shape
    n = len(frames)
    banner_h = 36
    canvas_w = w * 3
    canvas_h = h + banner_h

    raw_rgb_frames = []
    for t in range(n):
        orig_bgr = i420_to_bgr(frames[t])
        sft_bgr = i420_to_bgr(sft_rec[t])
        grpo_bgr = i420_to_bgr(grpo_rec[t])

        canvas = np.zeros((canvas_h, canvas_w, 3), dtype=np.uint8)
        canvas[:banner_h, :] = (28, 28, 28)
        cv2.putText(canvas, f"Original ({w}x{h}, f={t})", (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (240, 240, 240), 1, cv2.LINE_AA)
        cv2.putText(canvas, f"SFT: {sft_sc['psnr']:.2f}dB | {sft_sc['bytes']}B", (w + 10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (120, 210, 255), 1, cv2.LINE_AA)
        cv2.putText(canvas, f"GRPO: {grpo_sc['psnr']:.2f}dB | {grpo_sc['bytes']}B", (2 * w + 10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (120, 255, 150), 1, cv2.LINE_AA)

        canvas[banner_h:, :w] = orig_bgr
        canvas[banner_h:, w:2 * w] = sft_bgr
        canvas[banner_h:, 2 * w:3 * w] = grpo_bgr
        raw_rgb_frames.append(canvas)

    mp4_path = os.path.join(out_dir, f"{clip_name}_sft_vs_grpo.mp4")
    proc = subprocess.Popen(
        [
            FF, "-y", "-v", "error",
            "-f", "rawvideo", "-pix_fmt", "bgr24",
            "-s", f"{canvas_w}x{canvas_h}", "-r", "8",
            "-i", "-",
            "-c:v", "libo264rt", "-b:v", "2500k", "-pix_fmt", "yuv420p",
            mp4_path,
        ],
        stdin=subprocess.PIPE,
    )
    for frm in raw_rgb_frames:
        proc.stdin.write(frm.tobytes())
    proc.stdin.close()
    proc.wait()

    key_idxs = sorted(set([0, n // 3, (2 * n) // 3, n - 1]))
    grid = np.concatenate([raw_rgb_frames[k] for k in key_idxs], axis=0)
    jpg_path = os.path.join(out_dir, f"{clip_name}_sft_vs_grpo_keyframes.jpg")
    cv2.imwrite(jpg_path, grid, [int(cv2.IMWRITE_JPEG_QUALITY), 93])
    return {
        "clip": clip_name,
        "sft_psnr": round(float(sft_sc["psnr"]), 2),
        "sft_bytes": int(sft_sc["bytes"]),
        "sft_rd": round(float(sft_sc["reward_rd"]), 3),
        "grpo_psnr": round(float(grpo_sc["psnr"]), 2),
        "grpo_bytes": int(grpo_sc["bytes"]),
        "grpo_rd": round(float(grpo_sc["reward_rd"]), 3),
        "mp4_path": mp4_path,
        "jpg_path": jpg_path,
    }


def main():
    val_path = "./data/agent_data/rl/rl_multiturn_val.jsonl"
    val_rows = [json.loads(line) for line in open(val_path) if line.strip()]

    sft_dir = "./models/Qwen3.5-9B-agent-sft"
    grpo_dir = "./models/Qwen3.5-9B-agent-grpo"

    print("=== Evaluating SFT (Qwen3.5-9B-agent-sft) ===")
    sft_res = evaluate_model_on_val("Qwen3.5-9B-agent-sft", sft_dir, val_rows)

    print("=== Evaluating GRPO (Qwen3.5-9B-agent-grpo) ===")
    grpo_res = evaluate_model_on_val("Qwen3.5-9B-agent-grpo", grpo_dir, val_rows)

    # Pick top improved plan clips to render side-by-side SFT vs GRPO MP4s
    out_video_dir = "./outputs/demo_videos/grpo_vs_sft"
    cfs_video_dir = "./data/agent_data/sglang_demo_videos/grpo_vs_sft"
    os.makedirs(out_video_dir, exist_ok=True)
    os.makedirs(cfs_video_dir, exist_ok=True)

    diffs = []
    for idx, (sr, gr) in enumerate(zip(sft_res["plan_details"], grpo_res["plan_details"])):
        if sr["valid"] and gr["valid"]:
            gain = (gr["orm_reward"] - sr["orm_reward"]) + 0.5 * (gr["psnr"] - sr["psnr"])
            diffs.append((gain, idx, sr, gr))
    diffs.sort(key=lambda x: x[0], reverse=True)

    rendered_demos = []
    for rank, (gain, idx, sr, gr) in enumerate(diffs[:3]):
        clip_dir = os.path.basename(os.path.dirname(sr["first_img"]))
        clip_name = f"val_clip_{idx:02d}_{clip_dir[:28]}"
        frames = P._get_clip_frames(sr["first_img"])
        info = render_comparison_video(clip_name, frames, sr["plan_text"], gr["plan_text"], out_video_dir)
        rendered_demos.append(info)
        for fn in os.listdir(out_video_dir):
            shutil.copy2(os.path.join(out_video_dir, fn), os.path.join(cfs_video_dir, fn))

    report = {
        "sft_summary": sft_res["summary"],
        "grpo_summary": grpo_res["summary"],
        "rendered_demos": rendered_demos,
    }
    for out_p in [
        "./data/agent_data/rl/eval_grpo_vs_sft.json",
        "./data/agent_data/rl/eval_grpo_vs_sft.json",
    ]:
        with open(out_p, "w") as f:
            json.dump(report, f, indent=2, ensure_ascii=False)
    print("=== Saved Full Comparison Report ===")
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

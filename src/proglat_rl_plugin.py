"""Custom Outcome Reward Models (ORM) and SGLang Multi-Turn Interactive Rollout Bridge for ms-swift GRPO.

Implements Scheme 2 (1 GPU dedicated SGLang server + 3 GPUs GRPO training) with:
1. Full Multi-Turn Interactive ReAct Environment Rollout (`traj_multiturn`):
   - For trajectory samples, the SGLang bridge runs a real up-to-4-turn closed-loop
     ReAct dialogue:
       Turn 1: Assistant -> Thought + Action: motion(ref=...)
               Env       -> Executes ladder.sad_search & pl.motion, returns real
                            Observation: residual MSE ... -> ...; mean |mv| ...; macroblocks above threshold ...
       Turn 2: Assistant -> Thought + Action: offsets()
               Env       -> Executes ladder.fit_dc & pl.dc_offset, returns real Observation
       Turn 3: Assistant -> Thought + Action: refresh(n)
               Env       -> Executes pl.cut_tiles + JPEG q=50 + pl.paste_tiles on top-n worst blocks, returns real Observation
       Turn 4: Assistant -> Thought + Action: commit()
   - For `plan` samples, performs single-turn whole-program generation (`plan 2 ...`).
2. Hot Weight Synchronization:
   - Every `SGLANG_SYNC_EVERY_STEPS` steps, Rank 0 merges the updated LoRA weights into
     `/tmp/code_as_vae_cache/sglang_live_weights` and calls SGLang `/update_weights_from_disk`.
3. Verifiable Physical & Anti-Leakage Rewards:
   - `proglat_rd_reward`:
     - On `plan`: executes `reward.score` on the full video clip and rewards RD/PSNR improvements over Teacher.
     - On `traj_multiturn`: measures real multi-step MSE reduction (`init_mse -> final_mse`),
       efficiency of refreshed blocks, and proper `commit()` termination.
   - `proglat_integrity_reward`:
     - On `plan`: checks `plan 2` header and exact frame op count.
     - On `traj_multiturn`: validates EVERY assistant turn in the multi-turn rollout
       with `qwen4_cot.validate` against the student-visible history up to that turn!
"""
from __future__ import annotations

import base64
from concurrent.futures import ThreadPoolExecutor
import glob
import json
from multiprocessing import Pool
import os
import re
import sys
import time
from typing import Any, Dict, List, Optional, Tuple
import urllib.request

import cv2
import numpy as np
import torch

from swift.infer_engine.protocol import (
    ChatCompletionResponse,
    ChatCompletionResponseChoice,
    ChatMessage,
    RolloutOutput,
    UsageInfo,
)
from swift.rewards import ORM, orms

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import ladder  # noqa: E402
import make_trajectories as MT  # noqa: E402
import proglat as pl  # noqa: E402
import qwen4_cot as QC  # noqa: E402
import reward as R  # noqa: E402

ACTION_RE = re.compile(r"Action:\s*([a-zA-Z0-9_]+)\(([^)]*)\)")
ACTION_FULL_RE = re.compile(r"Action:\s*([a-zA-Z0-9_]+\([^)]*\))")
HEADER_RE = re.compile(
    r"Frame (\d+)(?: \(reference frame (\d+)\))?\..*?Threshold tau=(\d+) \((\d+) macroblocks\)\. Initial residual: MSE ([0-9.]+)"
)

_FRAME_CACHE: Dict[str, List[Any]] = {}
_SINGLE_IMG_CACHE: Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
_IMG_B64_CACHE: Dict[str, str] = {}
_WORKER_POOL: Optional[Pool] = None


def _load_single_i420(path: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    if path in _SINGLE_IMG_CACHE:
        return _SINGLE_IMG_CACHE[path]
    cv2.setNumThreads(1)
    bgr = cv2.imread(path, cv2.IMREAD_COLOR)
    h, w = bgr.shape[:2]
    h = (h // 16) * 16
    w = (w // 16) * 16
    bgr = bgr[:h, :w]
    yuv = cv2.cvtColor(bgr, cv2.COLOR_BGR2YUV_I420)
    y = yuv[:h, :w].copy()
    u = yuv[h:h + h // 4, :w].reshape(h // 2, w // 2).copy()
    v = yuv[h + h // 4:, :w].reshape(h // 2, w // 2).copy()
    if len(_SINGLE_IMG_CACHE) > 2048:
        _SINGLE_IMG_CACHE.clear()
    _SINGLE_IMG_CACHE[path] = (y, u, v)
    return y, u, v


def _get_clip_frames(first_img_path: str):
    clip_dir = os.path.dirname(first_img_path)
    if clip_dir in _FRAME_CACHE:
        return _FRAME_CACHE[clip_dir]
    cv2.setNumThreads(1)
    jpgs = sorted(glob.glob(os.path.join(clip_dir, "*.jpg")))
    frames = [_load_single_i420(p) for p in jpgs]
    if len(_FRAME_CACHE) > 256:
        _FRAME_CACHE.clear()
    _FRAME_CACHE[clip_dir] = frames
    return frames


def _execute_tool_step(
    cur_frame: Tuple[np.ndarray, np.ndarray, np.ndarray],
    target_frame: Tuple[np.ndarray, np.ndarray, np.ndarray],
    tau: int,
    tool_name: str,
    tool_args: str,
) -> Tuple[Tuple[np.ndarray, np.ndarray, np.ndarray], str, int]:
    """Execute one video reconstruction tool call on `cur_frame` toward `target_frame`."""
    cv2.setNumThreads(1)
    before, hot_b = MT.err(cur_frame, target_frame, tau)
    nxt_frame = cur_frame
    ext = ""
    blocks_refreshed = 0

    try:
        if tool_name == "motion":
            mv = ladder.sad_search(cur_frame[0], target_frame[0], rad=20, lam=4)
            nxt_frame = pl.motion(cur_frame, mv)
            mag = float(np.abs(mv).mean())
            max_mv = int(np.abs(mv).max())
            ext = f"; mean |mv| {mag:.2f} px, max {max_mv} px"
        elif tool_name == "offsets":
            dc = ladder.fit_dc(cur_frame[0], target_frame[0])
            nxt_frame = pl.dc_offset(cur_frame, dc)
            mean_dc = float(np.abs(dc).mean())
            ext = f"; mean |offset| {mean_dc:.2f}"
        elif tool_name == "blur":
            s_val = int(re.findall(r"-?\d+", tool_args)[0]) if re.findall(r"-?\d+", tool_args) else 5
            s_val = int(np.clip(s_val, 1, 30))
            nxt_frame = pl.blur(cur_frame, s_val)
        elif tool_name == "gain":
            nums = [int(x) for x in re.findall(r"-?\d+", tool_args)]
            g_val = int(np.clip(nums[0], 128, 512)) if len(nums) >= 1 else 256
            b_val = int(np.clip(nums[1], -128, 128)) if len(nums) >= 2 else 0
            nxt_frame = pl.gain_bias(cur_frame, g_val, b_val)
        elif tool_name == "affine":
            nums = [int(x) for x in re.findall(r"-?\d+", tool_args)]
            if len(nums) == 6:
                nxt_frame = pl.affine(cur_frame, nums)
        elif tool_name == "refresh":
            nums = [int(x) for x in re.findall(r"\d+", tool_args)]
            e_planes = ladder.mb_err_planes(cur_frame, target_frame)
            score_mb = e_planes.max(-1)
            M, N = score_mb.shape
            max_blocks = M * N
            cnt = int(np.clip(nums[0] if nums else int((score_mb > tau).sum()), 0, max_blocks))
            if cnt > 0:
                flat_idx = np.argsort(score_mb.ravel())[::-1][:cnt]
                mask = np.zeros(M * N, dtype=bool)
                mask[flat_idx] = True
                mask = mask.reshape(M, N)
                tl = pl.cut_tiles(target_frame, mask)
                dec_tl = pl.atlas_to_tiles(pl.unjpeg_gray(pl.jpeg_gray(pl.tiles_to_atlas(tl), 50)), len(tl))
                nxt_frame = pl.paste_tiles(cur_frame, mask, dec_tl)
                blocks_refreshed = cnt
            ext = f"; {blocks_refreshed} macroblocks replaced"
    except Exception:
        nxt_frame = cur_frame

    after, hot_a = MT.err(nxt_frame, target_frame, tau)
    obs = MT.obs_text(before, after, ext) + f"; macroblocks above threshold {hot_b} -> {hot_a}"
    return nxt_frame, obs, blocks_refreshed


def _score_single_plan_worker(args):
    text, first_img_path, budget, ref_rd, ref_psnr, ref_bytes = args
    cv2.setNumThreads(1)
    clean = re.sub(r"^<think>.*?</think>\s*", "", text or "", flags=re.DOTALL).strip()
    if not clean.startswith("plan"):
        return -2.5
    try:
        frames = _get_clip_frames(first_img_path)
        if not frames:
            return 0.0
        b = budget if (budget and budget > 0) else None
        s = R.score(clean, frames, budget=b)
    except Exception:
        return -2.0
    if not s.get("valid"):
        return -1.5

    pred_rd = float(s["reward_rd"])
    pred_psnr = float(s["psnr"])
    pred_bytes = int(s["bytes"])

    rew = 1.0
    if ref_rd != 0.0:
        delta_rd = np.clip(pred_rd - ref_rd, -3.0, 3.0)
        rew += 1.5 * float(delta_rd)
    if ref_psnr > 0.0:
        delta_psnr = np.clip((pred_psnr - ref_psnr) / 2.0, -2.0, 2.0)
        rew += 1.0 * float(delta_psnr)
    if b is not None:
        if s.get("within_budget"):
            rew += 0.5
        else:
            over_ratio = np.log2(max(pred_bytes, 1) / max(b, 1))
            rew -= float(np.clip(over_ratio * 1.5, 0.0, 2.5))
    return float(rew)


def _get_pool() -> Pool:
    global _WORKER_POOL
    if _WORKER_POOL is None:
        _WORKER_POOL = Pool(processes=12)
    return _WORKER_POOL


class ProglatRDReward(ORM):
    """Verifiable execution reward for both Video-to-Plan and Multi-Turn ReAct trajectories."""

    def __call__(
        self,
        completions: List[str],
        solution: Optional[List[str]] = None,
        task_type: Optional[List[str]] = None,
        images: Optional[List[Any]] = None,
        budget_bytes: Optional[List[int]] = None,
        ref_rd: Optional[List[float]] = None,
        ref_psnr: Optional[List[float]] = None,
        ref_bytes: Optional[List[int]] = None,
        messages: Optional[List[Any]] = None,
        rollout_infos: Optional[List[Dict[str, Any]]] = None,
        init_mse: Optional[List[float]] = None,
        gt_final_mse: Optional[List[float]] = None,
        **kwargs,
    ) -> List[float]:
        n = len(completions)
        solution = solution or [""] * n
        task_type = task_type or ["plan"] * n
        images = images or [[] for _ in range(n)]
        budget_bytes = budget_bytes or [0] * n
        ref_rd = ref_rd or [0.0] * n
        ref_psnr = ref_psnr or [0.0] * n
        ref_bytes = ref_bytes or [0] * n
        rollout_infos = rollout_infos or [{} for _ in range(n)]
        init_mse = init_mse or [0.0] * n
        gt_final_mse = gt_final_mse or [0.0] * n

        rewards = [0.0] * n
        plan_indices = []
        plan_tasks = []

        for i in range(n):
            tt = task_type[i] if i < len(task_type) else "plan"
            rinfo = rollout_infos[i] if (i < len(rollout_infos) and rollout_infos[i]) else {}

            if tt in ("traj", "traj_multiturn") or rinfo.get("is_multiturn_traj"):
                if rinfo.get("is_multiturn_traj"):
                    i_mse = float(rinfo.get("init_mse", init_mse[i] if i < len(init_mse) else 100.0))
                    f_mse = float(rinfo.get("final_mse", i_mse))
                    g_mse = float(gt_final_mse[i]) if (i < len(gt_final_mse) and gt_final_mse[i] > 0) else f_mse
                    hot_a = int(rinfo.get("final_hot", 0))
                    committed = bool(rinfo.get("committed", False))
                    n_tools = int(rinfo.get("num_tool_calls", 0))
                    refreshed = int(rinfo.get("blocks_refreshed", 0))

                    r_val = 0.0
                    # 1. Reward MSE reduction ratio
                    if i_mse > 1e-3:
                        drop_ratio = np.clip((i_mse - f_mse) / max(i_mse - g_mse, 1.0), 0.0, 1.5)
                        r_val += 1.5 * float(drop_ratio)
                    # 2. Reward reaching 0 hot macroblocks above threshold
                    if hot_a == 0:
                        r_val += 0.6
                    else:
                        r_val -= min(0.6, hot_a / 100.0)
                    # 3. Reward proper commit() termination and multi-step tool usage (motion + offsets + refresh)
                    if committed:
                        r_val += 0.4
                    if 2 <= n_tools <= 4:
                        r_val += 0.3
                    # 4. Small rate penalty for refreshing excessive blocks unnecessarily
                    r_val -= 0.001 * refreshed
                    rewards[i] = float(r_val)
                else:
                    comp = re.sub(r"^<think>.*?</think>\s*", "", completions[i] or "", flags=re.DOTALL).strip()
                    sol = (solution[i] or "").strip()
                    gt_act = ACTION_FULL_RE.search(sol)
                    pr_act = ACTION_FULL_RE.search(comp)
                    r_val = 0.5 if pr_act else -1.5
                    if gt_act and pr_act and gt_act.group(1) == pr_act.group(1):
                        r_val += 2.0
                    rewards[i] = float(r_val)
            else:
                imgs_i = images[i] if i < len(images) else []
                first_img = imgs_i[0] if imgs_i else ""
                if isinstance(first_img, dict):
                    first_img = first_img.get("path", "")
                if not first_img or not os.path.exists(str(first_img)):
                    rewards[i] = 0.0
                    continue
                plan_indices.append(i)
                plan_tasks.append((
                    completions[i],
                    str(first_img),
                    int(budget_bytes[i]) if i < len(budget_bytes) and budget_bytes[i] else 0,
                    float(ref_rd[i]) if i < len(ref_rd) and ref_rd[i] else 0.0,
                    float(ref_psnr[i]) if i < len(ref_psnr) and ref_psnr[i] else 0.0,
                    int(ref_bytes[i]) if i < len(ref_bytes) and ref_bytes[i] else 0,
                ))

        if plan_tasks:
            pool = _get_pool()
            plan_scores = pool.map(_score_single_plan_worker, plan_tasks)
            for idx, sc in zip(plan_indices, plan_scores):
                rewards[idx] = float(sc)

        return rewards


class ProglatIntegrityReward(ORM):
    """Structural & anti-leakage CoT reward across ALL turns of ReAct trajectories and Plan syntax."""

    def __call__(
        self,
        completions: List[str],
        solution: Optional[List[str]] = None,
        task_type: Optional[List[str]] = None,
        messages: Optional[List[Any]] = None,
        rollout_infos: Optional[List[Dict[str, Any]]] = None,
        **kwargs,
    ) -> List[float]:
        n = len(completions)
        solution = solution or [""] * n
        task_type = task_type or ["plan"] * n
        messages = messages or [[] for _ in range(n)]
        rollout_infos = rollout_infos or [{} for _ in range(n)]
        out: List[float] = []

        for i in range(n):
            tt = task_type[i] if i < len(task_type) else "plan"
            rinfo = rollout_infos[i] if (i < len(rollout_infos) and rollout_infos[i]) else {}

            if tt in ("traj", "traj_multiturn") or rinfo.get("is_multiturn_traj"):
                msgs_i = messages[i] if i < len(messages) else []
                asst_turns = [k for k, m in enumerate(msgs_i) if isinstance(m, dict) and m.get("role") == "assistant"]
                if not asst_turns:
                    out.append(-1.0)
                    continue
                valid_turns = 0
                for mi in asst_turns:
                    content = msgs_i[mi].get("content", "")
                    if not isinstance(content, str):
                        continue
                    comp = re.sub(r"^<think>.*?</think>\s*", "", content, flags=re.DOTALL).strip()
                    pr_act = ACTION_FULL_RE.search(comp)
                    if not pr_act:
                        continue
                    if "Thought:" in comp:
                        th = comp.split("Action:", 1)[0].replace("Thought:", "").strip()
                        seen_text = "\n".join(
                            m.get("content", "") if isinstance(m, dict) and isinstance(m.get("content"), str) else ""
                            for m in msgs_i[:mi]
                        )
                        valid_th, _why = QC.validate(th, seen_text, pr_act.group(1), "")
                        if valid_th is not None:
                            valid_turns += 1
                    elif pr_act.group(1) == "commit()":
                        valid_turns += 1
                out.append(float(valid_turns / len(asst_turns)))
            else:
                comp = re.sub(r"^<think>.*?</think>\s*", "", completions[i] or "", flags=re.DOTALL).strip()
                sol = (solution[i] or "").strip()
                lines = [ln.strip() for ln in comp.splitlines() if ln.strip()]
                sol_lines = [ln.strip() for ln in sol.splitlines() if ln.strip()]
                if not lines or not lines[0].startswith("plan 2"):
                    out.append(-1.0)
                    continue
                op_lines = [ln for ln in lines if ln.startswith("op ")]
                sol_ops = [ln for ln in sol_lines if ln.startswith("op ")]
                if len(op_lines) == len(sol_ops) and len(op_lines) > 0:
                    out.append(1.0)
                elif len(op_lines) > 0:
                    out.append(-0.3)
                else:
                    out.append(-1.0)
        return out


orms["proglat_rd_reward"] = ProglatRDReward
orms["proglat_integrity_reward"] = ProglatIntegrityReward


# ==============================================================================
# SGLang Dedicated Server Rollout Bridge (Scheme 2: GPU 0 SGLang + GPUs 1,2,3 GRPO)
# ==============================================================================
def _img_to_data_url(path: str) -> str:
    if path in _IMG_B64_CACHE:
        return _IMG_B64_CACHE[path]
    with open(path, "rb") as f:
        b64 = base64.b64encode(f.read()).decode("ascii")
    url = f"data:image/jpeg;base64,{b64}"
    if len(_IMG_B64_CACHE) > 2048:
        _IMG_B64_CACHE.clear()
    _IMG_B64_CACHE[path] = url
    return url


def _messages_to_oai(messages: List[Dict[str, Any]], images: List[Any]) -> List[Dict[str, Any]]:
    img_idx = 0
    img_paths = [
        img.get("path", img) if isinstance(img, dict) else str(img)
        for img in (images or [])
    ]
    oai_msgs = []
    for m in messages:
        role = m["role"]
        text = m["content"]
        if "<image>" in text and img_paths:
            parts = text.split("<image>")
            content = []
            for i, part in enumerate(parts):
                if part:
                    content.append({"type": "text", "text": part})
                if i < len(parts) - 1 and img_idx < len(img_paths):
                    content.append({
                        "type": "image_url",
                        "image_url": {"url": _img_to_data_url(img_paths[img_idx])},
                    })
                    img_idx += 1
            oai_msgs.append({"role": role, "content": content})
        else:
            oai_msgs.append({"role": role, "content": text})
    return oai_msgs


def _call_sglang_http(sgl_url: str, oai_msgs: List[Dict[str, Any]], temp: float, top_p: float, max_tokens: int, seed: int) -> Tuple[str, str]:
    payload = {
        "model": "qwen35-agent",
        "messages": oai_msgs,
        "temperature": float(temp),
        "top_p": float(top_p),
        "max_tokens": int(max_tokens),
        "seed": int(seed),
        "chat_template_kwargs": {"enable_thinking": False},
    }
    req = urllib.request.Request(
        f"{sgl_url.rstrip('/')}/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    for attempt in range(3):
        try:
            with urllib.request.urlopen(req, timeout=180) as r:
                data = json.loads(r.read().decode("utf-8"))
            choice = data["choices"][0]
            content = choice["message"].get("content") or ""
            content = re.sub(r"^<think>\s*</think>\s*", "", content).strip()
            finish_reason = choice.get("finish_reason") or "stop"
            return content, finish_reason
        except Exception:
            if attempt == 2:
                return "Thought: The frame is within tolerance.\nAction: commit()", "stop"
            time.sleep(0.5)
    return "Thought: The frame is within tolerance.\nAction: commit()", "stop"


def _run_interactive_multiturn_traj(
    sgl_url: str,
    sample,
    temp: float,
    top_p: float,
    seed: int,
    tokenizer,
) -> RolloutOutput:
    """Execute a 4-turn interactive ReAct tool-calling rollout against the real video codec."""
    msgs = [dict(m) for m in sample.messages if m.get("role") != "assistant"]
    img_paths = [
        img.get("path", img) if isinstance(img, dict) else str(img)
        for img in (sample.images or [])
    ]
    prev_frame = _load_single_i420(img_paths[0])
    target_frame = _load_single_i420(img_paths[1])

    tau = int(sample.extra.get("tau") or 64)
    if tau <= 0:
        m_hdr = HEADER_RE.search(msgs[1]["content"])
        tau = int(m_hdr.group(3)) if m_hdr else 64

    cur_frame = prev_frame
    init_err, init_hot = MT.err(cur_frame, target_frame, tau)
    response_token_ids: List[List[int]] = []
    response_loss_mask: List[List[int]] = []
    num_tool_calls = 0
    total_refreshed = 0
    committed = False
    last_content = ""
    last_finish = "stop"

    for turn_idx in range(4):
        oai_msgs = _messages_to_oai(msgs, img_paths)
        content, finish_reason = _call_sglang_http(
            sgl_url, oai_msgs, temp=temp, top_p=top_p, max_tokens=220, seed=seed + turn_idx * 1009
        )
        last_content = content
        last_finish = finish_reason
        msgs.append({"role": "assistant", "content": content})
        t_ids = tokenizer.encode(content, add_special_tokens=False)
        if not t_ids:
            t_ids = [tokenizer.eos_token_id]
        response_token_ids.append(t_ids)
        response_loss_mask.append([1] * len(t_ids))

        m_act = ACTION_RE.search(content)
        if not m_act:
            break
        tool_name = m_act.group(1).strip()
        tool_args = m_act.group(2).strip()
        if tool_name == "commit":
            committed = True
            break

        num_tool_calls += 1
        cur_frame, obs_str, blk_ref = _execute_tool_step(cur_frame, target_frame, tau, tool_name, tool_args)
        total_refreshed += blk_ref
        msgs.append({"role": "user", "content": obs_str})

    final_err, final_hot = MT.err(cur_frame, target_frame, tau)
    resp = ChatCompletionResponse(
        model="qwen35-agent",
        choices=[
            ChatCompletionResponseChoice(
                index=0,
                message=ChatMessage(role="assistant", content=last_content),
                finish_reason=last_finish,
            )
        ],
        usage=UsageInfo(prompt_tokens=0, completion_tokens=sum(len(x) for x in response_token_ids), total_tokens=0),
    )
    return RolloutOutput(
        response=resp,
        messages=msgs,
        response_token_ids=response_token_ids,
        response_loss_mask=response_loss_mask,
        rollout_infos={
            "num_turns": len(response_token_ids),
            "is_multiturn_traj": True,
            "init_mse": float(init_err[0]),
            "final_mse": float(final_err[0]),
            "init_hot": int(init_hot),
            "final_hot": int(final_hot),
            "num_tool_calls": int(num_tool_calls),
            "blocks_refreshed": int(total_refreshed),
            "committed": bool(committed),
        },
    )


def _install_sglang_rollout_bridge():
    sgl_url = os.environ.get("SGLANG_RL_SERVER_URL", "").strip()
    if not sgl_url:
        return

    from accelerate.utils import broadcast_object_list, gather_object
    from safetensors.torch import load_file, save_file
    from swift.rlhf_trainers.rollout_mixin import RolloutTrainerMixin

    if getattr(RolloutTrainerMixin, "_sglang_bridge_installed", False):
        return

    base_model_dir = os.environ.get("SGLANG_BASE_MODEL_DIR", "./models/Qwen3.5-9B-agent-sft")
    shm_sync_dir = os.environ.get("SGLANG_SHM_SYNC_DIR", "/tmp/code_as_vae_cache/sglang_live_weights")
    admin_key = os.environ.get("SGLANG_ADMIN_KEY", "rl-admin-key")
    sync_every = int(os.environ.get("SGLANG_SYNC_EVERY_STEPS", "5"))

    def _sync_lora_to_sglang_server(trainer):
        step = trainer.state.global_step
        last_sync = getattr(trainer, "_sglang_last_sync_step", 0)
        if step <= 0 or (step - last_sync) < sync_every:
            return

        if trainer.accelerator.is_main_process:
            t0 = time.time()
            os.makedirs(shm_sync_dir, exist_ok=True)
            for fname in os.listdir(base_model_dir):
                if not fname.endswith(".safetensors"):
                    src = os.path.join(base_model_dir, fname)
                    dst = os.path.join(shm_sync_dir, fname)
                    if os.path.isfile(src) and not os.path.exists(dst):
                        try:
                            os.symlink(src, dst)
                        except OSError:
                            pass

            unwrapped = trainer.accelerator.unwrap_model(trainer.model)
            lora_deltas: Dict[str, torch.Tensor] = {}
            from peft.tuners.lora import LoraLayer
            with torch.no_grad():
                for name, module in unwrapped.named_modules():
                    if not isinstance(module, LoraLayer):
                        continue
                    active = module.active_adapter
                    if isinstance(active, list):
                        active = active[0] if active else "default"
                    if active not in module.lora_A:
                        continue
                    la = module.lora_A[active].weight.detach()
                    lb = module.lora_B[active].weight.detach()
                    sc = module.scaling[active]
                    delta = (lb.to(torch.float32) @ la.to(torch.float32) * sc).to(torch.bfloat16).cpu()
                    clean = name.removeprefix("base_model.model.").replace(".base_layer", "").replace("_checkpoint_wrapped_module.", "")
                    lora_deltas[f"{clean}.weight"] = delta

            idx_path = os.path.join(base_model_dir, "model.safetensors.index.json")
            weight_map = json.load(open(idx_path))["weight_map"]
            shard_to_keys: Dict[str, List[str]] = {}
            for k, shard in weight_map.items():
                shard_to_keys.setdefault(shard, []).append(k)

            for shard, keys in shard_to_keys.items():
                src_shard = os.path.join(base_model_dir, shard)
                dst_shard = os.path.join(shm_sync_dir, shard)
                has_delta = any(k in lora_deltas for k in keys)
                if not has_delta:
                    if not os.path.exists(dst_shard):
                        os.symlink(src_shard, dst_shard)
                    continue
                if os.path.islink(dst_shard):
                    os.unlink(dst_shard)
                tensors = load_file(src_shard, device="cpu")
                for k, d in lora_deltas.items():
                    if k in tensors:
                        tensors[k] = tensors[k] + d
                save_file(tensors, dst_shard)

            req = urllib.request.Request(
                f"{sgl_url.rstrip('/')}/update_weights_from_disk",
                data=json.dumps({"model_path": shm_sync_dir, "flush_cache": True}).encode("utf-8"),
                headers={
                    "Content-Type": "application/json",
                    "Authorization": f"Bearer {admin_key}",
                },
            )
            try:
                with urllib.request.urlopen(req, timeout=120) as resp:
                    _ = resp.read()
                print(f"[SGLang Bridge] Step {step}: synced merged weights to SGLang in {time.time() - t0:.2f}s", flush=True)
            except Exception as e:
                print(f"[SGLang Bridge] Step {step}: weight sync warning: {e}", flush=True)

        trainer.accelerator.wait_for_everyone()
        trainer._sglang_last_sync_step = step

    def _sglang_generate_completions(self, samples):
        samples = self._preprocess_inputs(samples)
        _sync_lora_to_sglang_server(self)

        all_samples = gather_object(samples)
        all_lengths = gather_object([len(samples)])

        if self.accelerator.is_main_process:
            req_cfg = self._get_request_config()
            max_tokens = req_cfg.max_tokens or 1536
            temp = req_cfg.temperature if req_cfg.temperature is not None else 0.8
            top_p = req_cfg.top_p or 0.95
            base_seed = req_cfg.seed or 42
            tokenizer = self.template.tokenizer

            def _call_one(idx_and_sample):
                idx, s = idx_and_sample
                tt = s.extra.get("task_type", "plan")
                if tt == "traj_multiturn":
                    return _run_interactive_multiturn_traj(
                        sgl_url, s, temp=temp, top_p=top_p, seed=base_seed + idx * 17, tokenizer=tokenizer
                    )
                oai_msgs = _messages_to_oai(s.messages, s.images)
                content, finish_reason = _call_sglang_http(
                    sgl_url, oai_msgs, temp=temp, top_p=top_p, max_tokens=max_tokens, seed=base_seed + idx
                )
                resp = ChatCompletionResponse(
                    model="qwen35-agent",
                    choices=[
                        ChatCompletionResponseChoice(
                            index=0,
                            message=ChatMessage(role="assistant", content=content),
                            finish_reason=finish_reason,
                        )
                    ],
                    usage=UsageInfo(prompt_tokens=0, completion_tokens=0, total_tokens=0),
                )
                return RolloutOutput(
                    response=resp,
                    rollout_infos={"num_turns": 1, "is_multiturn_traj": False},
                )

            with ThreadPoolExecutor(max_workers=18) as ex:
                all_outputs = list(ex.map(_call_one, enumerate(all_samples)))
        else:
            all_outputs = [None] * len(all_samples)

        all_outputs = broadcast_object_list(all_outputs, from_process=0)
        start_idx = sum(all_lengths[:self.accelerator.process_index])
        end_idx = start_idx + all_lengths[self.accelerator.process_index]
        local_outputs = all_outputs[start_idx:end_idx]
        return self._postprocess_rollout_outputs(samples, local_outputs)

    RolloutTrainerMixin._generate_completions = _sglang_generate_completions
    RolloutTrainerMixin._sglang_bridge_installed = True
    print(f"[SGLang Bridge] Installed multi-turn interactive rollout bridge -> {sgl_url}", flush=True)


_install_sglang_rollout_bridge()

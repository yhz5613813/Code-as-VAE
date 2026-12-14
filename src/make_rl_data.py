"""Build the GRPO RL dataset (train & val) with precomputed Teacher reference metrics
and full multi-turn interactive ReAct tool-call environment specs.

Mixes:
  1. Stage 3 Real Video-to-Plan prompts (diverse real clips across budgets)
  2. Stage 2 Rendered Video-to-Plan prompts (UI, charts, sprites)
  3. Full Multi-Turn Interactive ReAct Tool-Call Trajectory frames (t > 0 frames
     where the model must iteratively call motion/offsets/refresh/commit across
     4 assistant turns with real codec environment observations after each tool call).
"""
import glob
import json
import os
import random
import re
from multiprocessing import Pool

import cv2
import numpy as np
import reward as R

BUDGET_RE = re.compile(r"at most (\d+) bytes")
HEADER_RE = re.compile(r"Frame (\d+)(?: \(reference frame (\d+)\))?\..*?Threshold tau=(\d+) \((\d+) macroblocks\)\. Initial residual: MSE ([0-9.]+)")


def load_clip_frames(first_img_path):
    cv2.setNumThreads(1)
    clip_dir = os.path.dirname(first_img_path)
    jpgs = sorted(glob.glob(os.path.join(clip_dir, "*.jpg")))
    frames = []
    for p in jpgs:
        bgr = cv2.imread(p, cv2.IMREAD_COLOR)
        h, w = bgr.shape[:2]
        h = (h // 16) * 16
        w = (w // 16) * 16
        bgr = bgr[:h, :w]
        yuv = cv2.cvtColor(bgr, cv2.COLOR_BGR2YUV_I420)
        y = yuv[:h, :w].copy()
        u = yuv[h:h + h // 4, :w].reshape(h // 2, w // 2).copy()
        v = yuv[h + h // 4:, :w].reshape(h // 2, w // 2).copy()
        frames.append((y, u, v))
    return frames


def score_plan_row(row):
    user_text = row["messages"][1]["content"]
    m = BUDGET_RE.search(user_text)
    budget = int(m.group(1)) if m else None
    gt_plan = row["messages"][-1]["content"].strip()
    frames = load_clip_frames(row["images"][0])
    s = R.score(gt_plan, frames, budget=budget)
    if not s.get("valid"):
        return None
    return {
        "messages": row["messages"],
        "images": row["images"],
        "solution": gt_plan,
        "task_type": "plan",
        "budget_bytes": budget or 0,
        "ref_rd": float(s["reward_rd"]),
        "ref_constrained": float(s["reward_constrained"]) if s["reward_constrained"] is not None else float(s["reward_rd"]),
        "ref_psnr": float(s["psnr"]),
        "ref_bytes": int(s["bytes"]),
        "tau": 0,
        "frame_idx": 0,
        "ref_idx": 0,
        "init_mse": 0.0,
        "gt_final_mse": 0.0,
    }


def build_multiturn_traj_rows(rows, max_samples=600, seed=42):
    rng = random.Random(seed)
    candidates = []
    for r in rows:
        msgs = r["messages"]
        images = r["images"]
        # Prioritize multi-step t > 0 trajectories (4 assistant turns: motion -> offsets -> refresh -> commit)
        asst_msgs = [m["content"].strip() for m in msgs if m["role"] == "assistant"]
        if len(asst_msgs) < 3:
            continue
        user0 = msgs[1]["content"]
        m = HEADER_RE.search(user0)
        if not m:
            continue
        t_idx = int(m.group(1))
        ref_idx = int(m.group(2)) if m.group(2) is not None else max(0, t_idx - 1)
        tau = int(m.group(3))
        init_mse = float(m.group(5))
        # Parse final MSE from last observation
        user_obs = [msg["content"] for msg in msgs if msg["role"] == "user" and "Observation:" in msg["content"]]
        gt_final_mse = init_mse
        if user_obs:
            m_obs = re.search(r"MSE [0-9.]+ -> ([0-9.]+)", user_obs[-1])
            if m_obs:
                gt_final_mse = float(m_obs.group(1))
        candidates.append({
            # Keep system + initial user prompt + placeholder assistant for GRPO rollout
            "messages": [msgs[0], msgs[1], {"role": "assistant", "content": "\n".join(asst_msgs)}],
            "images": images,
            "solution": "\n".join(asst_msgs),
            "task_type": "traj_multiturn",
            "budget_bytes": 0,
            "ref_rd": 0.0,
            "ref_constrained": 0.0,
            "ref_psnr": 0.0,
            "ref_bytes": 0,
            "tau": tau,
            "frame_idx": t_idx,
            "ref_idx": ref_idx,
            "init_mse": init_mse,
            "gt_final_mse": gt_final_mse,
        })
    rng.shuffle(candidates)
    return candidates[:max_samples]


def main():
    rng = random.Random(42)
    out_dir = "./data/agent_data/rl"
    persist_dir = "./data/agent_data/rl"
    os.makedirs(out_dir, exist_ok=True)
    os.makedirs(persist_dir, exist_ok=True)

    with open("./data/agent_data/sft/stage3_real_plan_train.jsonl") as f:
        s3_train = [json.loads(l) for l in f]
    with open("./data/agent_data/sft/stage2_rendered_plan_train.jsonl") as f:
        s2_train = [json.loads(l) for l in f]
    with open("./data/agent_data/traj/traj_qwen4_train.jsonl") as f:
        tj_train = [json.loads(l) for l in f]

    with open("./data/agent_data/sft/stage3_real_plan_val.jsonl") as f:
        s3_val = [json.loads(l) for l in f]
    with open("./data/agent_data/sft/stage2_rendered_plan_val.jsonl") as f:
        s2_val = [json.loads(l) for l in f]
    with open("./data/agent_data/traj/traj_qwen4_val.jsonl") as f:
        tj_val = [json.loads(l) for l in f]

    rng.shuffle(s3_train)
    rng.shuffle(s2_train)
    rng.shuffle(s3_val)
    rng.shuffle(s2_val)

    plan_train_raw = s3_train[:600] + s2_train[:200]
    plan_val_raw = s3_val[:48] + s2_val[:16]

    print(f"Precomputing teacher reference metrics for {len(plan_train_raw)} train + {len(plan_val_raw)} val plan clips...")
    with Pool(32) as pool:
        plan_train = [r for r in pool.map(score_plan_row, plan_train_raw) if r is not None]
        plan_val = [r for r in pool.map(score_plan_row, plan_val_raw) if r is not None]

    traj_train = build_multiturn_traj_rows(tj_train, max_samples=600, seed=42)
    traj_val = build_multiturn_traj_rows(tj_val, max_samples=48, seed=43)

    all_train = plan_train + traj_train
    all_val = plan_val + traj_val
    rng.shuffle(all_train)
    rng.shuffle(all_val)

    for split_name, data in [("rl_multiturn_train.jsonl", all_train), ("rl_multiturn_val.jsonl", all_val)]:
        for d in (out_dir, persist_dir):
            p = os.path.join(d, split_name)
            with open(p, "w") as f:
                for row in data:
                    f.write(json.dumps(row) + "\n")
        print(f"Wrote {split_name}: {len(data)} rows "
              f"(plan={sum(1 for x in data if x['task_type']=='plan')}, "
              f"traj_multiturn={sum(1 for x in data if x['task_type']=='traj_multiturn')})")


if __name__ == "__main__":
    main()

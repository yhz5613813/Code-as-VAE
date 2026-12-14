#!/usr/bin/env bash
source ~/.bashrc 2>/dev/null || true
source ./.venv/bin/activate
set -euo pipefail

export MODEL_PATH="./models/Qwen3.5-9B-agent-sft"
export CODE_DIR="./src"
export PERSIST_DIR="./data/agent_data/checkpoints/qwen35_9b_grpo"

mkdir -p /tmp/code_as_vae_cache/{hf_cache,ms_cache,tmp,triton_cache,sglang_live_weights}
mkdir -p "${PERSIST_DIR}"

export HF_HOME="/tmp/code_as_vae_cache/hf_cache"
export MODELSCOPE_CACHE="/tmp/code_as_vae_cache/ms_cache"
export TMPDIR="/tmp/code_as_vae_cache/tmp"
export TRITON_CACHE_DIR="/tmp/code_as_vae_cache/triton_cache"
export FLA_CACHE_RESULTS=1
export OMP_NUM_THREADS=4
export PYTHONPATH="${CODE_DIR}:${PYTHONPATH:-}"
export HF_DEACTIVATE_ASYNC_LOAD=1
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"
export IMAGE_MAX_TOKEN_NUM=1024
export CELOSS_PARALLEL_SIZE=1024
export TORCH_NCCL_HEARTBEAT_TIMEOUT_SEC=1800

# Scheme 2: GPU 0 runs dedicated SGLang server (port 31090); GPUs 1,2,3 run GRPO Trainer
export SGLANG_RL_SERVER_URL="http://127.0.0.1:31090"
export SGLANG_BASE_MODEL_DIR="${MODEL_PATH}"
export SGLANG_SHM_SYNC_DIR="/tmp/code_as_vae_cache/sglang_live_weights"
export SGLANG_ADMIN_KEY="rl-admin-key"
export SGLANG_SYNC_EVERY_STEPS=5

export CUDA_VISIBLE_DEVICES="1,2,3"
export NPROC_PER_NODE=3
export MASTER_PORT=29610
export NCCL_P2P_DISABLE=0
export NCCL_IB_DISABLE=1

echo "============================================================"
echo "  ms-swift Qwen3.5-9B GRPO RL (Scheme 2: SGLang GPU 0 + GRPO GPUs 1,2,3)"
echo "  Model:   ${MODEL_PATH}"
echo "  SGLang:  ${SGLANG_RL_SERVER_URL}"
echo "  Output:  ${PERSIST_DIR}"
echo "============================================================"

exec swift rlhf \
    --rlhf_type grpo \
    --model "${MODEL_PATH}" \
    --model_type qwen3_5 \
    --template qwen3_5 \
    --agent_template qwen3_5 \
    --external_plugins "${CODE_DIR}/proglat_rl_plugin.py" \
    --reward_funcs proglat_rd_reward proglat_integrity_reward \
    --reward_weights 1.0 0.5 \
    --dataset ./data/agent_data/rl/rl_multiturn_train.jsonl \
    --val_dataset ./data/agent_data/rl/rl_multiturn_val.jsonl \
    --max_length 4096 \
    --max_completion_length 1536 \
    --truncation_strategy delete \
    --tuner_type lora \
    --lora_rank 64 \
    --lora_alpha 128 \
    --lora_dropout 0.05 \
    --target_modules all-linear \
    --freeze_vit true \
    --freeze_aligner true \
    --torch_dtype bfloat16 \
    --attn_impl sdpa \
    --num_train_epochs 1 \
    --num_generations 6 \
    --num_generations_eval 2 \
    --per_device_train_batch_size 6 \
    --per_device_eval_batch_size 6 \
    --gradient_accumulation_steps 1 \
    --temperature 0.8 \
    --top_p 0.95 \
    --beta 0.02 \
    --learning_rate 1e-5 \
    --warmup_ratio 0.05 \
    --lr_scheduler_type cosine \
    --gradient_checkpointing true \
    --vit_gradient_checkpointing false \
    --disable_ignore_empty_think true \
    --dataloader_num_workers 4 \
    --dataloader_pin_memory true \
    --logging_steps 1 \
    --eval_steps 50 \
    --save_steps 50 \
    --save_total_limit 3 \
    --deepspeed zero2 \
    --report_to tensorboard \
    --output_dir "${PERSIST_DIR}" \
    --add_version false

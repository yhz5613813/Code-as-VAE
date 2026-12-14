#!/usr/bin/env bash
source ~/.bashrc 2>/dev/null || true
source ./.venv/bin/activate
set -euo pipefail

export MODEL_PATH="./models/Qwen3.5-9B-agent-grpo"
export CODE_DIR="./src"
export PERSIST_DIR="./data/agent_data/checkpoints/qwen35_9b_stroke_kf2_qwen4_sft"

mkdir -p /tmp/code_as_vae_cache/{hf_cache,ms_cache,tmp,triton_cache}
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

export CUDA_VISIBLE_DEVICES="0,1,2,3"
export NPROC_PER_NODE=4
export MASTER_PORT=29622
export NCCL_P2P_DISABLE=0
export NCCL_IB_DISABLE=1

echo "============================================================"
echo "  ms-swift Qwen3.5-9B Stroke-KF2 SFT (Qwen4-35B-A3B Data)"
echo "  Model:   ${MODEL_PATH}"
echo "  GPUs:    ${NPROC_PER_NODE} (${CUDA_VISIBLE_DEVICES})"
echo "  Train:   ./data/agent_data/gen_sft/stroke_kf2_qwen4_train.jsonl"
echo "  Val:     ./data/agent_data/gen_sft/stroke_kf2_qwen4_val.jsonl"
echo "  Output:  ${PERSIST_DIR}"
echo "============================================================"

exec swift sft \
    --model "${MODEL_PATH}" \
    --model_type qwen3_5 \
    --template qwen3_5 \
    --agent_template qwen3_5 \
    --dataset ./data/agent_data/gen_sft/stroke_kf2_qwen4_train.jsonl \
    --val_dataset ./data/agent_data/gen_sft/stroke_kf2_qwen4_val.jsonl \
    --max_length 8192 \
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
    --num_train_epochs 2 \
    --per_device_train_batch_size 6 \
    --per_device_eval_batch_size 4 \
    --gradient_accumulation_steps 2 \
    --learning_rate 8e-5 \
    --warmup_ratio 0.05 \
    --lr_scheduler_type cosine \
    --gradient_checkpointing true \
    --vit_gradient_checkpointing false \
    --use_liger_kernel true \
    --disable_ignore_empty_think true \
    --lazy_tokenize true \
    --dataloader_num_workers 8 \
    --dataloader_pin_memory true \
    --logging_steps 5 \
    --eval_steps 50 \
    --save_steps 50 \
    --save_total_limit 3 \
    --deepspeed zero2 \
    --report_to tensorboard \
    --output_dir "${PERSIST_DIR}" \
    --add_version false

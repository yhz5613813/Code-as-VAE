#!/usr/bin/env bash
source ~/.bashrc 2>/dev/null || true
source ./.venv/bin/activate
set -euo pipefail

# Stage selector:
#   traj   -> multi-turn ReAct tool-call trajectories with Qwen4 CoT (30,528 train / 1,472 val, max_length=2048)
#   plan   -> stage2 rendered + stage3 real video-to-plan SFT (34,451 train / 1,927 val, max_length=4096)
#   joint  -> combined plan + tool-call trajectories (64,979 train / 3,399 val, max_length=4096)
#   stage1 -> stage1 synthetic inline semantics (8,000 rows, max_length=16384)
STAGE="${1:-joint}"

export MODEL_PATH="./models/Qwen3.5-9B"
export CODE_DIR="./src"
export PERSIST_DIR="./data/agent_data/checkpoints/qwen35_9b_${STAGE}"
export LOCAL_OUT_DIR="/usr/local/app/output/qwen35_9b_${STAGE}"

mkdir -p /tmp/code_as_vae_cache/{hf_cache,ms_cache,tmp,triton_cache}
mkdir -p "${PERSIST_DIR}" "${LOCAL_OUT_DIR}"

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

# Auto-detect number of visible GPUs
if [ -z "${CUDA_VISIBLE_DEVICES:-}" ]; then
    NGPU=$(nvidia-smi -L | wc -l)
    export CUDA_VISIBLE_DEVICES=$(seq -s, 0 $((NGPU - 1)))
else
    NGPU=$(echo "${CUDA_VISIBLE_DEVICES}" | tr ',' '\n' | wc -l)
fi
export NPROC_PER_NODE="${NGPU}"
export NCCL_P2P_DISABLE=0
export NCCL_IB_DISABLE=1

case "${STAGE}" in
  traj)
    TRAIN_DS="./data/agent_data/traj/traj_qwen4_train.jsonl"
    VAL_DS="./data/agent_data/traj/traj_qwen4_val.jsonl"
    MAX_LEN=2048
    BS=32
    GA=1
    ;;
  plan)
    TRAIN_DS="./data/agent_data/sft/stage2_rendered_plan_train.jsonl ./data/agent_data/sft/stage3_real_plan_train.jsonl"
    VAL_DS="./data/agent_data/sft/stage2_rendered_plan_val.jsonl ./data/agent_data/sft/stage3_real_plan_val.jsonl"
    MAX_LEN=4096
    BS=24
    GA=1
    ;;
  joint)
    TRAIN_DS="./data/agent_data/sft/stage2_rendered_plan_train.jsonl ./data/agent_data/sft/stage3_real_plan_train.jsonl ./data/agent_data/traj/traj_qwen4_train.jsonl"
    VAL_DS="./data/agent_data/sft/stage2_rendered_plan_val.jsonl ./data/agent_data/sft/stage3_real_plan_val.jsonl ./data/agent_data/traj/traj_qwen4_val.jsonl"
    MAX_LEN=4096
    BS=24
    GA=1
    ;;
  stage1)
    TRAIN_DS="./data/agent_data/sft/stage1_synth_inline.jsonl"
    VAL_DS="./data/agent_data/sft/stage2_rendered_plan_val.jsonl"
    MAX_LEN=16384
    BS=4
    GA=2
    ;;
  *)
    echo "Unknown stage: ${STAGE} (expected: traj | plan | joint | stage1)" >&2
    exit 1
    ;;
esac

echo "============================================================"
echo "  ms-swift Qwen3.5-9B SFT (${STAGE})"
echo "  Model:   ${MODEL_PATH}"
echo "  GPUs:    ${NGPU} (${CUDA_VISIBLE_DEVICES})"
echo "  Train:   ${TRAIN_DS}"
echo "  Val:     ${VAL_DS}"
echo "  MaxLen:  ${MAX_LEN}  PerDeviceBS: ${BS}  GradAccum: ${GA}"
echo "  Output:  ${PERSIST_DIR}"
echo "============================================================"

exec swift sft \
    --model "${MODEL_PATH}" \
    --model_type qwen3_5 \
    --template qwen3_5 \
    --agent_template qwen3_5 \
    --dataset ${TRAIN_DS} \
    --val_dataset ${VAL_DS} \
    --max_length "${MAX_LEN}" \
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
    --per_device_train_batch_size "${BS}" \
    --per_device_eval_batch_size 1 \
    --gradient_accumulation_steps "${GA}" \
    --learning_rate 1e-4 \
    --warmup_ratio 0.03 \
    --lr_scheduler_type cosine \
    --gradient_checkpointing true \
    --vit_gradient_checkpointing false \
    --use_liger_kernel true \
    --disable_ignore_empty_think true \
    --lazy_tokenize true \
    --dataloader_num_workers 8 \
    --dataloader_pin_memory true \
    --logging_steps 5 \
    --eval_steps 100 \
    --save_steps 100 \
    --save_total_limit 3 \
    --deepspeed zero2 \
    --report_to tensorboard \
    --output_dir "${PERSIST_DIR}" \
    --add_version false

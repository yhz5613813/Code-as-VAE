# Code-as-VAE: Executable Program-Latent Video Reconstruction & Brush-Stroke Generation

This repository contains the official implementation of **Code-as-VAE**, a two-stage executable program-latent video framework built on `Qwen3.5-9B`:

1. **Stage-1 Interactive & Plan-Based Video Reconstruction (`proglat 2` / `plan 2`)**:
   - Compresses and reconstructs video clips via deterministic visual primitives: keyframe references (`k`), frame DAG references (`r`), Euclidean/affine camera warps (`a`), $16\times 16$ macroblock optical flow fields (`m`), Gaussian blur (`s`), luma gain/bias (`g`), per-macroblock luma offsets (`d`), and conditional texture tile replenishment (`p`).
   - Supports both single-turn Rate-Distortion program synthesis (`plan 2`) and multi-turn interactive residual-guided tool calling (`motion`, `offsets`, `affine`, `blur`, `gain`, `refresh`, `commit`).
   - Trained with a 3-stage SFT curriculum followed by online multi-turn interactive GRPO reinforcement learning.

2. **Stage-A Generative Brush-Stroke Keyframe Synthesis (`stroke_kf 2`)**:
   - Synthesizes non-deducible anchor keyframes from **only `Frame 0` + a chronological text description** (distilled from `Qwen/Qwen4-35B-A3B`) using coarse optical-flow warps (`m=`), $16\times 16$ macroblock color-wash brush strokes (`w=`), and $8\times 8$ oriented-gradient / Frame-0 texture-clone micro-brush strokes (`b=`).
   - The synthesized keyframes are fed directly into the Stage-1 GRPO model to reconstruct the complete video sequence.

## Repository Structure

```text
src/
├── proglat.py               # Program-latent v2 bytecode container & deterministic YUV420 interpreter
├── proglat_text.py          # Lossless text serialization & parser for proglat programs
├── ladder.py                # L0-L4 & Patch search encoders (SAD motion search, ECC affine, DC offsets)
├── plan.py                  # Compact plan-view compiler, realizer, and rate-distortion scorer
├── stroke_kf.py             # Stage-A brush-stroke & Frame-0 texture-clone keyframe compiler/decoder (stroke_kf 2)
├── genplan.py               # Self-contained Frame-0 motion/luma box program compiler & decoder
├── reward.py                # Rate-distortion & trajectory step-efficiency reward functions
├── proglat_rl_plugin.py     # Multi-turn interactive GRPO rollout & reward plugin for ms-swift
├── make_synth_data.py       # Stage-1 synthetic interpreter-semantics data generator
├── prep_rendered.py         # Stage-2 procedural rendered clip generator
├── make_sft.py              # Rate-distortion teacher sweep encoder
├── make_trajectories.py     # Multi-turn tool-use trajectory replay generator
├── qwen4_cot.py             # Anti-hindsight, anti-leakage CoT back-derivation with Qwen4
├── make_rl_data.py          # Balanced RL dataset builder (plan + multi-turn trajectories)
├── make_qwen4_stroke_data.py# Qwen4-35B-A3B chronological captioning + stroke_kf 2 alignment pipeline
├── eval_grpo_vs_sft.py      # Head-to-head SFT vs GRPO evaluation & side-by-side MP4 renderer
├── eval_two_stage_qwen4.py  # End-to-end 2-stage blind video generation evaluator
├── run_sft_qwen35.sh        # Multi-GPU SFT training launcher
├── run_grpo_qwen35.sh       # Multi-GPU interactive GRPO RL launcher
└── run_gen_sft_qwen35.sh    # Multi-GPU Stage-A brush-stroke keyframe SFT launcher
```

## Quick Start

### 1. Environment Setup
```bash
pip install -r requirements.txt
```

### 2. Evaluate Stage-1 SFT vs. GRPO Video Reconstruction
```bash
python src/eval_grpo_vs_sft.py
```

### 3. Run End-to-End Two-Stage Blind Video Generation
```bash
python src/eval_two_stage_qwen4.py
```

## License
Apache-2.0

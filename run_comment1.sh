#!/usr/bin/env bash
set -euo pipefail

# Set these before running, or export them in your shell.
BASE="/home/hq1351@ad.wayne.edu/home/hal"
TRAIN_DIR="${TRAIN_DIR:-$BASE/spu}"
MODEL_PATH="${MODEL_PATH:?Set MODEL_PATH to your local LLaVA-1.6-7B directory}"
RLHFV_PARQUET="${RLHFV_PARQUET:?Set RLHFV_PARQUET to the downloaded RLHF-V parquet}"
FIXED_DATA="$BASE/datasets/RLHF-V/comment1_fixed_2k.parquet"
OUT="$BASE/checkpoints/comment1"

cd "$TRAIN_DIR"
python make_comment1_subset.py \
  --input "$RLHFV_PARQUET" \
  --output "$FIXED_DATA" \
  --n 2000 --seed 42

# Same effective batch: 2 GPUs x 2 examples/GPU x 4 accumulation = 16.
# Stage 1: paper objective L_VV + L_TT; base initialization; 5 epochs.
torchrun --standalone --nproc_per_node=2 train_comment1.py \
  --mode s1 \
  --model_path "$MODEL_PATH" \
  --data_path "$FIXED_DATA" \
  --output_dir "$OUT/s1" \
  --num_samples 2000 --epochs 5 \
  --batch_size 2 --grad_accum 4 --lr 2e-5 --tau 0.07 \
  --last_n_llm_layers 4 --lora_r 16 --lora_alpha 32 \
  --k_masks 100 --mask_ratio 0.97 --seed 42

# Preference-only control: DPO on the same chosen/rejected pairs, from the same base.
torchrun --standalone --nproc_per_node=2 train_comment1.py \
  --mode control \
  --model_path "$MODEL_PATH" \
  --data_path "$FIXED_DATA" \
  --output_dir "$OUT/dpo_control" \
  --num_samples 2000 --epochs 5 \
  --batch_size 2 --grad_accum 4 --lr 2e-5 --dpo_beta 0.1 \
  --last_n_llm_layers 4 --lora_r 16 --lora_alpha 32 --seed 42

echo "Finished. Checkpoints are under: $OUT/s1 and $OUT/dpo_control"




torchrun --standalone --nproc_per_node=2 train_infuse.py \
  --stage s2 \
  --family llava \
  --model_path "$MODEL_PATH" \
  --data_path "$FIXED_DATA" \
  --output_dir "$OUT/s2" \
  --s1_checkpoint "$OUT/s1/epoch-5" \
  --num_samples 2000 \
  --epochs 5 \
  --batch_size 2 \
  --grad_accum 4 \
  --lr 2e-5 \
  --tau 0.07 \
  --text_max_length 256 \
  --generation_max_new_tokens 128 \
  --last_n_llm_layers 4 \
  --lora_r 16 \
  --lora_alpha 32 \
  --seed 42

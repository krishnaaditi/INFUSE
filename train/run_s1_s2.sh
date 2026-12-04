#!/usr/bin/env bash
set -euo pipefail

# Set these before running:
#   MODEL_PATH=/path/to/llava-v1.6-vicuna-7b-hf
#   DATA_PATH=/path/to/rlhf_v_2k.parquet
MODEL_PATH="${MODEL_PATH:?Set MODEL_PATH to the LLaVA-1.6 model directory}"
DATA_PATH="${DATA_PATH:?Set DATA_PATH to the prepared RLHF-V parquet}"
OUT_DIR="${OUT_DIR:-outputs/llava16_infuse}"
NPROC="${NPROC:-2}"

# This implementation uses a physical global minibatch of 16 for contrastive
# losses. With two GPUs, that is 8 examples per GPU and no gradient accumulation.
if [[ "$NPROC" != "2" ]]; then
  echo "This launcher is configured for 2 GPUs (8 examples/GPU = global batch 16)." >&2
  exit 2
fi

mkdir -p "$OUT_DIR"

torchrun --standalone --nproc_per_node=2 train_infuse.py \
  --stage s1 \
  --family llava \
  --model_path "$MODEL_PATH" \
  --data_path "$DATA_PATH" \
  --output_dir "$OUT_DIR/s1" \
  --num_samples 2000 \
  --epochs 5 \
  --batch_size 8 \
  --grad_accum 1 \
  --lr 2e-5 \
  --tau 0.07 \
  --last_n_llm_layers 4 \
  --lora_r 16 \
  --lora_alpha 32 \
  --lora_dropout 0.05 \
  --k_masks 100 \
  --mask_ratio 0.97 \
  --seed 42

torchrun --standalone --nproc_per_node=2 train_infuse.py \
  --stage s2 \
  --family llava \
  --model_path "$MODEL_PATH" \
  --data_path "$DATA_PATH" \
  --output_dir "$OUT_DIR/s2" \
  --s1_checkpoint "$OUT_DIR/s1/epoch-5" \
  --num_samples 2000 \
  --epochs 5 \
  --batch_size 8 \
  --grad_accum 1 \
  --lr 2e-5 \
  --tau 0.07 \
  --last_n_llm_layers 4 \
  --lora_r 16 \
  --lora_alpha 32 \
  --lora_dropout 0.05 \
  --seed 42

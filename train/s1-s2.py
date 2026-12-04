#!/usr/bin/env python3
import os
import sys

base = "/home/hq1351@ad.wayne.edu/home/hal"
trainer = os.path.join(base, "train_infuse.py")

args = [
    sys.executable, trainer,
    "--stage", "s2",
    "--family", "llava",
    "--model_path", f"{base}/models/llava-v1.6-vicuna-7b-hf",
    "--data_path", f"{base}/datasets/RLHF-V/comment1_fixed_2k.parquet",
    "--output_dir", f"{base}/checkpoints/comment1/s1_then_s2_progress",
    "--s1_checkpoint", f"{base}/checkpoints/comment1/s1/epoch-5",
    "--num_samples", "2000",
    "--epochs", "5",
    "--batch_size", "2",
    "--grad_accum", "4",
    "--lr", "2e-5",
    "--tau", "0.07",
    "--text_max_length", "256",
    "--generation_max_new_tokens", "128",
    "--last_n_llm_layers", "4",
    "--lora_r", "16",
    "--lora_alpha", "32",
    "--save_every", "100",
    "--seed", "42",
]
os.execv(sys.executable, args)

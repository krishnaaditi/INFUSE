#!/usr/bin/env python3
"""Qwen3-VL starter for an INFUSE-style two-stage run.

This is a model-specific starter, not a verified reproduction of the paper's
Qwen3-VL experiment. It uses a pooled multimodal query representation as a
proxy for visual stability/alignment. Validate the installed Transformers,
PEFT, processor, and dataset versions before reporting results.

Expected Parquet columns:
  image: decoded image, {"bytes": ..., "path": ...}, or a path string
  text: JSON/dict with question, chosen, and rejected

Example:
  python qwen.py --model Qwen/Qwen3-VL-8B-Instruct --data train.parquet \
      --stage s1 --output_dir outputs/qwen_s1
  python qwen.py --model Qwen/Qwen3-VL-8B-Instruct --data train.parquet \
      --stage s2 --stage1_checkpoint outputs/qwen_s1 \
      --output_dir outputs/qwen_s2
"""

import argparse
import io
import json
import os
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from datasets import load_dataset
from PIL import Image
from transformers import AutoProcessor


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True, help="Qwen3-VL HF model ID or local path")
    p.add_argument("--data", required=True, help="RLHF-V-style Parquet file")
    p.add_argument("--stage", choices=["s1", "s2"], required=True)
    p.add_argument("--stage1_checkpoint", default=None,
                   help="Stage-1 adapter/checkpoint directory required for --stage s2")
    p.add_argument("--output_dir", required=True)
    p.add_argument("--epochs", type=int, default=1)
    p.add_argument("--max_train_samples", type=int, default=0,
                   help="0 means use all rows")
    p.add_argument("--learning_rate", type=float, default=1e-5)
    p.add_argument("--weight_decay", type=float, default=0.01)
    p.add_argument("--grad_accum", type=int, default=8)
    p.add_argument("--max_grad_norm", type=float, default=1.0)
    p.add_argument("--lora_rank", type=int, default=16)
    p.add_argument("--lora_alpha", type=int, default=32)
    p.add_argument("--lora_dropout", type=float, default=0.05)
    p.add_argument("--full_finetune", action="store_true",
                   help="Train the language model fully instead of using LoRA")
    p.add_argument("--mask_ratio", type=float, default=0.97)
    p.add_argument("--masked_views", type=int, default=1,
                   help="Masked views per example in S1; larger values cost more memory/time")
    p.add_argument("--stability_weight", type=float, default=1.0)
    p.add_argument("--preference_weight", type=float, default=0.1)
    p.add_argument("--sft_weight", type=float, default=1.0)
    p.add_argument("--alignment_weight", type=float, default=0.1)
    p.add_argument("--preference_margin", type=float, default=0.2)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--trust_remote_code", action="store_true")
    return p.parse_args()


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def unpack_text(value):
    if isinstance(value, str):
        value = json.loads(value)
    if not isinstance(value, dict):
        raise ValueError("The 'text' column must be a JSON string or dictionary.")
    return value


def load_pil_image(value):
    if isinstance(value, Image.Image):
        return value.convert("RGB")
    if isinstance(value, str):
        return Image.open(value).convert("RGB")
    if isinstance(value, dict):
        if value.get("bytes") is not None:
            return Image.open(io.BytesIO(value["bytes"])).convert("RGB")
        if value.get("path"):
            return Image.open(value["path"]).convert("RGB")
    raise ValueError("Unsupported image value; expected PIL image, path, or bytes/path dict.")


def random_mask_image(image, ratio, grid=14):
    """Replace a random fraction of a coarse patch grid with the image mean."""
    ratio = min(max(float(ratio), 0.0), 0.99)
    arr = np.asarray(image.convert("RGB")).copy()
    h, w = arr.shape[:2]
    mean = arr.reshape(-1, 3).mean(axis=0).astype(np.uint8)
    n = grid * grid
    n_mask = int(round(n * ratio))
    chosen = np.random.permutation(n)[:n_mask]
    for idx in chosen:
        r, c = divmod(int(idx), grid)
        y0, y1 = round(r * h / grid), round((r + 1) * h / grid)
        x0, x1 = round(c * w / grid), round((c + 1) * w / grid)
        arr[y0:y1, x0:x1] = mean
    return Image.fromarray(arr)


def content_user(question, image=None):
    parts = []
    if image is not None:
        parts.append({"type": "image", "image": image})
    parts.append({"type": "text", "text": str(question)})
    return [{"role": "user", "content": parts}]


def move_inputs(batch, device):
    return {k: (v.to(device) if torch.is_tensor(v) else v)
            for k, v in batch.items()}


def encode_messages(processor, messages, device, add_generation_prompt=False):
    batch = processor.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=add_generation_prompt,
        return_dict=True,
        return_tensors="pt",
    )
    return move_inputs(batch, device)


def pooled_last_token(model, inputs):
    out = model(**inputs, output_hidden_states=True, use_cache=False)
    hidden = out.hidden_states[-1]
    mask = inputs.get("attention_mask")
    if mask is None:
        return hidden[:, -1, :]
    last = mask.sum(dim=1).clamp(min=1) - 1
    return hidden[torch.arange(hidden.shape[0], device=hidden.device), last]


def encode_text_pair(processor, model, question, answer, device):
    messages = content_user(question)
    messages.append({"role": "assistant", "content": [{"type": "text", "text": str(answer)}]})
    inputs = encode_messages(processor, messages, device)
    return pooled_last_token(model, inputs)


def supervised_loss(processor, model, image, question, answer, device):
    prompt = encode_messages(
        processor, content_user(question, image), device, add_generation_prompt=True
    )
    full_messages = content_user(question, image)
    full_messages.append({"role": "assistant", "content": [{"type": "text", "text": str(answer)}]})
    full = encode_messages(processor, full_messages, device)
    labels = full["input_ids"].clone()
    prompt_len = min(prompt["input_ids"].shape[1], labels.shape[1])
    labels[:, :prompt_len] = -100
    out = model(**full, labels=labels, output_hidden_states=True, use_cache=False)
    return out.loss


def multimodal_query_embedding(processor, model, image, question, device):
    inputs = encode_messages(
        processor, content_user(question, image), device, add_generation_prompt=True
    )
    return pooled_last_token(model, inputs)


def find_language_lora_targets(model):
    suffixes = {"q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"}
    names = []
    for name, module in model.named_modules():
        if name and "language_model" in name and name.rsplit(".", 1)[-1] in suffixes:
            if isinstance(module, torch.nn.Linear):
                names.append(name)
    if not names:
        raise RuntimeError(
            "Could not find Qwen language-model projection layers for LoRA. "
            "Inspect this Transformers model's module names or use --full_finetune."
        )
    return names


def load_model(args, dtype):
    try:
        from transformers import Qwen3VLForConditionalGeneration
        model_cls = Qwen3VLForConditionalGeneration
    except ImportError:
        try:
            from transformers import AutoModelForImageTextToText
            model_cls = AutoModelForImageTextToText
        except ImportError as e:
            raise ImportError(
                "Install a Transformers release that supports Qwen3-VL."
            ) from e

    model = model_cls.from_pretrained(
        args.model,
        torch_dtype=dtype,
        trust_remote_code=args.trust_remote_code,
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)

    # Follow the paper's frozen-vision-tower setup. Keep the visual merger/projector trainable.
    for name, param in model.named_parameters():
        if "visual" in name and "merger" not in name:
            param.requires_grad = False

    if args.full_finetune:
        if args.stage == "s2" and args.stage1_checkpoint:
            model = model_cls.from_pretrained(
                args.stage1_checkpoint,
                torch_dtype=dtype,
                trust_remote_code=args.trust_remote_code,
            ).to(device)
            for name, param in model.named_parameters():
                if "visual" in name and "merger" not in name:
                    param.requires_grad = False
        return model, device

    from peft import LoraConfig, PeftModel, get_peft_model
    if args.stage == "s2":
        if not args.stage1_checkpoint:
            raise ValueError("Pass --stage1_checkpoint when --stage s2.")
        model = PeftModel.from_pretrained(
            model, args.stage1_checkpoint, is_trainable=True
        )
    else:
        targets = find_language_lora_targets(model)
        config = LoraConfig(
            r=args.lora_rank,
            lora_alpha=args.lora_alpha,
            lora_dropout=args.lora_dropout,
            target_modules=targets,
            modules_to_save=["merger"],
            bias="none",
        )
        model = get_peft_model(model, config)
    if hasattr(model, "enable_input_require_grads"):
        model.enable_input_require_grads()
    return model, device


def row_loss(args, row, processor, model, device):
    record = unpack_text(row["text"])
    question = record["question"]
    chosen = record["chosen"]
    rejected = record.get("rejected", "")
    image = load_pil_image(row["image"])

    if args.stage == "s1":
        q_original = multimodal_query_embedding(processor, model, image, question, device)
        stability = 0.0
        for _ in range(max(1, args.masked_views)):
            masked = random_mask_image(image, args.mask_ratio)
            q_masked = multimodal_query_embedding(processor, model, masked, question, device)
            stability = stability + (1.0 - F.cosine_similarity(q_original, q_masked).mean())
        stability = stability / max(1, args.masked_views)

        chosen_emb = encode_text_pair(processor, model, question, chosen, device)
        if rejected:
            rejected_emb = encode_text_pair(processor, model, question, rejected, device)
            score_gap = F.cosine_similarity(q_original, chosen_emb) - F.cosine_similarity(q_original, rejected_emb)
            preference = F.softplus(args.preference_margin - score_gap).mean()
        else:
            preference = torch.zeros((), device=device)

        sft = supervised_loss(processor, model, image, question, chosen, device)
        return (args.stability_weight * stability
                + args.preference_weight * preference
                + args.sft_weight * sft)

    q_image = multimodal_query_embedding(processor, model, image, question, device)
    chosen_emb = encode_text_pair(processor, model, question, chosen, device)
    alignment = 1.0 - F.cosine_similarity(q_image, chosen_emb).mean()
    sft = supervised_loss(processor, model, image, question, chosen, device)
    return args.alignment_weight * alignment + args.sft_weight * sft


def main():
    args = parse_args()
    seed_everything(args.seed)
    if args.stage == "s2" and not args.stage1_checkpoint:
        raise ValueError("--stage2 requires --stage1_checkpoint")

    dataset = load_dataset("parquet", data_files=args.data, split="train")
    if args.max_train_samples > 0:
        dataset = dataset.select(range(min(args.max_train_samples, len(dataset))))
    rows = list(dataset)
    if not rows:
        raise ValueError("Training dataset is empty.")

    use_cuda = torch.cuda.is_available()
    dtype = torch.bfloat16 if use_cuda and torch.cuda.is_bf16_supported() else (
        torch.float16 if use_cuda else torch.float32
    )
    processor = AutoProcessor.from_pretrained(
        args.model, trust_remote_code=args.trust_remote_code
    )
    model, device = load_model(args, dtype)
    if hasattr(model, "gradient_checkpointing_enable"):
        model.gradient_checkpointing_enable()
    model.train()

    trainable = [p for p in model.parameters() if p.requires_grad]
    if not trainable:
        raise RuntimeError("No trainable parameters found.")
    optimizer = torch.optim.AdamW(
        trainable, lr=args.learning_rate, weight_decay=args.weight_decay
    )
    os.makedirs(args.output_dir, exist_ok=True)
    optimizer.zero_grad(set_to_none=True)
    update_step = 0

    for epoch in range(args.epochs):
        random.shuffle(rows)
        accumulated = 0
        for idx, row in enumerate(rows):
            loss = row_loss(args, row, processor, model, device)
            (loss / args.grad_accum).backward()
            accumulated += 1
            if accumulated == args.grad_accum or idx == len(rows) - 1:
                torch.nn.utils.clip_grad_norm_(trainable, args.max_grad_norm)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                update_step += 1
                accumulated = 0
            if idx % 10 == 0:
                print(f"stage={args.stage} epoch={epoch+1}/{args.epochs} "
                      f"row={idx+1}/{len(rows)} loss={loss.detach().float().item():.4f}")

    model.save_pretrained(args.output_dir)
    processor.save_pretrained(args.output_dir)
    print(f"Saved {args.stage} checkpoint to {Path(args.output_dir).resolve()}")


if __name__ == "__main__":
    main()

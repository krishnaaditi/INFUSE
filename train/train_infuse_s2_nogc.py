#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
train_infuse.py

Stable 2-GPU INFUSE training for LLaVA-1.6 / LLaVA-NeXT.

IMPORTANT NUMERICAL FIX
-----------------------
The base LVLM is loaded in BF16, but ALL TRAINABLE PARAMETERS stay FP32:
  * multimodal projector -> FP32
  * LoRA A/B adapters   -> FP32
The frozen vision encoder and frozen base LLM remain BF16.

This avoids the non-finite gradients caused by directly training BF16
projector/adapter parameters.

S1:
  L = lambda_vv * L_VV + lambda_tt * L_TT + lambda_pres * L_base + lambda_g * L_G
  where L_VV keeps the original INFUSE contrastive idea:
    current visual = query, stable masked anchor = positive, previous-epoch visual = negative.
  L_base is only a drift guard to keep the pretrained visual-language interface usable.

If s1_anchors.pt is missing, S1 builds it automatically:
  * visual anchor = average of K independently ~97%-masked image vectors
  * truth anchor = frozen-base chosen-text representation
  * rejected anchor = frozen-base rejected-text representation

S2:
  load S1 projector + LoRA with architecture validation
  L = lambda_vt * L_VT + lambda_tv * L_TV + lambda_g2 * L_G

Uses real 2-GPU data parallelism via torchrun + DistributedSampler and
manual FP32 gradient averaging.

The finite anchor cache is reused when present, otherwise it is built automatically:
  /data/Aditi/INFUSE/checkpoints/llava16_infuse_s1/s1_anchors.pt
"""

import os
import io
import gc
import json
import math
import time
import random
import argparse
from datetime import timedelta
from copy import deepcopy

import pandas as pd
from PIL import Image, ImageDraw

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torch.utils.data.distributed import DistributedSampler

from transformers import (
    AutoProcessor,
    LlavaNextForConditionalGeneration,
    get_cosine_schedule_with_warmup,
)


# ============================================================
# Arguments
# ============================================================

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--stage", choices=["s1", "s2"], required=True)
    p.add_argument("--family", choices=["llava"], default="llava")
    p.add_argument("--model_path", required=True)
    p.add_argument("--data_path", required=True)
    p.add_argument("--output_dir", required=True)
    p.add_argument("--s1_checkpoint", default=None)

    p.add_argument("--num_samples", type=int, default=2500)
    p.add_argument("--epochs", type=int, default=1)

    # PER GPU
    p.add_argument("--batch_size", type=int, default=2)
    # 2 GPUs x 2 samples x 4 accum = effective batch 16
    p.add_argument("--grad_accum", type=int, default=4)

    p.add_argument("--lr", type=float, default=2e-6)
    p.add_argument("--tau", type=float, default=0.07)

    p.add_argument("--text_max_length", type=int, default=512)
    p.add_argument("--generation_max_new_tokens", type=int, default=48)
    p.add_argument("--vision_cache", default=None,
                   help="Optional path for cached frozen vision hidden states.")

    p.add_argument("--last_n_llm_layers", type=int, default=2)
    p.add_argument("--lora_r", type=int, default=16)
    p.add_argument("--lora_alpha", type=int, default=16)
    p.add_argument("--lora_dropout", type=float, default=0.05)

    # S1 anchor construction.
    p.add_argument("--k_masks", type=int, default=100)
    p.add_argument("--mask_ratio", type=float, default=0.97)
    p.add_argument("--mask_grid", type=int, default=16)
    p.add_argument("--mask_microbatch", type=int, default=4)

    # S1 objective weights.  Keep the INFUSE V->V contrastive idea, but
    # constrain projector drift so the frozen LLM can still interpret visual tokens.
    p.add_argument("--s1_vv_weight", type=float, default=0.05)
    p.add_argument("--s1_tt_weight", type=float, default=0.10)
    p.add_argument("--s1_base_preserve_weight", type=float, default=0.10)
    p.add_argument("--s1_generation_weight", type=float, default=1.0)

    # Conservative S2 weights. S2 still optimizes both inter-modal directions
    # plus teacher-forced generation preservation.
    p.add_argument("--s2_vt_weight", type=float, default=0.10)
    p.add_argument("--s2_tv_weight", type=float, default=0.10)
    p.add_argument("--s2_generation_weight", type=float, default=1.0)

    p.add_argument("--grad_clip", type=float, default=0.5)

    p.add_argument("--save_every", type=int, default=100)
    p.add_argument("--seed", type=int, default=42)

    # Distributed timeout. Anchor construction can legitimately take hours,
    # so the default PyTorch/NCCL timeout (~10 min on this system) is too short.
    p.add_argument("--dist_timeout_hours", type=float, default=12.0)
    return p.parse_args()


# ============================================================
# Distributed helpers
# ============================================================

def init_dist(timeout_hours=12.0):
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    rank = int(os.environ.get("RANK", "0"))
    world = int(os.environ.get("WORLD_SIZE", "1"))

    torch.cuda.set_device(local_rank)
    device = torch.device(f"cuda:{local_rank}")

    if world > 1:
        dist.init_process_group(
            backend="nccl",
            timeout=timedelta(hours=float(timeout_hours)),
        )

    print(
        f"[DIST] rank={rank} local_rank={local_rank} "
        f"device={device}",
        flush=True,
    )
    return rank, world, device


def is_main():
    return (not dist.is_initialized()) or dist.get_rank() == 0


def p0(*args, **kwargs):
    if is_main():
        print(*args, **kwargs)


def barrier():
    if dist.is_initialized():
        dist.barrier()


def sync_gradients_fp32(model):
    """
    Average trainable gradients across ranks.
    All trainable parameters in this script are FP32, therefore their
    accumulated gradients are FP32 too.
    """
    if not dist.is_initialized():
        return

    world = dist.get_world_size()

    for p in model.parameters():
        if not p.requires_grad:
            continue

        if p.grad is None:
            p.grad = torch.zeros_like(p, dtype=torch.float32)

        if p.grad.dtype != torch.float32:
            raise RuntimeError(
                f"Trainable gradient is {p.grad.dtype}, expected FP32."
            )

        dist.all_reduce(p.grad, op=dist.ReduceOp.SUM)
        p.grad.div_(world)


def mean_scalar(value, device):
    t = torch.tensor(float(value), device=device, dtype=torch.float32)

    if dist.is_initialized():
        dist.all_reduce(t, op=dist.ReduceOp.SUM)
        t /= dist.get_world_size()

    return t.item()


# ============================================================
# Dataset
# ============================================================

class RLHFVDataset(Dataset):
    def __init__(self, path, n, seed):
        df = pd.read_parquet(path)

        if n > len(df):
            raise ValueError(f"Requested {n}; dataset has {len(df)}")

        self.df = (
            df.sample(n=n, random_state=seed)
              .reset_index(drop=False)
              .rename(columns={"index": "original_index"})
        )

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        image_field = row["image"]

        if image_field.get("bytes") is not None:
            image = Image.open(
                io.BytesIO(image_field["bytes"])
            ).convert("RGB")
        else:
            image = Image.open(image_field["path"]).convert("RGB")

        text = row["text"]
        if isinstance(text, str):
            text = json.loads(text)

        return {
            "sample_id": idx,
            "original_index": int(row["original_index"]),
            "image": image,
            "question": str(text["question"]),
            "chosen": str(text["chosen"]),
            "rejected": str(text["rejected"]),
        }


def collate_keep_pil(batch):
    return batch


# ============================================================
# Robust model component discovery
# ============================================================

def _resolve(model, paths, what):
    for path in paths:
        obj = model
        good = True
        for part in path:
            if not hasattr(obj, part):
                good = False
                break
            obj = getattr(obj, part)
        if good:
            p0(f"Using {what}: {'.'.join(path)}")
            return obj, path
    raise RuntimeError(f"Could not locate {what}")


def get_vision_tower(model):
    return _resolve(
        model,
        [
            ("vision_tower",),
            ("model", "vision_tower"),
            ("vision_model",),
            ("model", "vision_model"),
        ],
        "vision module",
    )[0]


def get_projector_and_setter(model):
    obj, path = _resolve(
        model,
        [
            ("multi_modal_projector",),
            ("model", "multi_modal_projector"),
            ("mm_projector",),
            ("model", "mm_projector"),
        ],
        "projector module",
    )

    def setter(new_module):
        parent = model
        for part in path[:-1]:
            parent = getattr(parent, part)
        setattr(parent, path[-1], new_module)

    return obj, setter


def get_language_model(model):
    return _resolve(
        model,
        [
            ("language_model",),
            ("model", "language_model"),
        ],
        "language model",
    )[0]


def get_decoder_layers(language_model):
    for path in [("model", "layers"), ("layers",)]:
        obj = language_model
        ok = True
        for part in path:
            if not hasattr(obj, part):
                ok = False
                break
            obj = getattr(obj, part)
        if ok and isinstance(obj, nn.ModuleList):
            p0(f"Using decoder layers: {'.'.join(path)}")
            return obj

    found = []
    for name, module in language_model.named_modules():
        if isinstance(module, nn.ModuleList) and "layers" in name:
            found.append((len(module), name, module))

    if not found:
        raise RuntimeError("Could not locate decoder layers")

    found.sort(key=lambda x: x[0], reverse=True)
    p0(f"Using decoder layers: {found[0][1]}")
    return found[0][2]


# ============================================================
# FP32 trainable modules
# ============================================================

class FP32Projector(nn.Module):
    """
    Keep projector weights/gradients FP32 while the surrounding LVLM is BF16.
    Input is cast to FP32 for projector math, output is cast back to input dtype.
    """
    def __init__(self, projector):
        super().__init__()
        self.projector = projector.float()
        for p in self.projector.parameters():
            p.requires_grad = True

    def forward(self, x):
        input_dtype = x.dtype
        y = self.projector(x.float())
        return y.to(input_dtype)


class LoRALinearFP32(nn.Module):
    """
    Frozen BF16 base linear + trainable FP32 LoRA branch.
    """
    def __init__(self, base, r, alpha, dropout):
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad = False

        self.scaling = alpha / r
        self.dropout = nn.Dropout(dropout)

        # Trainable adapters stay FP32.
        self.lora_A = nn.Linear(base.in_features, r, bias=False, dtype=torch.float32)
        self.lora_B = nn.Linear(r, base.out_features, bias=False, dtype=torch.float32)

        nn.init.kaiming_uniform_(self.lora_A.weight, a=math.sqrt(5))
        nn.init.zeros_(self.lora_B.weight)

    def forward(self, x):
        base_out = self.base(x)

        # FP32 LoRA branch for stable gradients.
        lx = self.dropout(x.float())
        lora_out = self.lora_B(self.lora_A(lx)) * self.scaling

        return base_out + lora_out.to(base_out.dtype)


def configure_trainable(model, args):
    # Freeze absolutely everything first.
    for p in model.parameters():
        p.requires_grad = False

    vision = get_vision_tower(model)
    for p in vision.parameters():
        p.requires_grad = False

    # Replace original BF16 projector with an FP32 trainable wrapper.
    old_projector, set_projector = get_projector_and_setter(model)
    projector = FP32Projector(old_projector)
    set_projector(projector)

    language_model = get_language_model(model)
    layers = get_decoder_layers(language_model)

    first_layer = len(layers) - args.last_n_llm_layers
    targets = {
        "q_proj", "k_proj", "v_proj", "o_proj",
        "gate_proj", "up_proj", "down_proj",
    }

    count = 0

    for layer_idx in range(first_layer, len(layers)):
        layer = layers[layer_idx]

        for full_name, module in list(layer.named_modules()):
            leaf = full_name.split(".")[-1]

            if leaf not in targets or not isinstance(module, nn.Linear):
                continue

            parent = layer
            pieces = full_name.split(".")

            for piece in pieces[:-1]:
                parent = getattr(parent, piece)

            setattr(
                parent,
                pieces[-1],
                LoRALinearFP32(
                    module,
                    args.lora_r,
                    args.lora_alpha,
                    args.lora_dropout,
                ),
            )
            count += 1

    if count == 0:
        raise RuntimeError("Injected zero LoRA modules.")

    trainable = [(n, p) for n, p in model.named_parameters() if p.requires_grad]

    # Critical assertion: every trainable tensor must be FP32.
    bad = [(n, p.dtype) for n, p in trainable if p.dtype != torch.float32]

    if bad:
        raise RuntimeError(
            "Non-FP32 trainable parameters detected:\n" +
            "\n".join(f"{n}: {d}" for n, d in bad[:30])
        )

    projector_params = sum(
        p.numel() for n, p in trainable if "multi_modal_projector" in n
        or "projector.projector" in n
    )
    lora_params = sum(
        p.numel() for n, p in trainable
        if "lora_A" in n or "lora_B" in n
    )

    p0(f"LoRA modules injected: {count}")
    p0(f"LoRA trainable decoder layers: {first_layer}-{len(layers)-1}")
    p0(f"LoRA trainable params: {lora_params:,}")
    p0(f"Total trainable params: {sum(p.numel() for _, p in trainable):,}")
    p0("TRAINABLE DTYPES: FP32 ONLY")
    p0("Vision=FROZEN BF16 | Base LLM=FROZEN BF16 | Projector=TRAIN FP32 | LoRA=TRAIN FP32")

    return vision, projector, language_model


# ============================================================
# Input helpers
# ============================================================

def move_batch(batch, device):
    return {
        k: (v.to(device) if torch.is_tensor(v) else v)
        for k, v in batch.items()
    }


def build_mm_text(processor, image, question, answer=None):
    try:
        messages = [{
            "role": "user",
            "content": [
                {"type": "image", "image": image},
                {"type": "text", "text": question},
            ],
        }]

        if answer is not None:
            messages.append({
                "role": "assistant",
                "content": [{"type": "text", "text": answer}],
            })

        return processor.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=(answer is None),
        )
    except Exception:
        prompt = f"[INST] <image>\n{question} [/INST]"
        return prompt if answer is None else prompt + " " + answer


def multimodal_inputs(processor, images, questions, answers=None):
    texts = [
        build_mm_text(
            processor,
            images[i],
            questions[i],
            None if answers is None else answers[i],
        )
        for i in range(len(images))
    ]

    # Never truncate LLaVA-NeXT expanded image tokens.
    return processor(
        text=texts,
        images=images,
        return_tensors="pt",
        padding=True,
        truncation=False,
    )


def text_inputs(processor, texts, max_length):
    return processor.tokenizer(
        texts,
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=max_length,
    )


def last_valid_token(hidden, attention_mask):
    idx = attention_mask.long().sum(dim=1) - 1
    rows = torch.arange(hidden.shape[0], device=hidden.device)
    return hidden[rows, idx]


def text_rep(language_model, processor, texts, device, max_length):
    batch = move_batch(
        text_inputs(processor, texts, max_length),
        device,
    )

    out = language_model(
        input_ids=batch["input_ids"],
        attention_mask=batch["attention_mask"],
        output_hidden_states=True,
        return_dict=True,
        use_cache=False,
    )

    return last_valid_token(
        out.hidden_states[-1],
        batch["attention_mask"],
    )


# ============================================================
# Vision path
# ============================================================

def image_inputs(processor, images):
    return processor.image_processor(
        images=images,
        return_tensors="pt",
    )


def vision_hidden(vision, pixel_values, device):
    pv = pixel_values.to(device)

    if pv.dim() == 5:
        B, Ncrop, C, H, W = pv.shape
        flat = pv.reshape(B * Ncrop, C, H, W)
    elif pv.dim() == 4:
        B, C, H, W = pv.shape
        Ncrop = 1
        flat = pv
    else:
        raise RuntimeError(f"Unexpected pixel_values: {tuple(pv.shape)}")

    flat = flat.to(dtype=next(vision.parameters()).dtype)

    with torch.no_grad():
        out = vision(
            pixel_values=flat,
            output_hidden_states=True,
            return_dict=True,
        )
        h = out.hidden_states[-2][:, 1:, :]

    return h.reshape(B, Ncrop, h.shape[1], h.shape[2])


def projected_visual_vector(projector, hidden, crop_counts=None):
    B, Ncrop, Npatch, D = hidden.shape
    flat = hidden.reshape(B * Ncrop, Npatch, D)

    # wrapper returns BF16 for LVLM compatibility; loss converts to FP32
    z = projector(flat).mean(dim=1)
    z = z.reshape(B, Ncrop, z.shape[-1])

    if crop_counts is None:
        return z.mean(dim=1)

    crop_counts = crop_counts.to(z.device)
    mask = (
        torch.arange(Ncrop, device=z.device)[None, :]
        < crop_counts[:, None]
    ).to(z.dtype)

    return (z * mask.unsqueeze(-1)).sum(dim=1) / crop_counts.clamp_min(1).to(
        z.dtype
    ).unsqueeze(-1)


# ============================================================
# Generation
# ============================================================

@torch.no_grad()
def generate_current(model, processor, images, questions, device, max_new_tokens):
    was_training = model.training
    model.eval()

    batch = move_batch(
        multimodal_inputs(processor, images, questions),
        device,
    )

    generated = model.generate(
        **batch,
        max_new_tokens=max_new_tokens,
        do_sample=False,
        use_cache=True,
    )

    width = batch["input_ids"].shape[1]
    tokenizer = processor.tokenizer

    responses = [
        tokenizer.decode(
            generated[i, width:],
            skip_special_tokens=True,
        ).strip() or "."
        for i in range(generated.shape[0])
    ]

    if was_training:
        model.train()

    return responses


def multimodal_rep(model, processor, images, questions, device):
    batch = move_batch(
        multimodal_inputs(processor, images, questions),
        device,
    )

    out = model(
        **batch,
        output_hidden_states=True,
        return_dict=True,
        use_cache=False,
    )

    return last_valid_token(
        out.hidden_states[-1],
        batch["attention_mask"],
    )


# ============================================================
# Losses
# ============================================================

def unit(x):
    return F.normalize(x.float(), dim=-1, eps=1e-8)


def vv_loss(current, anchor, previous, tau):
    q = unit(current)
    pos = unit(anchor)
    neg = unit(previous)

    logits = torch.stack([
        (q * pos).sum(dim=-1) / tau,
        (q * neg).sum(dim=-1) / tau,
    ], dim=1)

    targets = torch.zeros(
        q.shape[0],
        dtype=torch.long,
        device=q.device,
    )

    return F.cross_entropy(logits.float(), targets)


def base_preserve_loss(current, base):
    """Cosine drift guard against the untouched pretrained projector."""
    q = unit(current)
    b = unit(base)
    return (1.0 - (q * b).sum(dim=-1)).mean()


def tt_loss(current, truth, rejected, tau):
    q = unit(current)
    truth = unit(truth)
    rejected = unit(rejected)

    logits = torch.cat([
        q @ truth.T / tau,
        q @ rejected.T / tau,
    ], dim=1)

    targets = torch.arange(q.shape[0], device=q.device)

    return F.cross_entropy(logits.float(), targets)


def bidirectional_infonce(visual, text, tau):
    """
    Global 2-GPU InfoNCE.

    This keeps S2 meaningful even with batch_size=1 per GPU.
    torch.distributed.nn.functional.all_gather is autograd-aware.
    """
    visual = unit(visual)
    text = unit(text)

    if dist.is_initialized() and dist.get_world_size() > 1:
        from torch.distributed.nn.functional import all_gather as dist_all_gather

        visual_parts = dist_all_gather(visual)
        text_parts = dist_all_gather(text)

        visual_global = torch.cat(list(visual_parts), dim=0)
        text_global = torch.cat(list(text_parts), dim=0)
    else:
        visual_global = visual
        text_global = text

    logits = visual_global @ text_global.T / tau
    targets = torch.arange(
        visual_global.shape[0],
        device=visual_global.device,
    )

    return (
        F.cross_entropy(logits.float(), targets),
        F.cross_entropy(logits.T.float(), targets),
    )


def require_finite(name, tensor):
    if not torch.isfinite(tensor).all():
        raise RuntimeError(f"NON-FINITE: {name}")


def check_grads(model):
    bad = []
    for name, p in model.named_parameters():
        if not p.requires_grad or p.grad is None:
            continue
        if not torch.isfinite(p.grad).all():
            bad.append(name)

    if bad:
        raise RuntimeError(
            "NON-FINITE gradients before optimizer step:\n" +
            "\n".join(bad[:30])
        )


# ============================================================
# S1 anchor construction
# ============================================================

def mask_image_patchwise(image, ratio=0.97, grid=16, rng=None):
    """
    Independently mask approximately ``ratio`` of the image area.

    The image is divided into ``grid x grid`` cells and approximately
    ``ratio * grid^2`` cells are blacked out.  ``rng`` can be a local
    ``random.Random`` instance so anchor construction is deterministic
    regardless of how samples are split across GPUs.
    """
    if not (0.0 <= ratio <= 1.0):
        raise ValueError(f"mask ratio must be in [0,1], got {ratio}")
    if grid <= 0:
        raise ValueError(f"mask grid must be positive, got {grid}")

    img = image.copy().convert("RGB")
    w, h = img.size

    cells = [
        (gy, gx)
        for gy in range(grid)
        for gx in range(grid)
    ]

    n_mask = int(round(ratio * len(cells)))
    n_mask = max(0, min(n_mask, len(cells)))

    chooser = rng if rng is not None else random
    chosen = chooser.sample(cells, n_mask)

    draw = ImageDraw.Draw(img)

    for gy, gx in chosen:
        x0 = int(round(gx * w / grid))
        x1 = int(round((gx + 1) * w / grid))
        y0 = int(round(gy * h / grid))
        y1 = int(round((gy + 1) * h / grid))

        draw.rectangle(
            [x0, y0, x1, y1],
            fill=(0, 0, 0),
        )

    return img


def s1_anchor_path(output_dir):
    return os.path.join(
        output_dir,
        "s1_anchors.pt",
    )


def _llava_visual_vectors_from_images(
    vision,
    projector,
    processor,
    images,
    device,
):
    """
    Compute one LLaVA visual vector per input image.

    Component discovery is intentionally done ONCE before the anchor loop,
    rather than once per mask microbatch.  This avoids thousands of repeated
    "Using vision/projector module" log messages.
    """
    proc = image_inputs(
        processor,
        images,
    )

    h = vision_hidden(
        vision,
        proc["pixel_values"],
        device,
    )

    return projected_visual_vector(
        projector,
        h,
        crop_counts=None,
    )


def _anchor_part_path(output_dir, rank):
    return os.path.join(
        output_dir,
        f"s1_anchors.rank{rank}.pt",
    )


def prepare_s1_anchors(
    args,
    model,
    processor,
    dataset,
    device,
):
    """
    Build S1 anchors from scratch, using ALL distributed ranks.

    For sample i:
      visual[i]   = mean of K independently masked visual vectors
      truth[i]    = initial chosen-text representation
      rejected[i] = initial rejected-text representation

    IMPORTANT:
      * Work is sharded across GPUs. Rank r processes indices
        r, r+world, r+2*world, ...
      * Each rank writes a temporary part file.
      * Rank 0 merges parts in original dataset order and atomically saves
        ``s1_anchors.pt``.
      * Therefore rank 1 does NOT sit idle for hours waiting for rank 0.
    """
    path = s1_anchor_path(
        args.output_dir
    )

    os.makedirs(
        args.output_dir,
        exist_ok=True,
    )

    rank = (
        dist.get_rank()
        if dist.is_initialized()
        else 0
    )

    world = (
        dist.get_world_size()
        if dist.is_initialized()
        else 1
    )

    # If a complete anchor file already exists, every rank can load it
    # independently. No barrier is required here.
    if os.path.exists(path):
        anchors = torch.load(
            path,
            map_location="cpu",
        )

        for key in [
            "visual",
            "truth",
            "rejected",
        ]:
            require_finite(
                key,
                anchors[key],
            )

        if is_main():
            p0(
                "Using existing finite S1 anchors:",
                path,
            )

        return anchors

    print(
        f"[rank{rank}] BUILDING LLAVA S1 ANCHOR SHARD "
        f"with world={world}",
        flush=True,
    )

    if is_main():
        p0("")
        p0("================================================")
        p0("BUILDING LLAVA S1 ANCHORS ON ALL GPUS")
        p0("================================================")
        p0(f"Samples: {len(dataset)}")
        p0(
            f"Visual anchor: {args.k_masks} masks/image, "
            f"mask ratio={args.mask_ratio}"
        )
        p0(
            f"Mask grid: {args.mask_grid}x{args.mask_grid}"
        )
        p0(
            f"Mask microbatch/GPU: {args.mask_microbatch}"
        )
        p0(f"Anchor workers/GPUs: {world}")
        p0("================================================")
        p0("")

    # The model has already been configured with the initial FP32 projector
    # wrapper + zero-output LoRA branches. That is the exact S1 architecture
    # at optimization step 0.
    model.to(device)
    model.eval()

    vision = get_vision_tower(
        model
    )
    projector, _ = get_projector_and_setter(
        model
    )
    language_model = get_language_model(
        model
    )

    vision.eval()
    projector.eval()
    language_model.eval()

    local_indices = list(
        range(
            rank,
            len(dataset),
            world,
        )
    )

    local_entries = []

    for local_pos, idx in enumerate(
        local_indices
    ):
        sample = dataset[idx]

        # A sample-specific RNG makes masks deterministic even when the
        # number of GPUs changes.
        rng = random.Random(
            int(args.seed)
            + 9173
            + int(idx) * 1000003
        )

        mask_vectors = []
        remaining = int(
            args.k_masks
        )

        while remaining > 0:
            now = min(
                int(args.mask_microbatch),
                remaining,
            )

            masked_images = [
                mask_image_patchwise(
                    sample["image"],
                    ratio=args.mask_ratio,
                    grid=args.mask_grid,
                    rng=rng,
                )
                for _ in range(now)
            ]

            with torch.no_grad():
                vectors = (
                    _llava_visual_vectors_from_images(
                        vision,
                        projector,
                        processor,
                        masked_images,
                        device,
                    )
                )

            mask_vectors.append(
                vectors.float().cpu()
            )

            remaining -= now

        visual_anchor = torch.cat(
            mask_vectors,
            dim=0,
        ).mean(
            dim=0
        )

        with torch.no_grad():
            truth = text_rep(
                language_model,
                processor,
                [sample["chosen"]],
                device,
                args.text_max_length,
            )[0]

            rejected = text_rep(
                language_model,
                processor,
                [sample["rejected"]],
                device,
                args.text_max_length,
            )[0]

        entry = {
            "sample_id": int(idx),
            "original_index": int(
                sample["original_index"]
            ),
            "visual": visual_anchor,
            "truth": truth.float().cpu(),
            "rejected": rejected.float().cpu(),
        }

        for key in [
            "visual",
            "truth",
            "rejected",
        ]:
            require_finite(
                f"anchor/{key}/sample{idx}",
                entry[key],
            )

        local_entries.append(
            entry
        )

        done = local_pos + 1
        if (
            done == 1
            or done % 10 == 0
            or done == len(local_indices)
        ):
            print(
                f"[rank{rank} anchors] "
                f"{done}/{len(local_indices)} "
                f"(global sample {idx})",
                flush=True,
            )

    part_path = _anchor_part_path(
        args.output_dir,
        rank,
    )

    tmp_part = (
        part_path
        + f".tmp.{os.getpid()}"
    )

    torch.save(
        {
            "rank": rank,
            "world": world,
            "entries": local_entries,
        },
        tmp_part,
    )

    os.replace(
        tmp_part,
        part_path,
    )

    print(
        f"[rank{rank}] Saved anchor shard: {part_path}",
        flush=True,
    )

    # Every rank has been doing comparable real work, so this synchronization
    # is safe. init_dist() also uses a long timeout for additional protection.
    barrier()

    if is_main():
        all_entries = []

        for r in range(world):
            rp = _anchor_part_path(
                args.output_dir,
                r,
            )

            if not os.path.exists(rp):
                raise FileNotFoundError(
                    f"Missing anchor shard from rank {r}: {rp}"
                )

            obj = torch.load(
                rp,
                map_location="cpu",
            )

            all_entries.extend(
                obj["entries"]
            )

        all_entries.sort(
            key=lambda x: x["sample_id"]
        )

        if len(all_entries) != len(dataset):
            raise RuntimeError(
                "Anchor merge count mismatch: "
                f"got {len(all_entries)}, "
                f"expected {len(dataset)}"
            )

        expected_ids = list(
            range(len(dataset))
        )

        actual_ids = [
            x["sample_id"]
            for x in all_entries
        ]

        if actual_ids != expected_ids:
            raise RuntimeError(
                "Merged anchors are not in exact dataset/sample_id order."
            )

        anchors = {
            "visual": torch.stack(
                [x["visual"] for x in all_entries]
            ),
            "truth": torch.stack(
                [x["truth"] for x in all_entries]
            ),
            "rejected": torch.stack(
                [x["rejected"] for x in all_entries]
            ),
            "original_indices": [
                x["original_index"]
                for x in all_entries
            ],
            "num_samples": len(dataset),
            "seed": args.seed,
            "k_masks": args.k_masks,
            "mask_ratio": args.mask_ratio,
            "mask_grid": args.mask_grid,
            "model_path": args.model_path,
            "world_used_to_build": world,
        }

        for key in [
            "visual",
            "truth",
            "rejected",
        ]:
            require_finite(
                key,
                anchors[key],
            )

        tmp_path = (
            path
            + f".tmp.{os.getpid()}"
        )

        torch.save(
            anchors,
            tmp_path,
        )

        os.replace(
            tmp_path,
            path,
        )

        p0(
            "Saved finite merged LLaVA S1 anchors:",
            path,
        )

        p0(
            "Anchor shapes:",
            {
                k: tuple(anchors[k].shape)
                for k in [
                    "visual",
                    "truth",
                    "rejected",
                ]
            },
        )

        # Shards are no longer needed after the atomic merged file exists.
        for r in range(world):
            rp = _anchor_part_path(
                args.output_dir,
                r,
            )
            try:
                os.remove(rp)
            except FileNotFoundError:
                pass

    barrier()

    anchors = torch.load(
        path,
        map_location="cpu",
    )

    for key in [
        "visual",
        "truth",
        "rejected",
    ]:
        require_finite(
            key,
            anchors[key],
        )

    return anchors


# ============================================================
# Existing anchors
# ============================================================

def load_existing_anchors(args):
    anchor_dir = args.output_dir if args.stage == "s1" else args.s1_checkpoint
    path = os.path.join(anchor_dir, "s1_anchors.pt")

    if not os.path.exists(path):
        raise FileNotFoundError(path)

    a = torch.load(path, map_location="cpu")

    for key in ["visual", "truth", "rejected"]:
        require_finite(key, a[key])

    p0("Using existing finite S1 anchors:", path)
    return a


# ============================================================
# Checkpoints
# ============================================================

def trainable_state(model):
    names = {n for n, p in model.named_parameters() if p.requires_grad}
    return {
        n: v.detach().cpu()
        for n, v in model.state_dict().items()
        if n in names
    }


def save_checkpoint(model, processor, optimizer, scheduler,
                    directory, stage, epoch, step, args):
    if not is_main():
        return

    os.makedirs(directory, exist_ok=True)

    state = trainable_state(model)

    for n, v in state.items():
        require_finite(n, v)

    torch.save(
        {
            "stage": stage,
            "epoch": epoch,
            "global_step": step,
            "trainable_state": state,
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "args": vars(args),
        },
        os.path.join(directory, "infuse_trainable.pt"),
    )

    processor.save_pretrained(directory)


def load_checkpoint(model, directory, current_args=None):
    path = os.path.join(directory, "infuse_trainable.pt")
    obj = torch.load(path, map_location="cpu", weights_only=False)

    if current_args is not None:
        saved = obj.get("args", {})
        for key in ["last_n_llm_layers", "lora_r", "lora_alpha", "lora_dropout"]:
            if key in saved:
                old_v = saved[key]
                new_v = getattr(current_args, key)
                if old_v != new_v:
                    raise RuntimeError(
                        f"S1/S2 architecture mismatch for {key}: "
                        f"S1 checkpoint={old_v}, current S2={new_v}. "
                        "Use exactly the same LoRA architecture for S1 and S2."
                    )

    result = model.load_state_dict(
        obj["trainable_state"],
        strict=False,
    )

    if result.unexpected_keys:
        raise RuntimeError(
            "Unexpected S1 checkpoint keys:\n" + "\n".join(result.unexpected_keys[:30])
        )

    # Missing keys are expected because only trainable tensors are saved.
    p0("Loaded S1:", path)
    return obj


# ============================================================
# S2 generation loss
# ============================================================

def generation_loss(model, processor, images, questions, chosen, device):
    full = move_batch(
        multimodal_inputs(processor, images, questions, chosen),
        device,
    )

    prompt = multimodal_inputs(
        processor,
        images,
        questions,
    )

    labels = full["input_ids"].clone()

    pad = processor.tokenizer.pad_token_id
    if pad is not None:
        labels[labels == pad] = -100

    prompt_lengths = prompt["attention_mask"].sum(dim=1).tolist()

    for i, n in enumerate(prompt_lengths):
        labels[i, :min(int(n), labels.shape[1])] = -100

    return model(
        **full,
        labels=labels,
        return_dict=True,
        use_cache=False,
    ).loss.float()


# ============================================================
# Optimizer
# ============================================================

def make_optimizer(model, loader, args):
    params = [p for p in model.parameters() if p.requires_grad]

    # Assertion: optimizer never sees BF16 trainable tensors.
    assert all(p.dtype == torch.float32 for p in params)

    optimizer = torch.optim.AdamW(
        params,
        lr=args.lr,
        eps=1e-8,
    )

    total_steps = (
        math.ceil(len(loader) / args.grad_accum)
        * args.epochs
    )

    scheduler = get_cosine_schedule_with_warmup(
        optimizer,
        num_warmup_steps=0,
        num_training_steps=total_steps,
    )

    return params, optimizer, scheduler, total_steps


# ============================================================
# S1
# ============================================================

def train_s1(args, model, processor, dataset, loader, sampler, device, world):
    # Build/load anchors from the untouched frozen base model FIRST.
    anchors = prepare_s1_anchors(args, model, processor, dataset, device)

    # Only after anchor construction do we inject trainable projector/LoRA wrappers.
    vision, projector, language_model = configure_trainable(model, args)

    model.to(device)
    model.config.use_cache = False

    if hasattr(model, "gradient_checkpointing_enable"):
        model.gradient_checkpointing_enable()
    if hasattr(model, "enable_input_require_grads"):
        model.enable_input_require_grads()

    # Confirm dtypes AFTER moving model to GPU.
    for name, p in model.named_parameters():
        if p.requires_grad and p.dtype != torch.float32:
            raise RuntimeError(
                f"After model.to(device), trainable tensor {name} "
                f"became {p.dtype}; expected FP32."
            )

    V = anchors["visual"]
    T = anchors["truth"]
    R = anchors["rejected"]

    # ------------------------------------------------------------
    # Frozen vision feature cache
    # ------------------------------------------------------------
    # Cache is built once by rank 0, then all ranks load it on CPU.
    # It stores the vision-tower hidden states BEFORE the trainable projector,
    # so projector gradients remain fully correct during every epoch.
    vision_cache = None

    cache_path = args.vision_cache
    if cache_path is None:
        cache_path = os.path.join(args.output_dir, "frozen_vision_cache.pt")

    if not os.path.exists(cache_path):
        if is_main():
            p0("Building frozen vision cache ONCE:", cache_path)
            os.makedirs(os.path.dirname(cache_path), exist_ok=True)

            cache_items = []
            vision.eval()

            with torch.no_grad():
                for ci in range(len(dataset)):
                    sample = dataset[ci]
                    proc = move_batch(
                        image_inputs(processor, [sample["image"]]),
                        device,
                    )
                    h_one = vision_hidden(
                        vision,
                        proc["pixel_values"],
                        device,
                    ).cpu()

                    # Store BF16 to keep the cache reasonably small.
                    cache_items.append(h_one.to(torch.bfloat16))

                    if (ci + 1) % 100 == 0 or ci + 1 == len(dataset):
                        p0(f"[vision-cache] {ci+1}/{len(dataset)}", flush=True)

            # LLaVA-NeXT AnyRes can produce different crop counts by image.
            # Pad crop dimension so the cache is indexable as one tensor.
            max_crops = max(x.shape[1] for x in cache_items)
            patches = cache_items[0].shape[2]
            dim = cache_items[0].shape[3]

            padded = torch.zeros(
                len(cache_items),
                max_crops,
                patches,
                dim,
                dtype=torch.bfloat16,
            )
            crop_counts = torch.zeros(len(cache_items), dtype=torch.long)

            for i, x in enumerate(cache_items):
                n = x.shape[1]
                padded[i, :n] = x[0]
                crop_counts[i] = n

            torch.save(
                {
                    "hidden": padded,
                    "crop_counts": crop_counts,
                },
                cache_path,
            )
            p0("Saved frozen vision cache:", cache_path)

        barrier()

    cached_obj = torch.load(cache_path, map_location="cpu")
    vision_cache = cached_obj["hidden"]
    vision_crop_counts = cached_obj["crop_counts"]

    p0(
        f"Loaded frozen vision cache: {tuple(vision_cache.shape)} "
        f"dtype={vision_cache.dtype}"
    )

    # Permanent untouched pretrained projector reference.
    # This is NOT the negative in L_VV; it is only a drift guard.
    base_projector = deepcopy(projector).to(device).eval()
    for param in base_projector.parameters():
        param.requires_grad = False

    # Previous-epoch projector remains the NEGATIVE in the original INFUSE L_VV.
    previous_projector = deepcopy(projector).to(device).eval()
    for param in previous_projector.parameters():
        param.requires_grad = False

    params, optimizer, scheduler, total_steps = make_optimizer(
        model, loader, args
    )

    optimizer.zero_grad(set_to_none=True)

    global_step = 0
    start_time = time.time()

    p0(
        f"Effective batch = {args.batch_size} x {world} x "
        f"{args.grad_accum} = "
        f"{args.batch_size * world * args.grad_accum}"
    )
    p0(f"Local mini-batches/epoch = {len(loader)}")
    p0(f"Total optimizer steps = {total_steps}")

    for epoch in range(args.epochs):
        sampler.set_epoch(epoch)

        # frozen previous-epoch projector
        previous_projector.load_state_dict(projector.state_dict())

        p0(f"\n========== S1 EPOCH {epoch+1}/{args.epochs} ==========")

        model.train()
        vision.eval()

        for batch_idx, batch in enumerate(loader):
            ids = torch.tensor(
                [x["sample_id"] for x in batch],
                dtype=torch.long,
            )

            images = [x["image"] for x in batch]
            questions = [x["question"] for x in batch]

            # ---------- V -> V ----------
            # FAST PATH: frozen vision encoder output is cached once and reused.
            # This is mathematically safe because the vision encoder is frozen.
            if vision_cache is not None:
                h = vision_cache[ids].to(
                    device=device,
                    dtype=next(vision.parameters()).dtype,
                    non_blocking=True,
                )
            else:
                proc = move_batch(
                    image_inputs(processor, images),
                    device,
                )
                h = vision_hidden(
                    vision,
                    proc["pixel_values"],
                    device,
                )

            batch_crop_counts = (
                vision_crop_counts[ids].to(device)
                if vision_cache is not None
                else None
            )

            current_v = projected_visual_vector(
                projector,
                h,
                batch_crop_counts,
            )

            with torch.no_grad():
                previous_v = projected_visual_vector(
                    previous_projector,
                    h,
                    batch_crop_counts,
                )

            with torch.no_grad():
                base_v = projected_visual_vector(
                    base_projector,
                    h,
                    batch_crop_counts,
                )

            stable_v = V[ids].to(device)

            # Core INFUSE idea is unchanged:
            #   query=current, positive=stable masked anchor, negative=previous epoch.
            loss_vv = vv_loss(
                current_v,
                stable_v,
                previous_v,
                args.tau,
            )

            # Drift guard only: prevents the projector from leaving the visual
            # manifold that the frozen pretrained LLM expects.
            loss_base = base_preserve_loss(
                current_v,
                base_v,
            )

            # ---------- T -> T (FAST) ----------
            # Avoid expensive autoregressive model.generate() inside every
            # training mini-batch. RLHF-V already provides chosen (truthful)
            # and rejected (hallucinated) responses.
            chosen_text = [x["chosen"] for x in batch]

            current_t = text_rep(
                language_model,
                processor,
                chosen_text,
                device,
                args.text_max_length,
            )

            truth_t = T[ids].to(device)
            rejected_t = R[ids].to(device)

            loss_tt = tt_loss(
                current_t,
                truth_t,
                rejected_t,
                args.tau,
            )

            # ---------- Generation preservation ----------
            # S1 previously optimized representation geometry only.  That can
            # preserve finite weights while destroying autoregressive behavior.
            # Teacher-forced CE on the chosen answer keeps normal generation intact.
            chosen = chosen_text

            representation_loss = (
                args.s1_vv_weight * loss_vv.float()
                + args.s1_tt_weight * loss_tt.float()
                + args.s1_base_preserve_weight * loss_base.float()
            )

            require_finite("Lvv", loss_vv)
            require_finite("Ltt", loss_tt)
            require_finite("Lbase", loss_base)
            require_finite("representation_loss", representation_loss)

            # Backprop representation graph first and free it before building the
            # larger multimodal generation graph.
            (representation_loss / args.grad_accum).backward()

            loss_g = generation_loss(
                model,
                processor,
                images,
                questions,
                chosen,
                device,
            )
            require_finite("Lg", loss_g)
            weighted_g = args.s1_generation_weight * loss_g.float()
            (weighted_g / args.grad_accum).backward()

            total_loss_value = (
                float(representation_loss.detach().item())
                + float(weighted_g.detach().item())
            )
            loss_g_value = float(loss_g.detach().item())

            should_step = (
                (batch_idx + 1) % args.grad_accum == 0
                or batch_idx + 1 == len(loader)
            )

            if should_step:
                # First check EACH GPU's local grads before communication.
                check_grads(model)

                # Then average only finite FP32 grads.
                sync_gradients_fp32(model)

                # Check again after NCCL reduction.
                check_grads(model)

                grad_norm = torch.nn.utils.clip_grad_norm_(
                    params,
                    max_norm=args.grad_clip,
                    error_if_nonfinite=True,
                )

                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)

                global_step += 1
                # STEP_PROGRESS_PRINT
                if int(os.environ.get("LOCAL_RANK", "0")) == 0:
                    steps_per_epoch = (len(loader) + args.grad_accum - 1) // args.grad_accum
                    total_steps = steps_per_epoch * args.epochs
                    print(
                        f"[{args.stage.upper()}] epoch={epoch + 1}/{args.epochs} "
                        f"step={global_step}/{total_steps}", flush=True
                    )

                avg_vv = mean_scalar(loss_vv.item(), device)
                avg_tt = mean_scalar(loss_tt.item(), device)
                avg_base = mean_scalar(loss_base.item(), device)
                avg_g = mean_scalar(loss_g_value, device)
                avg_total = mean_scalar(total_loss_value, device)

                elapsed = time.time() - start_time
                eta_hours = (
                    elapsed / global_step
                    * (total_steps - global_step)
                    / 3600
                )

                lr = optimizer.param_groups[0]["lr"]

                p0(
                    f"[S1] E{epoch+1} "
                    f"step={global_step}/{total_steps} "
                    f"batch={batch_idx+1}/{len(loader)} "
                    f"Lvv={avg_vv:.5f} "
                    f"Ltt={avg_tt:.5f} "
                    f"Lbase={avg_base:.5f} "
                    f"Lg={avg_g:.5f} "
                    f"L={avg_total:.5f} "
                    f"grad={float(grad_norm):.4f} "
                    f"lr={lr:.2e} "
                    f"ETA={eta_hours:.2f}h",
                    flush=True,
                )

                if (
                    args.save_every > 0
                    and global_step % args.save_every == 0
                ):
                    save_checkpoint(
                        model,
                        processor,
                        optimizer,
                        scheduler,
                        os.path.join(
                            args.output_dir,
                            f"step-{global_step}",
                        ),
                        "s1",
                        epoch + 1,
                        global_step,
                        args,
                    )
                    barrier()

        save_checkpoint(
            model,
            processor,
            optimizer,
            scheduler,
            os.path.join(
                args.output_dir,
                f"epoch-{epoch+1}",
            ),
            "s1",
            epoch + 1,
            global_step,
            args,
        )
        barrier()

        torch.cuda.empty_cache()
        gc.collect()

    save_checkpoint(
        model,
        processor,
        optimizer,
        scheduler,
        args.output_dir,
        "s1",
        args.epochs,
        global_step,
        args,
    )
    barrier()
    p0("S1 COMPLETE:", args.output_dir)


# ============================================================
# S2
# ============================================================

def train_s2(args, model, processor, dataset, loader, sampler, device, world):
    if not args.s1_checkpoint:
        raise ValueError("--s1_checkpoint required for S2")

    vision, projector, language_model = configure_trainable(model, args)

    # Same module structure exists before loading S1.
    load_checkpoint(model, args.s1_checkpoint, current_args=args)

    model.to(device)
    model.config.use_cache = False

    if hasattr(model, "gradient_checkpointing_disable"):
        model.gradient_checkpointing_disable()
    print("[S2] activation checkpointing disabled", flush=True)
    if hasattr(model, "enable_input_require_grads"):
        model.enable_input_require_grads()

    for name, p in model.named_parameters():
        if p.requires_grad and p.dtype != torch.float32:
            raise RuntimeError(
                f"Trainable tensor {name} is {p.dtype}, expected FP32."
            )

    params, optimizer, scheduler, total_steps = make_optimizer(
        model, loader, args
    )

    optimizer.zero_grad(set_to_none=True)

    global_step = 0
    start_time = time.time()

    p0(
        f"Effective batch = {args.batch_size} x {world} x "
        f"{args.grad_accum} = "
        f"{args.batch_size * world * args.grad_accum}"
    )

    for epoch in range(args.epochs):
        sampler.set_epoch(epoch)

        p0(f"\n========== S2 EPOCH {epoch+1}/{args.epochs} ==========")

        model.train()
        vision.eval()

        for batch_idx, batch in enumerate(loader):
            images = [x["image"] for x in batch]
            questions = [x["question"] for x in batch]
            chosen = [x["chosen"] for x in batch]

            # Memory-safe S2: backprop contrastive loss first and free
            # that graph before constructing the generation-loss graph.
            visual_rep = multimodal_rep(
                model,
                processor,
                images,
                questions,
                device,
            )

            chosen_rep = text_rep(
                language_model,
                processor,
                chosen,
                device,
                args.text_max_length,
            )

            loss_vt, loss_tv = bidirectional_infonce(
                visual_rep,
                chosen_rep,
                args.tau,
            )

            require_finite("Lvt", loss_vt)
            require_finite("Ltv", loss_tv)

            contrastive_loss = (
                args.s2_vt_weight * loss_vt.float()
                + args.s2_tv_weight * loss_tv.float()
            )
            (contrastive_loss / args.grad_accum).backward()

            loss_vt_value = float(loss_vt.detach().item())
            loss_tv_value = float(loss_tv.detach().item())

            del visual_rep, chosen_rep, loss_vt, loss_tv, contrastive_loss

            torch.cuda.empty_cache()

            loss_g = generation_loss(
                model,
                processor,
                images,
                questions,
                chosen,
                device,
            )

            require_finite("Lg", loss_g)
            weighted_g = args.s2_generation_weight * loss_g.float()
            (weighted_g / args.grad_accum).backward()

            loss_g_value = float(loss_g.detach().item())
            total_loss_value = (
                args.s2_vt_weight * loss_vt_value
                + args.s2_tv_weight * loss_tv_value
                + args.s2_generation_weight * loss_g_value
            )

            del loss_g

            should_step = (
                (batch_idx + 1) % args.grad_accum == 0
                or batch_idx + 1 == len(loader)
            )

            if should_step:
                check_grads(model)
                sync_gradients_fp32(model)
                check_grads(model)

                grad_norm = torch.nn.utils.clip_grad_norm_(
                    params,
                    max_norm=args.grad_clip,
                    error_if_nonfinite=True,
                )

                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)

                global_step += 1
                # STEP_PROGRESS_PRINT
                if int(os.environ.get("LOCAL_RANK", "0")) == 0:
                    steps_per_epoch = (len(loader) + args.grad_accum - 1) // args.grad_accum
                    total_steps = steps_per_epoch * args.epochs
                    print(
                        f"[{args.stage.upper()}] epoch={epoch + 1}/{args.epochs} "
                        f"step={global_step}/{total_steps}", flush=True
                    )

                avg_vt = mean_scalar(loss_vt_value, device)
                avg_tv = mean_scalar(loss_tv_value, device)
                avg_g = mean_scalar(loss_g_value, device)
                avg_total = mean_scalar(total_loss_value, device)

                elapsed = time.time() - start_time
                eta_hours = (
                    elapsed / global_step
                    * (total_steps - global_step)
                    / 3600
                )

                p0(
                    f"[S2] E{epoch+1} "
                    f"step={global_step}/{total_steps} "
                    f"batch={batch_idx+1}/{len(loader)} "
                    f"Lvt={avg_vt:.5f} "
                    f"Ltv={avg_tv:.5f} "
                    f"Lg={avg_g:.5f} "
                    f"L={avg_total:.5f} "
                    f"grad={float(grad_norm):.4f} "
                    f"ETA={eta_hours:.2f}h",
                    flush=True,
                )

                if (
                    args.save_every > 0
                    and global_step % args.save_every == 0
                ):
                    save_checkpoint(
                        model,
                        processor,
                        optimizer,
                        scheduler,
                        os.path.join(
                            args.output_dir,
                            f"step-{global_step}",
                        ),
                        "s2",
                        epoch + 1,
                        global_step,
                        args,
                    )
                    barrier()

        save_checkpoint(
            model,
            processor,
            optimizer,
            scheduler,
            os.path.join(
                args.output_dir,
                f"epoch-{epoch+1}",
            ),
            "s2",
            epoch + 1,
            global_step,
            args,
        )
        barrier()

    save_checkpoint(
        model,
        processor,
        optimizer,
        scheduler,
        args.output_dir,
        "s2",
        args.epochs,
        global_step,
        args,
    )
    barrier()
    p0("S2 COMPLETE:", args.output_dir)


# ============================================================
# Main
# ============================================================

def main():
    args = parse_args()

    if args.num_samples <= 0:
        raise ValueError("--num_samples must be positive")
    if args.k_masks <= 0:
        raise ValueError("--k_masks must be positive")
    if args.mask_microbatch <= 0:
        raise ValueError("--mask_microbatch must be positive")
    if not (0.0 <= args.mask_ratio <= 1.0):
        raise ValueError("--mask_ratio must be in [0, 1]")
    if args.last_n_llm_layers <= 0:
        raise ValueError("--last_n_llm_layers must be positive")
    for name in [
        "s1_vv_weight", "s1_tt_weight", "s1_base_preserve_weight",
        "s1_generation_weight", "s2_vt_weight", "s2_tv_weight",
        "s2_generation_weight", "grad_clip",
    ]:
        if getattr(args, name) < 0:
            raise ValueError(f"--{name} must be non-negative")

    rank, world, device = init_dist(args.dist_timeout_hours)

    random.seed(args.seed + rank)
    torch.manual_seed(args.seed + rank)
    torch.cuda.manual_seed_all(args.seed + rank)

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.set_float32_matmul_precision("high")

    # IMPORTANT NUMERICAL-SAFETY FIX:
    # The failing runs explicitly warned in cuDNN SDPA backward and then
    # produced NaN/Inf gradients in every LoRA attention/MLP adapter.
    # Disable fused SDPA kernels and use eager/manual attention instead.
    if hasattr(torch.backends.cuda, "enable_cudnn_sdp"):
        torch.backends.cuda.enable_cudnn_sdp(False)
    if hasattr(torch.backends.cuda, "enable_flash_sdp"):
        torch.backends.cuda.enable_flash_sdp(True)
    if hasattr(torch.backends.cuda, "enable_mem_efficient_sdp"):
        torch.backends.cuda.enable_mem_efficient_sdp(False)
    if hasattr(torch.backends.cuda, "enable_math_sdp"):
        torch.backends.cuda.enable_math_sdp(True)

    p0("Attention backend: SDPA (Flash enabled; cuDNN remains disabled)")
    p0(f"Visible GPUs: {os.environ.get('CUDA_VISIBLE_DEVICES', '0')}")
    p0(f"Stage: {args.stage}")
    p0(f"Samples: {args.num_samples}")
    p0(f"Epochs: {args.epochs}")
    if args.stage == "s1":
        p0(
            "S1 weights: "
            f"vv={args.s1_vv_weight}, tt={args.s1_tt_weight}, "
            f"base={args.s1_base_preserve_weight}, gen={args.s1_generation_weight}"
        )
    else:
        p0(
            "S2 weights: "
            f"vt={args.s2_vt_weight}, tv={args.s2_tv_weight}, "
            f"gen={args.s2_generation_weight}"
        )

    dataset = RLHFVDataset(
        args.data_path,
        args.num_samples,
        args.seed,
    )

    sampler = DistributedSampler(
        dataset,
        num_replicas=world,
        rank=rank,
        shuffle=True,
        seed=args.seed,
        drop_last=False,
    )

    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        sampler=sampler,
        num_workers=0,
        collate_fn=collate_keep_pil,
        pin_memory=True,
    )

    processor = AutoProcessor.from_pretrained(
        args.model_path,
        trust_remote_code=True,
    )

    # Required for correct teacher-forced prompt masking in generation_loss.
    if hasattr(processor, "tokenizer"):
        processor.tokenizer.padding_side = "right"

    # Frozen backbone remains BF16.
    model = LlavaNextForConditionalGeneration.from_pretrained(
        args.model_path,
        torch_dtype=torch.bfloat16,
        low_cpu_mem_usage=True,
        # IMPORTANT: the prior runs showed finite forward losses but
        # non-finite gradients originating during cuDNN SDPA backward.
        # Force Hugging Face's manual/eager attention implementation.
        attn_implementation="sdpa",
    )

    try:
        if args.stage == "s1":
            train_s1(
                args, model, processor,
                dataset, loader, sampler,
                device, world,
            )
        else:
            train_s2(
                args, model, processor,
                dataset, loader, sampler,
                device, world,
            )
    finally:
        if dist.is_initialized():
            # Avoid masking the original exception with a barrier deadlock.
            try:
                dist.destroy_process_group()
            except Exception:
                pass


if __name__ == "__main__":
    main()
#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""Two-stage INFUSE training for LLaVA-1.6 / LLaVA-NeXT.

The vision tower and base language-model weights are frozen. The multimodal
projector and LoRA adapters on the last four decoder layers are trainable in
FP32. S1 implements L_VV + L_TT: masked-view anchors and truthful/rejected
text anchors are recomputed from the current parameters, while the V-V negative
is the projector state from the preceding optimizer step. S2 starts from the
S1 checkpoint and implements L_VT + L_TV + L_G.

For paper-sized contrastive negatives, the global minibatch must be 16. The
launcher uses two GPUs with eight examples per GPU and no gradient accumulation.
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

    p.add_argument("--num_samples", type=int, default=2000)
    p.add_argument("--epochs", type=int, default=5)

    # PER GPU
    p.add_argument("--batch_size", type=int, default=8)
    # Contrastive losses use the actual global minibatch; for 2 GPUs use 8/GPU.
    p.add_argument("--grad_accum", type=int, default=1)

    p.add_argument("--lr", type=float, default=2e-5)
    p.add_argument("--tau", type=float, default=0.07)

    p.add_argument("--text_max_length", type=int, default=512)
    p.add_argument("--generation_max_new_tokens", type=int, default=48)

    p.add_argument("--last_n_llm_layers", type=int, default=4)
    p.add_argument("--lora_r", type=int, default=16)
    p.add_argument("--lora_alpha", type=int, default=32)
    p.add_argument("--lora_dropout", type=float, default=0.05)

    # S1 anchor construction.
    p.add_argument("--k_masks", type=int, default=100)
    p.add_argument("--mask_ratio", type=float, default=0.97)
    p.add_argument("--mask_grid", type=int, default=16)
    p.add_argument("--mask_microbatch", type=int, default=4)

    # Paper S1 objective: L_VV + L_TT.
    p.add_argument("--s1_vv_weight", type=float, default=1.0)
    p.add_argument("--s1_tt_weight", type=float, default=1.0)

    # Paper S2 objective: L_VT + L_TV + L_G.
    p.add_argument("--s2_vt_weight", type=float, default=1.0)
    p.add_argument("--s2_tv_weight", type=float, default=1.0)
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
# Random patch masking for S1
# ============================================================

def mask_image_patchwise(image, ratio=0.97, grid=16, rng=None):
    """Black out a random fraction of a regular image patch grid."""
    if not (0.0 <= ratio <= 1.0):
        raise ValueError(f"mask ratio must be in [0,1], got {ratio}")
    if grid <= 0:
        raise ValueError(f"mask grid must be positive, got {grid}")

    img = image.copy().convert("RGB")
    w, h = img.size
    cells = [(gy, gx) for gy in range(grid) for gx in range(grid)]
    n_mask = max(0, min(len(cells), int(round(ratio * len(cells)))))
    chooser = rng if rng is not None else random
    chosen = chooser.sample(cells, n_mask)
    draw = ImageDraw.Draw(img)
    for gy, gx in chosen:
        x0 = int(round(gx * w / grid))
        x1 = int(round((gx + 1) * w / grid))
        y0 = int(round(gy * h / grid))
        y1 = int(round((gy + 1) * h / grid))
        draw.rectangle([x0, y0, x1, y1], fill=(0, 0, 0))
    return img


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

def masked_visual_anchor_for_batch(
    vision, projector, processor, images, args, device, global_step
):
    """Build stop-gradient visual anchors with the current projector."""
    anchors = []
    for i, image in enumerate(images):
        sample_seed = (
            int(args.seed)
            + 1_000_003 * int(global_step)
            + 9_173 * (int(global_step) + i)
        )
        rng = random.Random(sample_seed)
        pieces = []
        remaining = int(args.k_masks)
        while remaining:
            n = min(int(args.mask_microbatch), remaining)
            views = [
                mask_image_patchwise(
                    image,
                    ratio=args.mask_ratio,
                    grid=args.mask_grid,
                    rng=rng,
                )
                for _ in range(n)
            ]
            pixels = move_batch(image_inputs(processor, views), device)
            hidden = vision_hidden(vision, pixels["pixel_values"], device)
            pieces.append(projected_visual_vector(projector, hidden).float())
            remaining -= n
        anchors.append(torch.cat(pieces, dim=0).mean(dim=0))
    return torch.stack(anchors).detach()


def _gather_rows(x, with_grad):
    if not dist.is_initialized() or dist.get_world_size() == 1:
        return x
    if with_grad:
        from torch.distributed.nn.functional import all_gather as dist_all_gather
        return torch.cat(list(dist_all_gather(x)), dim=0)
    parts = [torch.empty_like(x) for _ in range(dist.get_world_size())]
    dist.all_gather(parts, x.contiguous())
    return torch.cat(parts, dim=0)


def distributed_tt_loss(current, truth, rejected, tau):
    """T->T loss over the full distributed minibatch, with local gradients."""
    current_all = _gather_rows(current, with_grad=True)
    truth_all = _gather_rows(truth.detach(), with_grad=False)
    rejected_all = _gather_rows(rejected.detach(), with_grad=False)
    return tt_loss(current_all, truth_all, rejected_all, tau)


def train_s1(args, model, processor, dataset, loader, sampler, device, world):
    """Paper S1: L_VV + L_TT, with current anchors and a one-step lagged negative."""
    vision, projector, language_model = configure_trainable(model, args)
    model.to(device)
    model.config.use_cache = False
    if hasattr(model, "gradient_checkpointing_enable"):
        model.gradient_checkpointing_enable()
    if hasattr(model, "enable_input_require_grads"):
        model.enable_input_require_grads()

    for name, p in model.named_parameters():
        if p.requires_grad and p.dtype != torch.float32:
            raise RuntimeError(f"Trainable parameter {name} must be FP32; got {p.dtype}")

    previous_projector = deepcopy(projector).to(device).eval()
    for p in previous_projector.parameters():
        p.requires_grad_(False)

    params, optimizer, scheduler, total_steps = make_optimizer(model, loader, args)
    optimizer.zero_grad(set_to_none=True)
    global_step = 0
    start_time = time.time()

    p0(
        f"S1 global batch={args.batch_size} x {world}={args.batch_size * world}; "
        f"K={args.k_masks}, mask_ratio={args.mask_ratio}, epochs={args.epochs}"
    )

    for epoch in range(args.epochs):
        sampler.set_epoch(epoch)
        model.train()
        vision.eval()
        for batch_idx, batch in enumerate(loader):
            images = [x["image"] for x in batch]
            questions = [x["question"] for x in batch]
            chosen = [x["chosen"] for x in batch]
            rejected = [x["rejected"] for x in batch]

            clean_pixels = move_batch(image_inputs(processor, images), device)
            clean_hidden = vision_hidden(
                vision, clean_pixels["pixel_values"], device
            )
            current_v = projected_visual_vector(projector, clean_hidden)
            with torch.no_grad():
                previous_v = projected_visual_vector(
                    previous_projector, clean_hidden
                )
                visual_anchor = masked_visual_anchor_for_batch(
                    vision, projector, processor, images, args, device, global_step
                )

            # Generate t_hat with the current model; keep token identities fixed
            # while differentiating its decoder representation below.
            generated_text = generate_current(
                model, processor, images, questions, device,
                args.generation_max_new_tokens,
            )
            current_t = text_rep(
                language_model, processor, generated_text, device,
                args.text_max_length,
            )
            with torch.no_grad():
                truth_anchor = text_rep(
                    language_model, processor, chosen, device,
                    args.text_max_length,
                )
                rejected_anchor = text_rep(
                    language_model, processor, rejected, device,
                    args.text_max_length,
                )

            loss_vv = vv_loss(current_v, visual_anchor, previous_v, args.tau)
            loss_tt = distributed_tt_loss(
                current_t, truth_anchor, rejected_anchor, args.tau
            )
            loss = (
                args.s1_vv_weight * loss_vv.float()
                + args.s1_tt_weight * loss_tt.float()
            )
            require_finite("S1 loss", loss)
            loss.backward()

            check_grads(model)
            sync_gradients_fp32(model)
            check_grads(model)
            grad_norm = torch.nn.utils.clip_grad_norm_(
                params, max_norm=args.grad_clip, error_if_nonfinite=True
            )
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)

            # The next update uses the projector from this just-completed step.
            previous_projector.load_state_dict(projector.state_dict())
            global_step += 1

            mean_loss = mean_scalar(float(loss.detach()), device)
            if args.save_every > 0 and global_step % args.save_every == 0:
                p0(
                    f"[S1] epoch={epoch+1}/{args.epochs} step={global_step}/"
                    f"{total_steps} Lvv={loss_vv.item():.5f} "
                    f"Ltt={loss_tt.item():.5f} L={mean_loss:.5f} "
                    f"grad={float(grad_norm):.4f}", flush=True
                )
                save_checkpoint(
                    model, processor, optimizer, scheduler,
                    os.path.join(args.output_dir, f"step-{global_step}"),
                    "s1", epoch + 1, global_step, args,
                )
                barrier()

        save_checkpoint(
            model, processor, optimizer, scheduler,
            os.path.join(args.output_dir, f"epoch-{epoch+1}"),
            "s1", epoch + 1, global_step, args,
        )
        barrier()
        torch.cuda.empty_cache()
        gc.collect()

    save_checkpoint(
        model, processor, optimizer, scheduler,
        args.output_dir, "s1", args.epochs, global_step, args,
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

    if hasattr(model, "gradient_checkpointing_enable"):
        model.gradient_checkpointing_enable()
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
        "s1_vv_weight", "s1_tt_weight", "s2_vt_weight", "s2_tv_weight",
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

    # Use eager attention for stable training and broad Transformers compatibility.
    if hasattr(torch.backends.cuda, "enable_cudnn_sdp"):
        torch.backends.cuda.enable_cudnn_sdp(False)
    if hasattr(torch.backends.cuda, "enable_flash_sdp"):
        torch.backends.cuda.enable_flash_sdp(False)
    if hasattr(torch.backends.cuda, "enable_mem_efficient_sdp"):
        torch.backends.cuda.enable_mem_efficient_sdp(False)
    if hasattr(torch.backends.cuda, "enable_math_sdp"):
        torch.backends.cuda.enable_math_sdp(True)

    p0("Attention backend: eager")
    if args.batch_size * world != 16 or args.grad_accum != 1:
        raise ValueError("Paper-faithful contrastive training requires batch_size * world_size = 16 and grad_accum = 1.")

    p0(f"World size: {world}")
    p0(f"Visible GPUs: {os.environ.get('CUDA_VISIBLE_DEVICES', '0')}")
    p0(f"Stage: {args.stage}")
    p0(f"Samples: {args.num_samples}")
    p0(f"Epochs: {args.epochs}")
    if args.stage == "s1":
        p0(
            "S1 weights: "
            f"vv={args.s1_vv_weight}, tt={args.s1_tt_weight}"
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

    # Keep right padding so last_valid_token selects the EOS representation.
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
        attn_implementation="eager",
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
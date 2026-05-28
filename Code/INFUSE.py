#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import math
import json
import argparse
import time
import datetime
from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import pandas as pd
from PIL import Image
import requests
from io import BytesIO

from llava.model.builder import load_pretrained_model
from llava.mm_utils import get_model_name_from_path
from transformers import get_linear_schedule_with_warmup, GenerationConfig

import wandb


# ==========================
# Logging helpers
# ==========================

def log_info(msg: str):
    ts = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S,%f")[:-3]
    print(f"[{ts}] [INFO] {msg}", flush=True)


def safe_normalize(x: torch.Tensor, dim: int = -1, eps: float = 1e-6) -> torch.Tensor:
    x = x.to(torch.float32)
    x = torch.nan_to_num(x, nan=0.0, posinf=1e4, neginf=-1e4)
    norm = torch.norm(x, p=2, dim=dim, keepdim=True)
    norm = torch.clamp(norm, min=eps)
    x = x / norm
    x = torch.nan_to_num(x, nan=0.0, posinf=1e4, neginf=-1e4)
    return x


# ==========================
# Dataset
# ==========================

class RLHFVDataset(Dataset):
    """
    Parquet schema:
      - 'image'  (bytes / dict / path / url)
      - 'text'   (JSON {"question","chosen","rejected"} or plain string)
    """

    def __init__(self, parquet_path: str, image_root: str, max_samples: Optional[int] = None):
        df = pd.read_parquet(parquet_path)
        if max_samples is not None and max_samples < len(df):
            df = df.iloc[:max_samples].reset_index(drop=True)
        else:
            df = df.reset_index(drop=True)
        self.df = df
        self.image_root = image_root
        self._missing_warned = 0
        self._http_warned = 0

    # ----- image helpers -----

    def _string_looks_like_coco_file(self, s: str) -> bool:
        s = os.path.basename(s.strip())
        return len(s) == 16 and s.endswith(".jpg") and s[:-4].isdigit()

    def _to_coco_url(self, s: str) -> str:
        fname = os.path.basename(s.strip())
        return f"http://images.cocodataset.org/train2017/{fname}"

    def _maybe_coco_url(self, s: str) -> Optional[str]:
        if not isinstance(s, str):
            return None
        s = s.strip()
        if s.startswith("http://") or s.startswith("https://"):
            return s
        if self._string_looks_like_coco_file(s):
            return self._to_coco_url(s)
        if "train2017" in s and self._string_looks_like_coco_file(os.path.basename(s)):
            return self._to_coco_url(s)
        return None

    def _resolve_image_ref(self, img_field: Any) -> Dict[str, Any]:
        # raw bytes
        if isinstance(img_field, (bytes, bytearray, memoryview)):
            return {"kind": "bytes", "bytes": bytes(img_field)}

        if isinstance(img_field, dict):
            # embedded bytes
            if "bytes" in img_field and isinstance(
                img_field["bytes"], (bytes, bytearray, memoryview)
            ):
                return {"kind": "bytes", "bytes": bytes(img_field["bytes"])}

            # url-like
            for key in ["coco_url", "flickr_url", "url", "image_url", "web_url"]:
                if key in img_field and isinstance(img_field[key], str):
                    u = img_field[key].strip()
                    if u.startswith("http://") or u.startswith("https://"):
                        return {"kind": "http", "url": u}

            # path-like
            for key in ["image_path", "path", "file_name", "image", "relpath"]:
                if key in img_field and isinstance(img_field[key], str):
                    maybe = self._maybe_coco_url(img_field[key])
                    if maybe is not None:
                        return {"kind": "http", "url": maybe}
                    s = img_field[key].strip()
                    if os.path.isabs(s):
                        return {"kind": "local", "path": s}
                    return {"kind": "local", "path": os.path.join(self.image_root, s)}

            # nested dicts
            for key in ["data", "meta"]:
                if key in img_field and isinstance(img_field[key], dict):
                    return self._resolve_image_ref(img_field[key])

            # last resort: any string value
            for v in img_field.values():
                if isinstance(v, str):
                    maybe = self._maybe_coco_url(v)
                    if maybe is not None:
                        return {"kind": "http", "url": maybe}
                    s = v.strip()
                    if os.path.isabs(s):
                        return {"kind": "local", "path": s}
                    return {"kind": "local", "path": os.path.join(self.image_root, s)}

        if isinstance(img_field, str):
            maybe = self._maybe_coco_url(img_field)
            if maybe is not None:
                return {"kind": "http", "url": maybe}
        s = str(img_field).strip()
        if os.path.isabs(s):
            return {"kind": "local", "path": s}
        return {"kind": "local", "path": os.path.join(self.image_root, s)}

    def _parse_text_field(self, txt_field: Any) -> Dict[str, str]:
        if isinstance(txt_field, dict):
            return txt_field
        if isinstance(txt_field, str):
            try:
                obj = json.loads(txt_field)
                if isinstance(obj, dict):
                    return obj
            except Exception:
                return {"question": "", "chosen": txt_field, "rejected": ""}
        s = str(txt_field)
        return {"question": "", "chosen": s, "rejected": ""}

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        img_col = row["image"]

        image = None
        loaded_ok = False

        # inline bytes
        if isinstance(img_col, (bytes, bytearray, memoryview)):
            try:
                image = Image.open(BytesIO(bytes(img_col))).convert("RGB")
                loaded_ok = True
            except Exception as e:
                if self._missing_warned < 10:
                    print(f"[WARN] decode image bytes idx={idx} ({e}); fallback.", flush=True)
                    self._missing_warned += 1
        elif isinstance(img_col, dict) and "bytes" in img_col and isinstance(
            img_col["bytes"], (bytes, bytearray, memoryview)
        ):
            try:
                image = Image.open(BytesIO(bytes(img_col["bytes"]))).convert("RGB")
                loaded_ok = True
            except Exception as e:
                if self._missing_warned < 10:
                    print(f"[WARN] decode image['bytes'] idx={idx} ({e}); fallback.", flush=True)
                    self._missing_warned += 1

        # fallback to path/url
        if not loaded_ok:
            if "image_path" in self.df.columns:
                v = row["image_path"]
                img_field_for_ref = v if isinstance(v, str) and v.strip() else img_col
            else:
                img_field_for_ref = img_col

            ref = self._resolve_image_ref(img_field_for_ref)
            try:
                if ref["kind"] == "http":
                    url = ref["url"]
                    resp = requests.get(url, timeout=10)
                    resp.raise_for_status()
                    image = Image.open(BytesIO(resp.content)).convert("RGB")
                    if self._http_warned < 5:
                        print(f"[INFO] Loaded image from HTTP: {url}", flush=True)
                        self._http_warned += 1
                elif ref["kind"] == "local":
                    path = ref["path"]
                    if not os.path.exists(path):
                        raise FileNotFoundError(path)
                    image = Image.open(path).convert("RGB")
                else:
                    raise RuntimeError(f"Unexpected ref kind {ref['kind']}")
            except Exception as e:
                if self._missing_warned < 20:
                    print(f"[WARN] load image idx={idx}, ref={ref} ({e}); dummy.", flush=True)
                    self._missing_warned += 1
                image = Image.new("RGB", (336, 336), (128, 128, 128))

        txt_field = row["text"]
        txt_json = self._parse_text_field(txt_field)
        question = txt_json.get("question", "") or ""
        chosen = txt_json.get("chosen", "") or ""
        rejected = txt_json.get("rejected", "") or ""

        return {
            "image": image,
            "question": question,
            "chosen": chosen,
            "rejected": rejected,
        }


# ==========================
# Collate
# ==========================

@dataclass
class Batch:
    pixel_values: torch.Tensor
    input_ids_gt: torch.Tensor
    attn_gt: torch.Tensor
    input_ids_rej: torch.Tensor
    attn_rej: torch.Tensor
    prompt_ids: torch.Tensor
    prompt_attn: torch.Tensor


def collate_fn(batch, image_processor, tokenizer, device: Optional[torch.device] = None):
    images = [b["image"] for b in batch]
    questions = [b["question"] for b in batch]
    chosen = [b["chosen"] for b in batch]
    rejected = [b["rejected"] for b in batch]

    pixel_values = image_processor(images=images, return_tensors="pt")["pixel_values"]

    prompts = [f"USER: {q}\nASSISTANT:" for q in questions]
    prompt_enc = tokenizer(
        prompts, return_tensors="pt", padding=True, truncation=True, max_length=256
    )
    gt_enc = tokenizer(
        chosen, return_tensors="pt", padding=True, truncation=True, max_length=256
    )
    rej_enc = tokenizer(
        rejected, return_tensors="pt", padding=True, truncation=True, max_length=256
    )

    if device is not None:
        pixel_values = pixel_values.to(device)
        prompt_ids = prompt_enc["input_ids"].to(device)
        prompt_attn = prompt_enc["attention_mask"].to(device)
        input_ids_gt = gt_enc["input_ids"].to(device)
        attn_gt = gt_enc["attention_mask"].to(device)
        input_ids_rej = rej_enc["input_ids"].to(device)
        attn_rej = rej_enc["attention_mask"].to(device)
    else:
        prompt_ids = prompt_enc["input_ids"]
        prompt_attn = prompt_enc["attention_mask"]
        input_ids_gt = gt_enc["input_ids"]
        attn_gt = gt_enc["attention_mask"]
        input_ids_rej = rej_enc["input_ids"]
        attn_rej = rej_enc["attention_mask"]

    return Batch(
        pixel_values=pixel_values,
        input_ids_gt=input_ids_gt,
        attn_gt=attn_gt,
        input_ids_rej=input_ids_rej,
        attn_rej=attn_rej,
        prompt_ids=prompt_ids,
        prompt_attn=prompt_attn,
    )


# ==========================
# Masking for visual anchors (S1)
# ==========================

def make_patch_mask(B: int, H: int, W: int, mask_ratio: float, patch_size: int, device: torch.device):
    ph = H // patch_size
    pw = W // patch_size
    total_patches = ph * pw
    num_mask = int(mask_ratio * total_patches)
    mask_patches = torch.ones((B, total_patches), device=device)
    for b in range(B):
        idx = torch.randperm(total_patches, device=device)[:num_mask]
        mask_patches[b, idx] = 0.0
    mask_patches = mask_patches.view(B, 1, ph, pw)
    mask = mask_patches.repeat_interleave(patch_size, dim=2).repeat_interleave(
        patch_size, dim=3
    )
    mask = mask[:, :, :H, :W]
    return mask


# ==========================
# Model
# ==========================

class ShiftPPForLLaVA(nn.Module):
    def __init__(self, llava_model_name: str, d_proj: int = 1024):
        super().__init__()

        model_name = get_model_name_from_path(llava_model_name)
        tokenizer, llava_model, image_processor, _ = load_pretrained_model(
            llava_model_name, None, model_name
        )

        self.llava = llava_model
        self.tokenizer = tokenizer
        self.image_processor = image_processor

        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        self.vision = self.llava.get_vision_tower()
        d_vision = self.vision.config.hidden_size
        d_llm = self.llava.model.config.hidden_size

        # -------- patch LLaVA.encode_images to fix dtype mismatch --------
        base_llava = self.llava
        vision_tower = self.vision

        def _patched_encode_images(this, images):
            image_features = vision_tower(images)
            if not isinstance(image_features, torch.Tensor):
                image_features = image_features.last_hidden_state

            proj = this.get_model().mm_projector
            if isinstance(proj, nn.Sequential):
                target_dtype = proj[0].weight.dtype
            else:
                target_dtype = proj.weight.dtype

            image_features = image_features.to(dtype=target_dtype)
            image_features = proj(image_features)
            return image_features

        if hasattr(base_llava, "encode_images"):
            base_llava.encode_images = _patched_encode_images.__get__(base_llava, type(base_llava))
            log_info("[DEBUG] Patched llava.encode_images with dtype-safe version.")

        # ---- projection heads ----
        self.proj_v = nn.Linear(d_vision, d_proj)
        self.proj_v_prev = nn.Linear(d_vision, d_proj)
        self.proj_v_prev.load_state_dict(self.proj_v.state_dict())
        for p in self.proj_v_prev.parameters():
            p.requires_grad = False  # frozen "previous" projector

        self.proj_t = nn.Linear(d_llm, d_proj)

        # ---- freeze everything, then selectively unfreeze ----
        for p in self.llava.parameters():
            p.requires_grad = False

        # unfreeze mm_projector
        if hasattr(self.llava, "mm_projector") and self.llava.mm_projector is not None:
            for p in self.llava.mm_projector.parameters():
                p.requires_grad = True
            log_info("[DEBUG] Unfroze llava.mm_projector parameters.")

        # unfreeze last N transformer blocks of LLM (+ final norm + lm_head)
        N_LAYERS_TRAIN = 4
        try:
            layers = self.llava.model.model.layers
            final_norm = self.llava.model.model.norm
        except AttributeError:
            layers = self.llava.model.layers
            final_norm = getattr(self.llava.model, "norm", None)

        for layer in layers[-N_LAYERS_TRAIN:]:
            for p in layer.parameters():
                p.requires_grad = True

        if final_norm is not None:
            for p in final_norm.parameters():
                p.requires_grad = True

        if hasattr(self.llava, "lm_head") and self.llava.lm_head is not None:
            for p in self.llava.lm_head.parameters():
                p.requires_grad = True

        # (optional) unfreeze LoRA modules if they exist
        lora_param_count = 0
        for name, p in self.llava.named_parameters():
            if "lora" in name.lower():
                p.requires_grad = True
                lora_param_count += p.numel()
        log_info(f"[DEBUG] LoRA trainable params: {lora_param_count/1e6:.2f}M")

        # always train projectors
        for p in self.proj_v.parameters():
            p.requires_grad = True
        for p in self.proj_t.parameters():
            p.requires_grad = True

        self.patch_size = getattr(self.vision.config, "patch_size", 16)

        num_trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        log_info(f"Trainable params in model: {num_trainable/1e6:.2f}M (LLM + heads)")

    # ----- encoders / decoders -----

    def encode_image_cls(self, pixel_values: torch.Tensor):
        """Return CLS embedding in float32 (safe for projectors & contrastive loss)."""
        try:
            out = self.vision(pixel_values)
        except TypeError:
            try:
                out = self.vision(images=pixel_values)
            except TypeError:
                out = self.vision(pixel_values=pixel_values)

        feats = out if isinstance(out, torch.Tensor) else out.last_hidden_state
        cls = feats[:, 0]                      # (B, d_vision)
        cls = cls.to(torch.float32)
        cls = torch.nan_to_num(cls, nan=0.0, posinf=1e4, neginf=-1e4)
        return cls

    @staticmethod
    def last_token_hidden(self_hidden: torch.Tensor, attn_mask: torch.Tensor):
        lengths = attn_mask.sum(dim=-1) - 1
        idx = torch.arange(self_hidden.size(0), device=self_hidden.device)
        return self_hidden[idx, lengths]

    def encode_text_hidden(self, input_ids, attn_mask):
        """Return last-layer hidden states in float32 (safe for proj_t & contrastive loss)."""
        llama = self.llava.model
        out = llama(
            input_ids=input_ids,
            attention_mask=attn_mask,
            output_hidden_states=True,
            use_cache=False,
        )
        hidden = out.hidden_states[-1]         # (B, T, d_llm)
        hidden = hidden.to(torch.float32)
        hidden = torch.nan_to_num(hidden, nan=0.0, posinf=1e4, neginf=-1e4)
        return hidden

    def decode_captions(self, batch: Batch, max_new_tokens: int = 64) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Generate captions t^ from (image, question) prompt.
        """
        with torch.no_grad():
            gen_ids = self.llava.generate(
                batch.prompt_ids,
                attention_mask=batch.prompt_attn,
                images=batch.pixel_values,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                num_beams=1,
                pad_token_id=self.tokenizer.eos_token_id,
            )
        gen_attn = (gen_ids != self.tokenizer.pad_token_id).long()
        return gen_ids, gen_attn

    # ---------- Stage 1: V→V, T→T ----------

    def stage1_losses(self, batch: Batch, z_v_bar: torch.Tensor,
                      tau_vv: float = 0.1, tau_tt: float = 0.1):
        device = batch.pixel_values.device
        B = batch.pixel_values.size(0)

        # V→V: clean vs anchor vs previous
        v_clean = self.encode_image_cls(batch.pixel_values)
        z_v_plus = self.proj_v(v_clean)
        with torch.no_grad():
            z_v_prev = self.proj_v_prev(v_clean)

        z_v_bar = z_v_bar.to(device=device, dtype=torch.float32)

        z_v_plus_n = safe_normalize(z_v_plus, dim=-1)
        z_v_bar_n = safe_normalize(z_v_bar, dim=-1)
        z_v_prev_n = safe_normalize(z_v_prev, dim=-1)

        sim_pos_vv = (z_v_plus_n * z_v_bar_n).sum(-1) / max(tau_vv, 1e-4)
        sim_neg_vv = (z_v_plus_n * z_v_prev_n).sum(-1) / max(tau_vv, 1e-4)

        logits_vv = torch.stack([sim_pos_vv, sim_neg_vv], dim=-1)
        logits_vv = torch.clamp(logits_vv, -50.0, 50.0)
        logits_vv = torch.nan_to_num(logits_vv, nan=0.0, posinf=50.0, neginf=-50.0)
        labels_vv = torch.zeros(B, dtype=torch.long, device=device)
        loss_vv = F.cross_entropy(logits_vv, labels_vv)

        # T→T: generated caption vs GT anchor vs hallucinated
        with torch.no_grad():
            hidden_anchor = self.encode_text_hidden(batch.input_ids_gt, batch.attn_gt)
            h_anchor_last = self.last_token_hidden(hidden_anchor, batch.attn_gt)
            z_t_anchor = self.proj_t(h_anchor_last)

            hidden_hall = self.encode_text_hidden(batch.input_ids_rej, batch.attn_rej)
            h_hall_last = self.last_token_hidden(hidden_hall, batch.attn_rej)
            z_t_hall = self.proj_t(h_hall_last)

        gen_ids, gen_attn = self.decode_captions(batch, max_new_tokens=64)
        hidden_cur = self.encode_text_hidden(gen_ids, gen_attn)
        h_cur_last = self.last_token_hidden(hidden_cur, gen_attn)
        z_t_cur = self.proj_t(h_cur_last)

        z_t_cur_n = safe_normalize(z_t_cur, dim=-1)
        z_t_anchor_n = safe_normalize(z_t_anchor, dim=-1)
        z_t_hall_n = safe_normalize(z_t_hall, dim=-1)

        sim_pos_tt = (z_t_cur_n * z_t_anchor_n).sum(-1) / max(tau_tt, 1e-4)
        sim_pairs = (z_t_cur_n @ z_t_hall_n.T) / max(tau_tt, 1e-4)

        logits_tt = torch.cat(
            [sim_pos_tt.unsqueeze(1), sim_pairs], dim=1
        )  # (B, 1 + B)

        logits_tt = torch.clamp(logits_tt, -50.0, 50.0)
        logits_tt = torch.nan_to_num(logits_tt, nan=0.0, posinf=50.0, neginf=-50.0)
        labels_tt = torch.zeros(B, dtype=torch.long, device=device)
        loss_tt = F.cross_entropy(logits_tt, labels_tt)

        return (
            loss_vv,
            loss_tt,
            sim_pos_vv.mean().item(),
            sim_neg_vv.mean().item(),
            sim_pos_tt.mean().item(),
        )

    # ---------- Stage 2: V↔T + caption CE L_G ----------

    def stage2_losses(self, batch: Batch,
                      tau_vt: float = 0.1, tau_tv: float = 0.1,
                      lambda_lg: float = 1.0):
        """
        Stage 2:
          - L_{V→T}: image -> GT caption (InfoNCE with all other captions as negatives)
          - L_{T→V}: GT caption -> image (InfoNCE with all other images as negatives)
          - L_G     : caption CE on GT caption (LLM language loss)
        """
        device = batch.pixel_values.device

        # ---- filter out samples with empty GT caption (no valid tokens) ----
        valid_mask = (batch.attn_gt.sum(dim=1) > 1)  # at least 2 tokens (non-all-pad)
        if valid_mask.sum() == 0:
            # no valid sample: return zeros (finite, no NaN)
            zero = torch.zeros((), device=device, dtype=torch.float32)
            return zero, zero, zero

        pixel_values = batch.pixel_values[valid_mask]
        input_ids_gt = batch.input_ids_gt[valid_mask]
        attn_gt = batch.attn_gt[valid_mask]

        B = pixel_values.size(0)

        # ---- V: image embeddings (float32) ----
        v_clean = self.encode_image_cls(pixel_values)        # (B, d_vision, f32)
        z_v = self.proj_v(v_clean)                           # (B, d_proj)
        z_v = torch.nan_to_num(z_v, nan=0.0, posinf=1e4, neginf=-1e4).to(torch.float32)
        z_v_n = safe_normalize(z_v, dim=-1)                  # (B, d_proj)

        # ---- T: GT caption embeddings (float32) ----
        hidden_gt = self.encode_text_hidden(input_ids_gt, attn_gt)  # (B, T, d_llm, f32)
        h_gt_last = self.last_token_hidden(hidden_gt, attn_gt)      # (B, d_llm)
        z_t_gt = self.proj_t(h_gt_last)                             # (B, d_proj)
        z_t_gt = torch.nan_to_num(z_t_gt, nan=0.0, posinf=1e4, neginf=-1e4).to(torch.float32)
        z_t_gt_n = safe_normalize(z_t_gt, dim=-1)                   # (B, d_proj)

        # ---- L_{V→T}: image -> GT caption (diagonal positives) ----
        logits_vt = torch.matmul(z_v_n, z_t_gt_n.T) / max(tau_vt, 1e-4)         # (B, B)
        logits_vt = torch.clamp(logits_vt, -50.0, 50.0)
        logits_vt = torch.nan_to_num(logits_vt, nan=0.0, posinf=50.0, neginf=-50.0)
        labels_vt = torch.arange(B, dtype=torch.long, device=device)
        loss_vt = F.cross_entropy(logits_vt, labels_vt)

        # ---- L_{T→V}: GT caption -> image (diagonal positives) ----
        logits_tv = torch.matmul(z_t_gt_n, z_v_n.T) / max(tau_tv, 1e-4)         # (B, B)
        logits_tv = torch.clamp(logits_tv, -50.0, 50.0)
        logits_tv = torch.nan_to_num(logits_tv, nan=0.0, posinf=50.0, neginf=-50.0)
        labels_tv = torch.arange(B, dtype=torch.long, device=device)
        loss_tv = F.cross_entropy(logits_tv, labels_tv)

        # ---- Caption CE L_G on GT caption ----
        labels = input_ids_gt.clone()
        labels[attn_gt == 0] = -100

        llama = self.llava.model
        out = llama(
            input_ids=input_ids_gt,
            attention_mask=attn_gt,
            use_cache=False,
        )
        hidden = out.last_hidden_state                    # (B, T, d_llm) fp16/bf16
        lm_dtype = self.llava.lm_head.weight.dtype
        hidden = hidden.to(lm_dtype)

        logits = self.llava.lm_head(hidden)               # (B, T, vocab)
        shift_logits = logits[:, :-1, :].contiguous()
        shift_labels = labels[:, 1:].contiguous()

        valid_ce_mask = (shift_labels != -100)
        if not valid_ce_mask.any():
            # if somehow all positions are ignore_index, set L_G = 0 (finite)
            loss_lg = torch.zeros((), device=device, dtype=torch.float32)
        else:
            shift_logits = torch.clamp(shift_logits, -50.0, 50.0)
            shift_logits = torch.nan_to_num(shift_logits, nan=0.0, posinf=50.0, neginf=-50.0)
            loss_fct = nn.CrossEntropyLoss(ignore_index=-100)
            loss_lg = loss_fct(
                shift_logits.view(-1, shift_logits.size(-1)),
                shift_labels.view(-1),
            ) * lambda_lg

        # final safety: make sure all 3 are finite
        for name, l in [("vt", loss_vt), ("tv", loss_tv), ("lg", loss_lg)]:
            if not torch.isfinite(l):
                log_info(f"[WARN][S2] {name} loss non-finite in stage2_losses; forcing zero.")
        loss_vt = torch.nan_to_num(loss_vt, nan=0.0, posinf=50.0, neginf=-50.0)
        loss_tv = torch.nan_to_num(loss_tv, nan=0.0, posinf=50.0, neginf=-50.0)
        loss_lg = torch.nan_to_num(loss_lg, nan=0.0, posinf=50.0, neginf=-50.0)

        return loss_vt, loss_tv, loss_lg


# ==========================
# Visual anchors (Stage 1)
# ==========================

def precompute_visual_anchors(
    model: ShiftPPForLLaVA,
    ds: Dataset,
    batch_size: int,
    num_perturb: int,
    perturb_chunk_size: int,
    mask_ratio: float,
    device: torch.device,
    outdir: str,
) -> torch.Tensor:
    dl = DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        collate_fn=lambda b: collate_fn(b, model.image_processor, model.tokenizer, device),
    )

    N = len(ds)
    d_proj = model.proj_v.out_features
    anchors = torch.zeros(N, d_proj, dtype=torch.float32)
    idx_offset = 0
    done = 0
    milestone = max(1, N // 200)
    next_m = milestone

    model.eval()
    with torch.no_grad():
        for batch in dl:
            pixel_values = batch.pixel_values
            B, _, H, W = pixel_values.shape

            sum_z = torch.zeros(B, d_proj, device=device, dtype=torch.float32)
            remaining = num_perturb
            while remaining > 0:
                k_this = min(perturb_chunk_size, remaining)
                remaining -= k_this

                pv_rep = pixel_values.repeat_interleave(k_this, dim=0)
                mask = make_patch_mask(
                    B=B * k_this,
                    H=H,
                    W=W,
                    mask_ratio=mask_ratio,
                    patch_size=model.patch_size,
                    device=device,
                )
                masked_imgs = pv_rep * mask

                v_m = model.encode_image_cls(masked_imgs).to(torch.float32)
                z_m = model.proj_v_prev(v_m).to(torch.float32)
                z_m = torch.nan_to_num(z_m, nan=0.0, posinf=1e4, neginf=-1e4)
                z_m = z_m.view(B, k_this, -1).sum(dim=1)
                sum_z += z_m

            z_v_bar = (sum_z / float(num_perturb)).cpu()
            anchors[idx_offset:idx_offset + B] = z_v_bar
            idx_offset += B
            done += B

            while done >= next_m and next_m <= N:
                log_info(f"[PRE] masking progress: {done}/{N} images")
                next_m += milestone

    log_info(f"[PRE] done: {N} images × {num_perturb} views = {N * num_perturb}")
    os.makedirs(outdir, exist_ok=True)
    path = os.path.join(outdir, "visual_anchors.pt")
    torch.save(anchors, path)
    log_info(f"[PRE] saved visual anchors to {path}")
    model.train()
    return anchors


# ==========================
# Save helpers
# ==========================

def save_llava_and_tokenizer(llava_model, tokenizer, ckpt_dir: str):
    os.makedirs(ckpt_dir, exist_ok=True)

    try:
        llava_model.save_pretrained(
            ckpt_dir,
            safe_serialization=True,
            max_shard_size="2GB",
        )
        log_info(f"[CKPT] Saved HF-style model to {ckpt_dir}")
    except Exception as e:
        log_info(f"[CKPT] save_pretrained failed ({e}); saving state_dict only.")
        torch.save(llava_model.state_dict(), os.path.join(ckpt_dir, "pytorch_model.bin"))
    else:
        torch.save(llava_model.state_dict(), os.path.join(ckpt_dir, "pytorch_model.bin"))

    try:
        tokenizer.save_pretrained(ckpt_dir)
    except Exception as e:
        log_info(f"[CKPT] Could not save tokenizer: {e}")

    try:
        gen_config = GenerationConfig.from_model_config(llava_model.config)
        gen_config.save_pretrained(ckpt_dir)
    except Exception as e:
        log_info(f"[CKPT] Could not save GenerationConfig: {e}")


# ==========================
# Main train
# ==========================

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=["s1", "s2"], required=True)
    parser.add_argument("--data", type=str, required=True)
    parser.add_argument("--image-root", type=str, required=True)
    parser.add_argument("--out", type=str, required=True)
    parser.add_argument("--llava-model", type=str, required=True)

    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--lr", type=float, default=2e-6)
    parser.add_argument("--num-perturb", type=int, default=100)
    parser.add_argument("--perturb-chunk-size", type=int, default=10)
    parser.add_argument("--mask-ratio", type=float, default=0.97)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--grad-accum-steps", type=int, default=1)
    parser.add_argument("--log-every", type=int, default=5)

    parser.add_argument("--s1-ckpt", type=str, default=None)
    parser.add_argument("--max-samples", type=int, default=None)

    parser.add_argument("--tau-vv", type=float, default=0.1)
    parser.add_argument("--tau-tt", type=float, default=0.1)
    parser.add_argument("--tau-vt", type=float, default=0.1)
    parser.add_argument("--tau-tv", type=float, default=0.1)
    parser.add_argument("--w-vv", type=float, default=1.0)
    parser.add_argument("--w-tt", type=float, default=1.0)
    parser.add_argument("--w-vt", type=float, default=1.0)
    parser.add_argument("--w-tv", type=float, default=1.0)
    parser.add_argument("--w-lg", type=float, default=1.0)

    # wandb
    parser.add_argument("--use-wandb", action="store_true")
    parser.add_argument("--wandb-project", type=str, default="shiftpp")
    parser.add_argument("--wandb-entity", type=str, default=None)
    parser.add_argument("--wandb-run-name", type=str, default=None)

    args = parser.parse_args()

    torch.manual_seed(42)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(42)
    torch.set_float32_matmul_precision("high")

    if args.stage == "s2" and args.s1_ckpt is None:
        raise ValueError("--s1-ckpt must be provided for stage s2")

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")

    # ---- Safe W&B init ----
    use_wandb = False
    if args.use_wandb:
        try:
            wandb.init(
                project=args.wandb_project,
                entity=args.wandb_entity,
                name=args.wandb_run_name,
                config=vars(args),
            )
            use_wandb = True
            log_info("[W&B] Logging enabled.")
        except Exception as e:
            log_info(f"[W&B] init failed ({e}); disabling wandb logging.")
            use_wandb = False

    log_info(f"Initializing ShiftPPForLLaVA with model: {args.llava_model}")
    model = ShiftPPForLLaVA(llava_model_name=args.llava_model, d_proj=1024).to(device)

    ds = RLHFVDataset(args.data, args.image_root, max_samples=args.max_samples)

    visual_anchors = None
    if args.stage == "s1":
        log_info(
            f"[PRE] start anchors on {len(ds)} images, "
            f"K={args.num_perturb}, mask_ratio={args.mask_ratio}"
        )
        visual_anchors = precompute_visual_anchors(
            model,
            ds,
            batch_size=args.batch_size,
            num_perturb=args.num_perturb,
            perturb_chunk_size=args.perturb_chunk_size,
            mask_ratio=args.mask_ratio,
            device=device,
            outdir=args.out,
        )
    else:
        llava_bin = os.path.join(args.s1_ckpt, "pytorch_model.bin")
        log_info(f"[S2] loading LLaVA weights from {llava_bin}")
        state = torch.load(llava_bin, map_location=device)
        missing, unexpected = model.llava.load_state_dict(state, strict=False)
        log_info(f"[S2] loaded LLaVA: missing={len(missing)}, unexpected={len(unexpected)}")

        proj_path = os.path.join(args.s1_ckpt, "shiftpp_projectors.pt")
        log_info(f"[S2] loading projectors from {proj_path}")
        proj_state = torch.load(proj_path, map_location=device)
        model.proj_v.load_state_dict(proj_state["proj_v"])
        model.proj_t.load_state_dict(proj_state["proj_t"])

    shuffle_flag = False if args.stage == "s1" else True
    dl = DataLoader(
        ds,
        batch_size=args.batch_size,
        shuffle=shuffle_flag,
        num_workers=0,
        collate_fn=lambda b: collate_fn(b, model.image_processor, model.tokenizer, device),
    )

    params = [p for p in model.parameters() if p.requires_grad]
    num_trainable = sum(p.numel() for p in params)
    log_info(f"[DEBUG] Optimizer sees {len(params)} tensors, {num_trainable/1e6:.2f}M params.")
    if len(params) == 0:
        log_info("[FATAL] No trainable parameters! Exiting.")
        if use_wandb:
            wandb.finish()
        return

    optimizer = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.01)

    raw_steps_per_epoch = math.ceil(len(ds) / args.batch_size)
    total_opt_steps = args.epochs * math.ceil(raw_steps_per_epoch / args.grad_accum_steps)

    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=int(0.05 * total_opt_steps),
        num_training_steps=total_opt_steps,
    )

    os.makedirs(args.out, exist_ok=True)
    model.train()
    start_time = time.time()
    global_step = 0

    for epoch in range(1, args.epochs + 1):
        epoch_start = time.time()
        step_in_epoch = 0
        epoch_opt_steps = 0

        epoch_loss_sum = 0.0
        epoch_vv_sum = 0.0
        epoch_tt_sum = 0.0
        epoch_vt_sum = 0.0
        epoch_tv_sum = 0.0
        epoch_lg_sum = 0.0

        start_idx = 0
        proj_v_norm_start = None
        proj_t_norm_start = None

        for batch in dl:
            step_in_epoch += 1

            if args.stage == "s1":
                B = batch.pixel_values.size(0)
                z_v_bar_batch = visual_anchors[start_idx:start_idx + B].to(device)
                start_idx += B

                loss_vv, loss_tt, sim_vv_pos, sim_vv_neg, sim_tt_pos = model.stage1_losses(
                    batch,
                    z_v_bar=z_v_bar_batch,
                    tau_vv=args.tau_vv,
                    tau_tt=args.tau_tt,
                )

                loss = args.w_vv * loss_vv + args.w_tt * loss_tt
            else:
                loss_vt, loss_tv, loss_lg = model.stage2_losses(
                    batch,
                    tau_vt=args.tau_vt,
                    tau_tv=args.tau_tv,
                    lambda_lg=args.w_lg,
                )
                # if batch had no valid samples, all zeros and we still step
                loss = args.w_vt * loss_vt + args.w_tv * loss_tv + loss_lg

            # grad accum
            loss_for_backward = loss / args.grad_accum_steps
            loss_for_backward.backward()

            # sanitize gradients before stepping
            for p in params:
                if p.grad is not None:
                    p.grad = torch.nan_to_num(p.grad, nan=0.0, posinf=1e4, neginf=-1e4)

            if proj_v_norm_start is None:
                proj_v_norm_start = model.proj_v.weight.norm().item()
                proj_t_norm_start = model.proj_t.weight.norm().item()

            if step_in_epoch % args.grad_accum_steps != 0:
                continue

            global_step += 1
            epoch_opt_steps += 1
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad()

            loss_val = loss.item()
            epoch_loss_sum += loss_val

            if args.stage == "s1":
                epoch_vv_sum += loss_vv.item()
                epoch_tt_sum += loss_tt.item()
            else:
                epoch_vt_sum += loss_vt.item()
                epoch_tv_sum += loss_tv.item()
                epoch_lg_sum += loss_lg.item()

            if step_in_epoch % args.log_every == 0:
                if args.stage == "s1":
                    log_info(
                        f"[S1][epoch {epoch} step {step_in_epoch}/{raw_steps_per_epoch}] "
                        f"loss={loss_val:.4f} vv={loss_vv.item():.4f} tt={loss_tt.item():.4f} "
                        f"| sim_vv_pos={sim_vv_pos:.3f} sim_vv_neg={sim_vv_neg:.3f} "
                        f"sim_tt_pos={sim_tt_pos:.3f}"
                    )
                    if use_wandb:
                        wandb.log(
                            {
                                "stage": 1,
                                "global_step": global_step,
                                "loss/total": loss_val,
                                "loss/vv": loss_vv.item(),
                                "loss/tt": loss_tt.item(),
                                "sim/vv_pos": sim_vv_pos,
                                "sim/vv_neg": sim_vv_neg,
                                "sim/tt_pos": sim_tt_pos,
                                "epoch": epoch,
                            },
                            step=global_step,
                        )
                else:
                    log_info(
                        f"[S2][epoch {epoch} step {step_in_epoch}/{raw_steps_per_epoch}] "
                        f"loss={loss_val:.6f} vt={loss_vt.item():.6f} "
                        f"tv={loss_tv.item():.6f} lg={loss_lg.item():.6f}"
                    )
                    if use_wandb:
                        wandb.log(
                            {
                                "stage": 2,
                                "global_step": global_step,
                                "loss/total": loss_val,
                                "loss/vt": loss_vt.item(),
                                "loss/tv": loss_tv.item(),
                                "loss/lg": loss_lg.item(),
                                "epoch": epoch,
                            },
                            step=global_step,
                        )

        if epoch_opt_steps == 0:
            log_info(f"[WARN] epoch {epoch}: no optimizer steps.")
            continue

        proj_v_norm_end = model.proj_v.weight.norm().item()
        proj_t_norm_end = model.proj_t.weight.norm().item()
        log_info(
            f"[DEBUG][epoch {epoch}] proj_v_norm: {proj_v_norm_start:.6f} → {proj_v_norm_end:.6f}; "
            f"proj_t_norm: {proj_t_norm_start:.6f} → {proj_t_norm_end:.6f}"
        )

        avg_loss = epoch_loss_sum / epoch_opt_steps
        elapsed = time.time() - start_time
        epoch_time = time.time() - epoch_start

        if args.stage == "s1":
            avg_vv = epoch_vv_sum / epoch_opt_steps
            avg_tt = epoch_tt_sum / epoch_opt_steps
            log_info(
                f"[S1][epoch {epoch}/{args.epochs}] "
                f"avg_loss={avg_loss:.4f} avg_vv={avg_vv:.4f} avg_tt={avg_tt:.4f} "
                f"(opt_steps={epoch_opt_steps}) | elapsed={elapsed:.1f}s epoch_time={epoch_time:.1f}s"
            )
            if use_wandb:
                wandb.log(
                    {
                        "epoch": epoch,
                        "epoch_loss/total": avg_loss,
                        "epoch_loss/vv": avg_vv,
                        "epoch_loss/tt": avg_tt,
                    },
                    step=global_step,
                )
        else:
            avg_vt = epoch_vt_sum / epoch_opt_steps
            avg_tv = epoch_tv_sum / epoch_opt_steps
            avg_lg = epoch_lg_sum / epoch_opt_steps
            log_info(
                f"[S2][epoch {epoch}/{args.epochs}] "
                f"avg_loss={avg_loss:.4f} avg_vt={avg_vt:.4f} avg_tv={avg_tv:.4f} "
                f"avg_lg={avg_lg:.4f} (opt_steps={epoch_opt_steps}) "
                f"| elapsed={elapsed:.1f}s epoch_time={epoch_time:.1f}s"
            )
            if use_wandb:
                wandb.log(
                    {
                        "epoch": epoch,
                        "epoch_loss/total": avg_loss,
                        "epoch_loss/vt": avg_vt,
                        "epoch_loss/tv": avg_tv,
                        "epoch_loss/lg": avg_lg,
                    },
                    step=global_step,
                )

        ckpt_dir = os.path.join(args.out, f"checkpoint-{args.stage}-epoch{epoch}")
        save_llava_and_tokenizer(model.llava, model.tokenizer, ckpt_dir)
        torch.save(
            {"proj_v": model.proj_v.state_dict(), "proj_t": model.proj_t.state_dict()},
            os.path.join(ckpt_dir, "shiftpp_projectors.pt"),
        )
        log_info(f"[INFO] Saved checkpoint to {ckpt_dir}")

    if use_wandb:
        wandb.finish()


if __name__ == "__main__":
    main()

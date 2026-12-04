#!/usr/bin/env python3
import argparse
import math
import os
import random
import time

import torch
import torch.distributed as dist
from torch.utils.data import DataLoader, DistributedSampler
from transformers import AutoProcessor, LlavaNextForConditionalGeneration

import train_infuse as core


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--model_path", required=True)
    p.add_argument("--data_path", required=True)
    p.add_argument("--output_dir", required=True)
    p.add_argument("--num_samples", type=int, default=2000)
    p.add_argument("--epochs", type=int, default=5)
    p.add_argument("--batch_size", type=int, default=1)
    p.add_argument("--grad_accum", type=int, default=8)
    p.add_argument("--lr", type=float, default=2e-5)
    p.add_argument("--last_n_llm_layers", type=int, default=4)
    p.add_argument("--lora_r", type=int, default=16)
    p.add_argument("--lora_alpha", type=int, default=32)
    p.add_argument("--lora_dropout", type=float, default=0.05)
    p.add_argument("--grad_clip", type=float, default=0.5)
    p.add_argument("--save_every", type=int, default=100)
    p.add_argument("--progress_every", type=int, default=10)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--dist_timeout_hours", type=float, default=12)
    return p.parse_args()


def train(args, model, processor, dataset, loader, sampler, rank, world, device):
    vision, _, _ = core.configure_trainable(model, args)
    model.to(device)
    model.config.use_cache = False

    if hasattr(model, "gradient_checkpointing_enable"):
        model.gradient_checkpointing_enable()
    if hasattr(model, "enable_input_require_grads"):
        model.enable_input_require_grads()

    params, optimizer, scheduler, total_steps = core.make_optimizer(
        model, loader, args
    )
    optimizer.zero_grad(set_to_none=True)

    global_step = 0
    run_start = time.time()
    effective_batch = args.batch_size * world * args.grad_accum

    core.p0(
        f"[SFT] Base-model initialization; no S1 checkpoint loaded. "
        f"Effective batch={effective_batch}; total optimizer steps={total_steps}",
        flush=True,
    )

    for epoch in range(args.epochs):
        sampler.set_epoch(epoch)
        model.train()
        vision.eval()
        epoch_start = time.time()
        epoch_loss = 0.0

        for batch_idx, batch in enumerate(loader):
            images = [item["image"] for item in batch]
            questions = [item["question"] for item in batch]
            chosen = [item["chosen"] for item in batch]

            # Image-conditioned supervised generation loss.
            loss = core.generation_loss(
                model, processor, images, questions, chosen, device
            )
            core.require_finite("SFT generation loss", loss)

            # Correctly scale a possibly incomplete final accumulation window.
            window_start = (batch_idx // args.grad_accum) * args.grad_accum
            window_size = min(args.grad_accum, len(loader) - window_start)
            (loss / window_size).backward()

            loss_value = float(loss.detach().item())
            epoch_loss += loss_value

            do_step = (
                (batch_idx + 1) % args.grad_accum == 0
                or batch_idx + 1 == len(loader)
            )

            if do_step:
                core.check_grads(model)
                core.sync_gradients_fp32(model)
                core.check_grads(model)

                grad_norm = torch.nn.utils.clip_grad_norm_(
                    params,
                    max_norm=args.grad_clip,
                    error_if_nonfinite=True,
                )
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                global_step += 1

            if (
                (batch_idx + 1) % args.progress_every == 0
                or batch_idx + 1 == len(loader)
            ):
                mean_loss = core.mean_scalar(loss_value, device)
                elapsed = time.time() - run_start
                eta_hours = (
                    elapsed / max(global_step, 1)
                    * max(total_steps - global_step, 0)
                    / 3600
                )
                grad_text = (
                    f"{float(grad_norm):.4f}" if do_step else "accumulating"
                )
                core.p0(
                    f"[SFT] epoch={epoch+1}/{args.epochs} "
                    f"batch={batch_idx+1}/{len(loader)} "
                    f"step={global_step}/{total_steps} "
                    f"loss={mean_loss:.5f} grad={grad_text} "
                    f"epoch_elapsed={(time.time()-epoch_start)/60:.1f}m "
                    f"run_ETA={eta_hours:.2f}h",
                    flush=True,
                )

            if (
                do_step
                and args.save_every > 0
                and global_step % args.save_every == 0
            ):
                core.save_checkpoint(
                    model, processor, optimizer, scheduler,
                    os.path.join(args.output_dir, f"step-{global_step}"),
                    "sft", epoch + 1, global_step, args,
                )
                core.barrier()

        core.save_checkpoint(
            model, processor, optimizer, scheduler,
            os.path.join(args.output_dir, f"epoch-{epoch+1}"),
            "sft", epoch + 1, global_step, args,
        )
        core.barrier()

        avg_epoch_loss = core.mean_scalar(epoch_loss / len(loader), device)
        core.p0(
            f"[SFT] finished epoch {epoch+1}/{args.epochs}; "
            f"mean_loss={avg_epoch_loss:.5f}; "
            f"time={(time.time()-epoch_start)/60:.1f}m",
            flush=True,
        )

    core.save_checkpoint(
        model, processor, optimizer, scheduler, args.output_dir,
        "sft", args.epochs, global_step, args,
    )
    core.barrier()
    core.p0(f"[SFT] COMPLETE. Checkpoint: {args.output_dir}", flush=True)


def main():
    args = parse_args()
    if args.grad_accum < 1 or args.batch_size < 1:
        raise ValueError("batch_size and grad_accum must be positive")

    rank, world, device = core.init_dist(args.dist_timeout_hours)
    random.seed(args.seed + rank)
    torch.manual_seed(args.seed + rank)
    torch.cuda.manual_seed_all(args.seed + rank)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.set_float32_matmul_precision("high")

    # Use the eager attention backend used by the existing INFUSE trainer.
    torch.backends.cuda.enable_cudnn_sdp(False)
    torch.backends.cuda.enable_flash_sdp(False)
    torch.backends.cuda.enable_mem_efficient_sdp(False)
    torch.backends.cuda.enable_math_sdp(True)

    os.makedirs(args.output_dir, exist_ok=True)
    dataset = core.RLHFVDataset(
        args.data_path, args.num_samples, args.seed
    )
    sampler = DistributedSampler(
        dataset, num_replicas=world, rank=rank,
        shuffle=True, seed=args.seed, drop_last=False,
    )
    loader = DataLoader(
        dataset, batch_size=args.batch_size, sampler=sampler,
        num_workers=0, collate_fn=core.collate_keep_pil,
        pin_memory=True,
    )

    processor = AutoProcessor.from_pretrained(
        args.model_path, trust_remote_code=True
    )
    if hasattr(processor, "tokenizer"):
        processor.tokenizer.padding_side = "right"

    model = LlavaNextForConditionalGeneration.from_pretrained(
        args.model_path,
        torch_dtype=torch.bfloat16,
        low_cpu_mem_usage=True,
        attn_implementation="eager",
    )

    try:
        train(args, model, processor, dataset, loader, sampler,
              rank, world, device)
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    main()

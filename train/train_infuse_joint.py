#!/usr/bin/env python3
"""Joint S1+S2 control for INFUSE, using helpers from train_infuse.py.

Starts from the pretrained base model (never an S1 checkpoint) and optimizes
the S1 stabilization losses and S2 cross-modal alignment losses together.
"""
import argparse
import gc
import os
import random
import time
from copy import deepcopy
from datetime import timedelta

import torch
import torch.distributed as dist
from torch.utils.data import DataLoader, DistributedSampler
from transformers import AutoProcessor, LlavaNextForConditionalGeneration

import train_infuse as core


def args_parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model_path", required=True)
    p.add_argument("--data_path", required=True)
    p.add_argument("--output_dir", required=True)
    p.add_argument("--num_samples", type=int, default=2000)
    p.add_argument("--epochs", type=int, default=5)
    p.add_argument("--batch_size", type=int, default=2, help="per GPU")
    p.add_argument("--grad_accum", type=int, default=4)
    p.add_argument("--lr", type=float, default=2e-5)
    p.add_argument("--tau", type=float, default=0.07)
    p.add_argument("--text_max_length", type=int, default=512)
    p.add_argument("--last_n_llm_layers", type=int, default=4)
    p.add_argument("--lora_r", type=int, default=16)
    p.add_argument("--lora_alpha", type=int, default=32)
    p.add_argument("--lora_dropout", type=float, default=0.05)
    p.add_argument("--k_masks", type=int, default=100)
    p.add_argument("--mask_ratio", type=float, default=0.97)
    p.add_argument("--mask_grid", type=int, default=16)
    p.add_argument("--mask_microbatch", type=int, default=4)
    p.add_argument("--s1_vv_weight", type=float, default=0.05)
    p.add_argument("--s1_tt_weight", type=float, default=0.10)
    p.add_argument("--s1_base_preserve_weight", type=float, default=0.10)
    p.add_argument("--s2_vt_weight", type=float, default=0.10)
    p.add_argument("--s2_tv_weight", type=float, default=0.10)
    p.add_argument("--grad_clip", type=float, default=0.5)
    p.add_argument("--save_every", type=int, default=100)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--dist_timeout_hours", type=float, default=12.0)
    return p.parse_args()


def rank0():
    return not dist.is_initialized() or dist.get_rank() == 0


def log(*args, **kwargs):
    if rank0():
        print(*args, **kwargs)


def barrier():
    if dist.is_initialized():
        dist.barrier()


def init_dist(timeout_hours):
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    world = int(os.environ.get("WORLD_SIZE", "1"))
    if torch.cuda.is_available():
        torch.cuda.set_device(local_rank)
        device = torch.device(f"cuda:{local_rank}")
    else:
        device = torch.device("cpu")
    if world > 1:
        dist.init_process_group(
            "nccl" if device.type == "cuda" else "gloo",
            timeout=timedelta(hours=timeout_hours),
        )
    return rank, world, device


def main():
    args = args_parser()
    if args.num_samples <= 0 or args.epochs <= 0:
        raise ValueError("num_samples and epochs must be positive")
    if args.grad_accum <= 0 or args.batch_size <= 0:
        raise ValueError("batch_size and grad_accum must be positive")

    rank, world, device = init_dist(args.dist_timeout_hours)
    random.seed(args.seed + rank)
    torch.manual_seed(args.seed + rank)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed + rank)
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.set_float32_matmul_precision("high")
        # Avoid the fused attention backward path implicated in prior NaNs.
        for name in ("enable_cudnn_sdp", "enable_flash_sdp", "enable_mem_efficient_sdp"):
            fn = getattr(torch.backends.cuda, name, None)
            if fn:
                fn(False)
        fn = getattr(torch.backends.cuda, "enable_math_sdp", None)
        if fn:
            fn(True)

    os.makedirs(args.output_dir, exist_ok=True)
    log(f"Joint S1+S2 control; base initialization; ranks={world}; device={device}")
    log(f"Samples={args.num_samples} epochs={args.epochs} lr={args.lr:g}")

    dataset = core.RLHFVDataset(args.data_path, args.num_samples, args.seed)
    sampler = DistributedSampler(
        dataset, num_replicas=world, rank=rank, shuffle=True,
        seed=args.seed, drop_last=False,
    )
    loader = DataLoader(
        dataset, batch_size=args.batch_size, sampler=sampler,
        num_workers=0, collate_fn=core.collate_keep_pil, pin_memory=True,
    )

    processor = AutoProcessor.from_pretrained(args.model_path, trust_remote_code=True)
    processor.tokenizer.padding_side = "right"
    model = LlavaNextForConditionalGeneration.from_pretrained(
        args.model_path,
        torch_dtype=torch.bfloat16,
        low_cpu_mem_usage=True,
        attn_implementation="eager",
    )

    # Build all frozen/base anchors BEFORE introducing trainable parameters.
    # s1_anchors.pt is cached in output_dir and can be reused on resume.
    anchors = core.prepare_s1_anchors(args, model, processor, dataset, device)
    vision, projector, language_model = core.configure_trainable(model, args)
    model.to(device)
    model.config.use_cache = False
    if hasattr(model, "gradient_checkpointing_enable"):
        model.gradient_checkpointing_enable()
    if hasattr(model, "enable_input_require_grads"):
        model.enable_input_require_grads()
    for name, param in model.named_parameters():
        if param.requires_grad and param.dtype != torch.float32:
            raise RuntimeError(f"Trainable parameter {name} is {param.dtype}, expected FP32")

    # Frozen copies: untouched base for drift preservation; epoch-start weights
    # for the lagged V->V negative. The trained model still starts from base.
    base_projector = deepcopy(projector).to(device).eval()
    prev_projector = deepcopy(projector).to(device).eval()
    for frozen in (base_projector, prev_projector):
        for param in frozen.parameters():
            param.requires_grad_(False)

    params, optimizer, scheduler, total_steps = core.make_optimizer(model, loader, args)
    optimizer.zero_grad(set_to_none=True)
    global_step = 0
    start_time = time.time()

    for epoch in range(args.epochs):
        sampler.set_epoch(epoch)
        prev_projector.load_state_dict(projector.state_dict())
        model.train()
        vision.eval()
        log(f"\n===== JOINT EPOCH {epoch + 1}/{args.epochs} =====")

        for batch_idx, batch in enumerate(loader):
            ids = torch.tensor([x["sample_id"] for x in batch], dtype=torch.long)
            images = [x["image"] for x in batch]
            questions = [x["question"] for x in batch]
            chosen = [x["chosen"] for x in batch]

            # S1 V->V anchor/repulsion and base-projector drift guard.
            pixels = core.move_batch(core.image_inputs(processor, images), device)
            hidden = core.vision_hidden(vision, pixels["pixel_values"], device)
            current_v = core.projected_visual_vector(projector, hidden)
            with torch.no_grad():
                prev_v = core.projected_visual_vector(prev_projector, hidden)
                base_v = core.projected_visual_vector(base_projector, hidden)
            stable_v = anchors["visual"][ids].to(device)
            loss_vv = core.vv_loss(current_v, stable_v, prev_v, args.tau)
            loss_base = core.base_preserve_loss(current_v, base_v)
            s1_visual = (
                args.s1_vv_weight * loss_vv.float()
                + args.s1_base_preserve_weight * loss_base.float()
            )
            (s1_visual / args.grad_accum).backward()
            del pixels, hidden, current_v, prev_v, base_v, stable_v, s1_visual

            # S1 T->T and S2 image/text alignment both use the truthful chosen
            # response. Their gradients accumulate on the same base model.
            current_t = core.text_rep(
                language_model, processor, chosen, device, args.text_max_length
            )
            truth_t = anchors["truth"][ids].to(device)
            rejected_t = anchors["rejected"][ids].to(device)
            loss_tt = core.tt_loss(current_t, truth_t, rejected_t, args.tau)
            s1_text = args.s1_tt_weight * loss_tt.float()
            (s1_text / args.grad_accum).backward()
            del current_t, truth_t, rejected_t, s1_text

            visual_rep = core.multimodal_rep(model, processor, images, questions, device)
            chosen_rep = core.text_rep(
                language_model, processor, chosen, device, args.text_max_length
            )
            loss_vt, loss_tv = core.bidirectional_infonce(visual_rep, chosen_rep, args.tau)
            s2_align = args.s2_vt_weight * loss_vt.float() + args.s2_tv_weight * loss_tv.float()
            (s2_align / args.grad_accum).backward()
            del visual_rep, chosen_rep, s2_align

            # Both sequential stages preserve chosen-answer generation. It is
            # one shared CE term in joint training, with the mean stage weight
            # to avoid counting the same objective twice.
            loss_g = core.generation_loss(model, processor, images, questions, chosen, device)
            gen_weight = 1.0  # mean(1.0, 1.0), matching the default stage weights
            (gen_weight * loss_g.float() / args.grad_accum).backward()

            should_step = ((batch_idx + 1) % args.grad_accum == 0 or batch_idx + 1 == len(loader))
            if should_step:
                core.check_grads(model)
                core.sync_gradients_fp32(model)
                core.check_grads(model)
                grad_norm = torch.nn.utils.clip_grad_norm_(
                    params, args.grad_clip, error_if_nonfinite=True
                )
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                global_step += 1
                elapsed = time.time() - start_time
                eta_h = elapsed / global_step * (total_steps - global_step) / 3600
                log(
                    f"[JOINT] epoch={epoch+1}/{args.epochs} step={global_step}/{total_steps} "
                    f"Lvv={loss_vv.item():.4f} Ltt={loss_tt.item():.4f} "
                    f"Lvt={loss_vt.item():.4f} Ltv={loss_tv.item():.4f} "
                    f"Lg={loss_g.item():.4f} grad={float(grad_norm):.4f} ETA={eta_h:.2f}h",
                    flush=True,
                )
                if args.save_every > 0 and global_step % args.save_every == 0:
                    core.save_checkpoint(
                        model, processor, optimizer, scheduler,
                        os.path.join(args.output_dir, f"step-{global_step}"),
                        "joint_s1_s2", epoch + 1, global_step, args,
                    )
                    barrier()
            del loss_vv, loss_base, loss_tt, loss_vt, loss_tv, loss_g

        core.save_checkpoint(
            model, processor, optimizer, scheduler,
            os.path.join(args.output_dir, f"epoch-{epoch+1}"),
            "joint_s1_s2", epoch + 1, global_step, args,
        )
        barrier()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        gc.collect()

    core.save_checkpoint(
        model, processor, optimizer, scheduler, args.output_dir,
        "joint_s1_s2", args.epochs, global_step, args,
    )
    barrier()
    log(f"JOINT S1+S2 COMPLETE: {args.output_dir}")
    if dist.is_initialized():
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
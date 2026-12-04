#!/usr/bin/env python3
"""Train Comment 1 experiments for LLaVA-NeXT.

Modes:
  s1      INFUSE Stage 1: L_VV + L_TT, initialized from the base model.
  control DPO preference control on the same chosen/rejected RLHF-V examples.

Requires train_infuse.py in the same directory.
"""

import argparse
import json
import os
import random
from datetime import timedelta

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler
from transformers import AutoProcessor, LlavaNextForConditionalGeneration

import train_infuse as core


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=["s1", "control"], required=True)
    p.add_argument("--model_path", required=True)
    p.add_argument("--data_path", required=True)
    p.add_argument("--output_dir", required=True)
    p.add_argument("--num_samples", type=int, default=2000)
    p.add_argument("--epochs", type=int, default=5)
    p.add_argument("--batch_size", type=int, default=2, help="Per GPU")
    p.add_argument("--grad_accum", type=int, default=4)
    p.add_argument("--lr", type=float, default=2e-5)
    p.add_argument("--tau", type=float, default=0.07)
    p.add_argument("--dpo_beta", type=float, default=0.1)
    p.add_argument("--text_max_length", type=int, default=512)
    p.add_argument("--generation_max_new_tokens", type=int, default=48)
    p.add_argument("--last_n_llm_layers", type=int, default=4)
    p.add_argument("--lora_r", type=int, default=16)
    p.add_argument("--lora_alpha", type=int, default=32)
    p.add_argument("--lora_dropout", type=float, default=0.05)
    p.add_argument("--k_masks", type=int, default=100)
    p.add_argument("--mask_ratio", type=float, default=0.97)
    p.add_argument("--mask_grid", type=int, default=16)
    p.add_argument("--mask_microbatch", type=int, default=4)
    p.add_argument("--grad_clip", type=float, default=0.5)
    p.add_argument("--save_every", type=int, default=100)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--dist_timeout_hours", type=float, default=12)
    return p.parse_args()


def dist_setup(timeout_hours):
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    rank = int(os.environ.get("RANK", 0))
    world = int(os.environ.get("WORLD_SIZE", 1))

    torch.cuda.set_device(local_rank)
    device = torch.device(f"cuda:{local_rank}")

    if world > 1:
        dist.init_process_group(
            "nccl",
            timeout=timedelta(hours=float(timeout_hours)),
        )

    return rank, world, device


def main_process():
    return not dist.is_initialized() or dist.get_rank() == 0


def barrier():
    if dist.is_initialized():
        dist.barrier()


def generate_current_left_padding(
    model, processor, images, questions, device, max_new_tokens
):
    """Use left padding only while generating batched decoder-only outputs."""
    tokenizer = processor.tokenizer
    old_padding_side = tokenizer.padding_side
    tokenizer.padding_side = "left"

    try:
        return core.generate_current(
            model,
            processor,
            images,
            questions,
            device,
            max_new_tokens,
        )
    finally:
        tokenizer.padding_side = old_padding_side


def optimizer_step(model, params, optimizer, scheduler, args):
    core.check_grads(model)
    core.sync_gradients_fp32(model)
    core.check_grads(model)

    torch.nn.utils.clip_grad_norm_(
        params,
        max_norm=args.grad_clip,
        error_if_nonfinite=True,
    )

    optimizer.step()
    scheduler.step()
    optimizer.zero_grad(set_to_none=True)


def save_epoch(model, processor, optimizer, scheduler, args, epoch, step):
    core.save_checkpoint(
        model,
        processor,
        optimizer,
        scheduler,
        os.path.join(args.output_dir, f"epoch-{epoch}"),
        args.mode,
        epoch,
        step,
        args,
    )
    barrier()




def standard_tt_contrastive_loss(current_t, chosen, rejected, tau):
    # Paired InfoNCE: choose the grounded caption over the rejected caption.
    F = torch.nn.functional
    current_t = F.normalize(current_t.float(), dim=-1)
    chosen = F.normalize(chosen.float(), dim=-1)
    rejected = F.normalize(rejected.float(), dim=-1)
    positive = (current_t * chosen).sum(dim=-1)
    negative = (current_t * rejected).sum(dim=-1)
    logits = torch.stack((positive, negative), dim=-1) / tau
    labels = torch.zeros(logits.shape[0], dtype=torch.long, device=logits.device)
    return F.cross_entropy(logits, labels)

def train_s1(args, model, processor, dataset, loader, sampler, device, world):
    # Build/load anchors using the untouched base model.
    anchors = core.prepare_s1_anchors(
        args, model, processor, dataset, device
    )

    vision, projector, language_model = core.configure_trainable(model, args)
    model.to(device)
    model.config.use_cache = False

    if hasattr(model, "gradient_checkpointing_enable"):
        model.gradient_checkpointing_enable()
    if hasattr(model, "enable_input_require_grads"):
        model.enable_input_require_grads()

    params, optimizer, scheduler, total_steps = core.make_optimizer(
        model, loader, args
    )

    previous_projector = (
        __import__("copy").deepcopy(projector).to(device).eval()
    )
    for parameter in previous_projector.parameters():
        parameter.requires_grad_(False)

    optimizer.zero_grad(set_to_none=True)
    step = 0

    for epoch in range(args.epochs):
        sampler.set_epoch(epoch)
        model.train()
        vision.eval()
        running = 0.0

        for batch_index, batch in enumerate(loader):
            ids = torch.tensor(
                [item["sample_id"] for item in batch],
                dtype=torch.long,
            )
            images = [item["image"] for item in batch]
            questions = [item["question"] for item in batch]

            image_inputs = core.move_batch(
                core.image_inputs(processor, images),
                device,
            )
            hidden = core.vision_hidden(
                vision,
                image_inputs["pixel_values"],
                device,
            )

            current_v = core.projected_visual_vector(projector, hidden)

            with torch.no_grad():
                previous_v = core.projected_visual_vector(
                    previous_projector, hidden
                )

            visual_anchor = anchors["visual"][ids].to(device)
            loss_vv = core.vv_loss(
                current_v,
                visual_anchor,
                previous_v,
                args.tau,
            )

            # The image and question condition generation. The generated
            # response text is then used to compute the T-T representation.
            generated_text = generate_current_left_padding(
                model,
                processor,
                images,
                questions,
                device,
                args.generation_max_new_tokens,
            )

            current_t = core.text_rep(
                language_model,
                processor,
                generated_text,
                device,
                args.text_max_length,
            )

            truth = anchors["truth"][ids].to(device)
            rejected = anchors["rejected"][ids].to(device)
            loss_tt = standard_tt_contrastive_loss(current_t, truth, rejected, args.tau)

            loss = loss_vv.float() + loss_tt.float()
            core.require_finite("S1 loss", loss)
            (loss / args.grad_accum).backward()
            running += float(loss.detach())

            do_step = (
                (batch_index + 1) % args.grad_accum == 0
                or batch_index + 1 == len(loader)
            )

            if do_step:
                optimizer_step(
                    model, params, optimizer, scheduler, args
                )
                step += 1

                # Use the immediately preceding projector state as the
                # V-V negative for the next update.
                previous_projector.load_state_dict(
                    projector.state_dict()
                )

                if main_process():
                    mean_loss = running / (batch_index + 1)
                    print(
                        f"[S1] epoch={epoch + 1}/{args.epochs} "
                        f"step={step}/{total_steps} "
                        f"mean_loss={mean_loss:.5f}",
                        flush=True,
                    )

                if args.save_every > 0 and step % args.save_every == 0:
                    core.save_checkpoint(
                        model,
                        processor,
                        optimizer,
                        scheduler,
                        os.path.join(args.output_dir, f"step-{step}"),
                        "s1",
                        epoch + 1,
                        step,
                        args,
                    )
                    barrier()

        save_epoch(
            model, processor, optimizer, scheduler, args, epoch + 1, step
        )

    core.save_checkpoint(
        model,
        processor,
        optimizer,
        scheduler,
        args.output_dir,
        "s1",
        args.epochs,
        step,
        args,
    )
    barrier()


def response_logprob(model, processor, image, question, answer, device):
    """Sum log probabilities of answer tokens for one image-question pair."""
    full_inputs = core.move_batch(
        core.multimodal_inputs(
            processor, [image], [question], [answer]
        ),
        device,
    )
    prompt_inputs = core.move_batch(
        core.multimodal_inputs(processor, [image], [question]),
        device,
    )

    labels = full_inputs["input_ids"].clone()
    pad_id = processor.tokenizer.pad_token_id
    if pad_id is not None:
        labels[labels == pad_id] = -100

    prompt_length = int(prompt_inputs["attention_mask"][0].sum().item())
    labels[:, :prompt_length] = -100

    response_tokens = int((labels[:, 1:] != -100).sum().item())
    if response_tokens <= 0:
        raise ValueError("No response tokens remain after prompt masking")

    outputs = model(
        **full_inputs,
        labels=labels,
        return_dict=True,
        use_cache=False,
    )

    # HF causal-LM loss is averaged over non-ignored target tokens.
    return -outputs.loss.float() * response_tokens


def train_preference_control(
    args, model, processor, dataset, loader, sampler, device, world
):
    # Frozen reference model from the same base checkpoint.
    reference = LlavaNextForConditionalGeneration.from_pretrained(
        args.model_path,
        torch_dtype=torch.bfloat16,
        low_cpu_mem_usage=True,
        attn_implementation="eager",
    ).to(device).eval()

    for parameter in reference.parameters():
        parameter.requires_grad_(False)

    core.configure_trainable(model, args)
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
    step = 0

    for epoch in range(args.epochs):
        sampler.set_epoch(epoch)
        model.train()
        total_loss = 0.0

        for batch_index, batch in enumerate(loader):
            example_losses = []

            for item in batch:
                image = item["image"]
                question = item["question"]
                chosen = item["chosen"]
                rejected = item["rejected"]

                policy_chosen = response_logprob(
                    model, processor, image, question, chosen, device
                )
                policy_rejected = response_logprob(
                    model, processor, image, question, rejected, device
                )

                with torch.no_grad():
                    reference_chosen = response_logprob(
                        reference, processor, image, question, chosen, device
                    )
                    reference_rejected = response_logprob(
                        reference, processor, image, question, rejected, device
                    )

                margin = (
                    policy_chosen - policy_rejected
                    - reference_chosen + reference_rejected
                )
                example_losses.append(
                    -F.logsigmoid(args.dpo_beta * margin)
                )

            loss = torch.stack(example_losses).mean()
            core.require_finite("DPO control loss", loss)
            (loss / args.grad_accum).backward()
            total_loss += float(loss.detach())

            do_step = (
                (batch_index + 1) % args.grad_accum == 0
                or batch_index + 1 == len(loader)
            )

            if do_step:
                optimizer_step(
                    model, params, optimizer, scheduler, args
                )
                step += 1

                if main_process():
                    mean_loss = total_loss / (batch_index + 1)
                    print(
                        f"[DPO-control] epoch={epoch + 1}/{args.epochs} "
                        f"step={step}/{total_steps} "
                        f"mean_loss={mean_loss:.5f}",
                        flush=True,
                    )

                if args.save_every > 0 and step % args.save_every == 0:
                    core.save_checkpoint(
                        model,
                        processor,
                        optimizer,
                        scheduler,
                        os.path.join(args.output_dir, f"step-{step}"),
                        "control",
                        epoch + 1,
                        step,
                        args,
                    )
                    barrier()

        save_epoch(
            model, processor, optimizer, scheduler, args, epoch + 1, step
        )

    core.save_checkpoint(
        model,
        processor,
        optimizer,
        scheduler,
        args.output_dir,
        "control",
        args.epochs,
        step,
        args,
    )
    barrier()


def main():
    args = parse_args()
    args.stage = "s1" if args.mode == "s1" else "control"

    rank, world, device = dist_setup(args.dist_timeout_hours)

    random.seed(args.seed + rank)
    torch.manual_seed(args.seed + rank)
    torch.cuda.manual_seed_all(args.seed + rank)
    torch.backends.cuda.matmul.allow_tf32 = True

    if hasattr(torch.backends.cuda, "enable_cudnn_sdp"):
        torch.backends.cuda.enable_cudnn_sdp(False)
    if hasattr(torch.backends.cuda, "enable_flash_sdp"):
        torch.backends.cuda.enable_flash_sdp(False)
    if hasattr(torch.backends.cuda, "enable_mem_efficient_sdp"):
        torch.backends.cuda.enable_mem_efficient_sdp(False)
    if hasattr(torch.backends.cuda, "enable_math_sdp"):
        torch.backends.cuda.enable_math_sdp(True)

    os.makedirs(args.output_dir, exist_ok=True)

    dataset = core.RLHFVDataset(
        args.data_path,
        args.num_samples,
        args.seed,
    )

    if main_process():
        if "source_row_id" in dataset.df.columns:
            selected_ids = dataset.df["source_row_id"].astype(str).tolist()
        else:
            selected_ids = dataset.df["original_index"].astype(str).tolist()

        with open(
            os.path.join(args.output_dir, "selected_ids.json"), "w"
        ) as f:
            json.dump(selected_ids, f, indent=2)

    barrier()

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
        collate_fn=core.collate_keep_pil,
        pin_memory=True,
    )

    processor = AutoProcessor.from_pretrained(
        args.model_path,
        trust_remote_code=True,
    )
    if hasattr(processor, "tokenizer"):
        # Text feature extraction uses right padding. Generation temporarily
        # switches to left padding in generate_current_left_padding().
        processor.tokenizer.padding_side = "right"

    model = LlavaNextForConditionalGeneration.from_pretrained(
        args.model_path,
        torch_dtype=torch.bfloat16,
        low_cpu_mem_usage=True,
        attn_implementation="eager",
    )

    try:
        if args.mode == "s1":
            train_s1(
                args, model, processor, dataset, loader, sampler, device, world
            )
        else:
            train_preference_control(
                args, model, processor, dataset, loader, sampler, device, world
            )
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
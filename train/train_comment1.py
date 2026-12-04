#!/usr/bin/env python3
"""Memory-conscious, image-conditioned DPO control for Comment 1.

Place beside train_infuse.py. Only one LLaVA model is loaded. Frozen-base
reference scores are cached once. During policy training, chosen/rejected scores
are first measured without gradients, then each caption is backpropagated alone
to limit peak activation and logits memory.

This is a DPO preference control, not a literal Stage-1 loss ablation. The
current Stage-1 implementation contains V-V and T-T losses but no separate
caption-generation loss to retain when both stability losses are disabled.
"""

import argparse
import copy
import json
import os
import random
import time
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
    p.add_argument("--model_path", required=True)
    p.add_argument("--data_path", required=True)
    p.add_argument("--output_dir", required=True)
    p.add_argument("--num_samples", type=int, default=2000)
    p.add_argument("--epochs", type=int, default=5)
    p.add_argument("--batch_size", type=int, default=1,
                   help="Use 1 for the 31-GB GPUs; chosen/rejected are handled separately")
    p.add_argument("--grad_accum", type=int, default=8)
    p.add_argument("--lr", type=float, default=2e-5)
    p.add_argument("--dpo_beta", type=float, default=0.1)
    p.add_argument("--last_n_llm_layers", type=int, default=4)
    p.add_argument("--lora_r", type=int, default=16)
    p.add_argument("--lora_alpha", type=int, default=32)
    p.add_argument("--lora_dropout", type=float, default=0.05)
    p.add_argument("--grad_clip", type=float, default=0.5)
    p.add_argument("--save_every", type=int, default=100)
    p.add_argument("--progress_every", type=int, default=1)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--dist_timeout_hours", type=float, default=12)
    return p.parse_args()


def setup_distributed(timeout_hours):
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    rank = int(os.environ.get("RANK", 0))
    world = int(os.environ.get("WORLD_SIZE", 1))
    torch.cuda.set_device(local_rank)
    device = torch.device(f"cuda:{local_rank}")
    if world > 1:
        dist.init_process_group(
            backend="nccl",
            timeout=timedelta(hours=float(timeout_hours)),
            device_id=device,
        )
    return rank, world, device


def is_main():
    return not dist.is_initialized() or dist.get_rank() == 0


def barrier():
    if dist.is_initialized():
        dist.barrier()


def lora_layers(model):
    result = [
        m for m in model.modules()
        if hasattr(m, "lora_A") and hasattr(m, "lora_B")
    ]
    if not result:
        raise RuntimeError("No LoRA modules were injected")
    return result


def pair_logprobs_no_grad(model, processor, image, question,
                          chosen, rejected, device):
    """Current policy chosen/rejected log-probabilities; no backward graph."""
    images = [image, image]
    questions = [question, question]
    answers = [chosen, rejected]
    full = core.move_batch(
        core.multimodal_inputs(processor, images, questions, answers), device
    )
    prompt = core.move_batch(
        core.multimodal_inputs(processor, images, questions), device
    )
    labels = full["input_ids"].clone()
    pad_id = processor.tokenizer.pad_token_id
    if pad_id is not None:
        labels[labels == pad_id] = -100
    for i, n in enumerate(prompt["attention_mask"].sum(dim=1).tolist()):
        labels[i, :int(n)] = -100

    out = model(**full, use_cache=False, return_dict=True)
    logits = out.logits[:, :-1, :]
    targets = labels[:, 1:]
    valid = targets.ne(-100)
    if not bool(valid.any(dim=1).all()):
        raise ValueError("Chosen/rejected caption has no response tokens")
    safe = targets.masked_fill(~valid, 0)
    target_logits = logits.gather(-1, safe.unsqueeze(-1)).squeeze(-1).float()
    log_z = torch.logsumexp(logits.float(), dim=-1)
    return ((target_logits - log_z) * valid).sum(dim=1)


def one_caption_logprob(model, processor, image, question, answer, device):
    """Differentiable summed response log-probability for one caption only."""
    full = core.move_batch(
        core.multimodal_inputs(processor, [image], [question], [answer]), device
    )
    prompt = core.move_batch(
        core.multimodal_inputs(processor, [image], [question]), device
    )
    labels = full["input_ids"].clone()
    pad_id = processor.tokenizer.pad_token_id
    if pad_id is not None:
        labels[labels == pad_id] = -100
    prompt_len = int(prompt["attention_mask"][0].sum().item())
    labels[:, :prompt_len] = -100
    n_response = int((labels[:, 1:] != -100).sum().item())
    if n_response <= 0:
        raise ValueError("Caption has no response tokens after prompt masking")

    out = model(**full, labels=labels, use_cache=False, return_dict=True)
    # One sequence at a time: HF's mean token CE times response-token count is
    # the summed response log-probability, without keeping a pair graph alive.
    return -out.loss.float() * n_response


class FrozenReferenceContext:
    """Temporarily replace policy projector and zero LoRA B matrices."""
    def __init__(self, model, policy_projector, reference_projector, adapters):
        self.model = model
        self.policy_projector = policy_projector
        self.reference_projector = reference_projector
        self.adapters = adapters

    def __enter__(self):
        self.was_training = self.model.training
        self.saved_b = [m.lora_B.weight.detach().clone() for m in self.adapters]
        with torch.no_grad():
            for m in self.adapters:
                m.lora_B.weight.zero_()
        _, self.set_projector = core.get_projector_and_setter(self.model)
        self.set_projector(self.reference_projector)
        self.model.eval()
        return self

    def __exit__(self, exc_type, exc, tb):
        self.set_projector(self.policy_projector)
        with torch.no_grad():
            for module, saved in zip(self.adapters, self.saved_b):
                module.lora_B.weight.copy_(saved)
        self.model.train(self.was_training)
        return False


def cache_reference_scores(args, model, processor, dataset, loader, sampler,
                           rank, device, policy_projector, ref_projector,
                           adapters):
    """Cache exact base-policy scores once; print progress for every rank."""
    path = os.path.join(args.output_dir, f"ref_scores_rank{rank}.pt")
    meta = {
        "model_path": os.path.abspath(args.model_path),
        "data_path": os.path.abspath(args.data_path),
        "num_samples": len(dataset),
        "seed": args.seed,
    }
    if os.path.isfile(path):
        cache = torch.load(path, map_location="cpu", weights_only=False)
        if cache.get("meta") == meta:
            print(f"[REF-cache] rank={rank} loaded saved scores: {path}", flush=True)
            return {int(k): v for k, v in cache["scores"].items()}

    sampler.set_epoch(0)
    total = len(sampler)
    done = 0
    started = time.time()
    results = {}
    print(f"[REF-cache] rank={rank} starting: 0/{total}", flush=True)

    context = FrozenReferenceContext(
        model, policy_projector, ref_projector, adapters
    )
    with context:
        with torch.inference_mode():
            for batch in loader:
                for item in batch:
                    scores = pair_logprobs_no_grad(
                        model, processor, item["image"], item["question"],
                        item["chosen"], item["rejected"], device,
                    )
                    results[int(item["sample_id"])] = scores.float().cpu()
                    done += 1
                    if done % 25 == 0 or done == total:
                        elapsed = time.time() - started
                        rate = done / max(elapsed, 1e-6)
                        eta = (total - done) / max(rate, 1e-6)
                        print(
                            f"[REF-cache] rank={rank} {done}/{total} "
                            f"elapsed={elapsed/60:.1f}m ETA={eta/60:.1f}m",
                            flush=True,
                        )

    torch.save({"meta": meta, "scores": results}, path)
    print(f"[REF-cache] rank={rank} saved: {path}", flush=True)
    return results


def optimizer_step(model, params, optimizer, scheduler, args):
    core.check_grads(model)
    core.sync_gradients_fp32(model)
    core.check_grads(model)
    torch.nn.utils.clip_grad_norm_(
        params, args.grad_clip, error_if_nonfinite=True
    )
    optimizer.step()
    scheduler.step()
    optimizer.zero_grad(set_to_none=True)


def train(args, model, processor, dataset, loader, sampler, rank, world, device):
    base_projector, _ = core.get_projector_and_setter(model)
    ref_projector = copy.deepcopy(base_projector).to(device).eval()
    for p in ref_projector.parameters():
        p.requires_grad_(False)

    vision, policy_projector, _ = core.configure_trainable(model, args)
    model.to(device)
    model.config.use_cache = False
    if hasattr(model, "gradient_checkpointing_enable"):
        model.gradient_checkpointing_enable()
    if hasattr(model, "enable_input_require_grads"):
        model.enable_input_require_grads()
    vision.eval()
    adapters = lora_layers(model)

    ref_scores = cache_reference_scores(
        args, model, processor, dataset, loader, sampler, rank, device,
        policy_projector, ref_projector, adapters,
    )
    barrier()

    params, optimizer, scheduler, total_steps = core.make_optimizer(
        model, loader, args
    )

    resume_path = os.path.join(
        args.output_dir, "epoch-1", "infuse_trainable.pt"
    )
    if not os.path.isfile(resume_path):
        raise FileNotFoundError(f"Resume checkpoint not found: {resume_path}")

    resume = torch.load(resume_path, map_location="cpu", weights_only=False)
    result = model.load_state_dict(resume["trainable_state"], strict=False)
    if result.unexpected_keys:
        raise RuntimeError(f"Unexpected checkpoint keys: {result.unexpected_keys[:10]}")
    optimizer.load_state_dict(resume["optimizer"])
    scheduler.load_state_dict(resume["scheduler"])

    start_epoch = int(resume["epoch"])
    global_step = int(resume["global_step"])
    optimizer.zero_grad(set_to_none=True)

    if is_main():
        print(
            f"[DPO-control] Resuming at epoch {start_epoch + 1}/{args.epochs}, "
            f"global_step={global_step}",
            flush=True,
        )

    for epoch in range(start_epoch, args.epochs):
        sampler.set_epoch(0)
        model.train()
        vision.eval()
        # Disable LoRA dropout so detached scores and gradient passes agree.
        for module in adapters:
            module.dropout.eval()

        epoch_start = time.time()
        epoch_loss = 0.0
        for batch_i, batch in enumerate(loader):
            batch_loss = 0.0

            for item in batch:
                ref = ref_scores[int(item["sample_id"])].to(device)

                # Current pair margin without retaining the pair's backward graph.
                was_training = model.training
                model.eval()
                with torch.no_grad():
                    policy = pair_logprobs_no_grad(
                        model, processor, item["image"], item["question"],
                        item["chosen"], item["rejected"], device,
                    )
                model.train(was_training)
                for module in adapters:
                    module.dropout.eval()

                margin = (policy[0] - policy[1]) - (ref[0] - ref[1])
                dpo_loss = -F.logsigmoid(args.dpo_beta * margin)
                core.require_finite("DPO loss", dpo_loss)
                batch_loss += float(dpo_loss)

                # Exact DPO gradient coefficients, with each caption's graph
                # freed before the next forward to lower backward peak memory.
                grad_margin = -args.dpo_beta * torch.sigmoid(
                    -args.dpo_beta * margin
                )
                scale = len(batch) * args.grad_accum
                grad_chosen = (grad_margin / scale).detach()
                grad_rejected = (-grad_margin / scale).detach()

                chosen_logp = one_caption_logprob(
                    model, processor, item["image"], item["question"],
                    item["chosen"], device,
                )
                (grad_chosen * chosen_logp).backward()
                del chosen_logp

                rejected_logp = one_caption_logprob(
                    model, processor, item["image"], item["question"],
                    item["rejected"], device,
                )
                (grad_rejected * rejected_logp).backward()
                del rejected_logp, policy, margin, dpo_loss

            batch_loss /= max(len(batch), 1)
            epoch_loss += batch_loss
            do_step = (
                (batch_i + 1) % args.grad_accum == 0
                or batch_i + 1 == len(loader)
            )

            if do_step:
                optimizer_step(model, params, optimizer, scheduler, args)
                global_step += 1
                if global_step % args.progress_every == 0 and is_main():
                    elapsed = time.time() - epoch_start
                    seen = batch_i + 1
                    rate = seen / max(elapsed, 1e-6)
                    eta = (len(loader) - seen) / max(rate, 1e-6)
                    print(
                        f"[DPO-control] epoch={epoch+1}/{args.epochs} "
                        f"step={global_step}/{total_steps} "
                        f"batch={seen}/{len(loader)} "
                        f"loss={batch_loss:.5f} "
                        f"epoch_elapsed={elapsed/60:.1f}m "
                        f"epoch_ETA={eta/60:.1f}m",
                        flush=True,
                    )

                if args.save_every > 0 and global_step % args.save_every == 0:
                    core.save_checkpoint(
                        model, processor, optimizer, scheduler,
                        os.path.join(args.output_dir, f"step-{global_step}"),
                        "dpo_control", epoch + 1, global_step, args,
                    )
                    barrier()

        core.save_checkpoint(
            model, processor, optimizer, scheduler,
            os.path.join(args.output_dir, f"epoch-{epoch+1}"),
            "dpo_control", epoch + 1, global_step, args,
        )
        barrier()
        if is_main():
            print(
                f"[DPO-control] finished epoch {epoch+1}/{args.epochs}; "
                f"mean_loss={epoch_loss/len(loader):.5f}; "
                f"time={(time.time()-epoch_start)/60:.1f}m",
                flush=True,
            )

    core.save_checkpoint(
        model, processor, optimizer, scheduler, args.output_dir,
        "dpo_control", args.epochs, global_step, args,
    )
    barrier()


def main():
    args = parse_args()
    args.stage = "control"
    rank, world, device = setup_distributed(args.dist_timeout_hours)
    random.seed(args.seed + rank)
    torch.manual_seed(args.seed + rank)
    torch.cuda.manual_seed_all(args.seed + rank)
    torch.backends.cuda.matmul.allow_tf32 = True

    # Match the eager attention setting used by the existing Stage-1 run.
    for name, enabled in [
        ("enable_cudnn_sdp", False),
        ("enable_flash_sdp", False),
        ("enable_mem_efficient_sdp", False),
        ("enable_math_sdp", True),
    ]:
        fn = getattr(torch.backends.cuda, name, None)
        if fn is not None:
            fn(enabled)

    os.makedirs(args.output_dir, exist_ok=True)
    dataset = core.RLHFVDataset(args.data_path, args.num_samples, args.seed)
    if is_main():
        if "source_row_id" in dataset.df.columns:
            ids = dataset.df["source_row_id"].astype(str).tolist()
        else:
            ids = dataset.df["original_index"].astype(str).tolist()
        with open(os.path.join(args.output_dir, "selected_ids.json"), "w") as f:
            json.dump(ids, f, indent=2)
    barrier()

    sampler = DistributedSampler(
        dataset, num_replicas=world, rank=rank, shuffle=True,
        seed=args.seed, drop_last=False,
    )
    loader = DataLoader(
        dataset, batch_size=args.batch_size, sampler=sampler,
        num_workers=0, collate_fn=core.collate_keep_pil, pin_memory=True,
    )
    processor = AutoProcessor.from_pretrained(
        args.model_path, trust_remote_code=True
    )
    if hasattr(processor, "tokenizer"):
        processor.tokenizer.padding_side = "right"

    model = LlavaNextForConditionalGeneration.from_pretrained(
        args.model_path, torch_dtype=torch.bfloat16, low_cpu_mem_usage=True,
        attn_implementation="eager",
    )
    try:
        train(args, model, processor, dataset, loader, sampler, rank, world, device)
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
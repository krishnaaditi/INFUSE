import argparse
import csv
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageOps
from transformers import AutoProcessor, LlavaNextForConditionalGeneration

import train_infuse as core


def read_image(path):
    with Image.open(path) as image:
        return ImageOps.exif_transpose(image).convert("RGB")


def get_model(kind, args, device):
    model = LlavaNextForConditionalGeneration.from_pretrained(
        args.model_path,
        torch_dtype=torch.bfloat16,
        low_cpu_mem_usage=True,
        attn_implementation="eager",
    )

    if kind == "s1":
        train_args = SimpleNamespace(
            last_n_llm_layers=4,
            lora_r=16,
            lora_alpha=32,
            lora_dropout=0.05,
        )
        core.configure_trainable(model, train_args)
        core.load_checkpoint(model, args.s1_checkpoint, train_args)

    model = model.to(device).eval()
    vision = core.get_vision_tower(model)
    projector, _ = core.get_projector_and_setter(model)
    vision.eval()
    projector.eval()
    return model, vision, projector


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", required=True)
    parser.add_argument("--s1_checkpoint", required=True)
    parser.add_argument("--query_file", required=True)
    parser.add_argument("--original_dir", required=True)
    parser.add_argument("--mild_dir", required=True)
    parser.add_argument("--output_csv", required=True)
    parser.add_argument("--batch_pairs", type=int, default=2)
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("Run this script in the CUDA-enabled spu environment.")
    device = torch.device("cuda:0")
    processor = AutoProcessor.from_pretrained(
        args.model_path, trust_remote_code=True
    )

    query_records = json.loads(Path(args.query_file).read_text())
    pairs = []
    for record in query_records:
        name = record["image"]
        original = Path(args.original_dir) / name
        mild = Path(args.mild_dir) / name
        if original.is_file() and mild.is_file():
            pairs.append((name, original, mild))

    if not pairs:
        raise RuntimeError("No matching original/mild image pairs found.")

    print(f"Matched image pairs: {len(pairs)}", flush=True)
    all_rows = []
    summaries = {}

    for kind in ("base", "s1"):
        print(f"\nExtracting {kind} features...", flush=True)
        model, vision, projector = get_model(kind, args, device)
        distances = []

        for start in range(0, len(pairs), args.batch_pairs):
            batch_pairs = pairs[start : start + args.batch_pairs]
            names, images = [], []

            for name, original_path, mild_path in batch_pairs:
                names.append(name)
                images.extend([read_image(original_path), read_image(mild_path)])

            batch = core.move_batch(
                core.image_inputs(processor, images), device
            )

            with torch.inference_mode(), torch.autocast(
                "cuda", dtype=torch.bfloat16
            ):
                hidden = core.vision_hidden(
                    vision, batch["pixel_values"], device
                )
                features = core.projected_visual_vector(projector, hidden)

            features = F.normalize(features.float(), dim=-1)
            original_features = features[0::2]
            mild_features = features[1::2]
            batch_distances = (
                1.0 - F.cosine_similarity(
                    original_features, mild_features, dim=-1
                )
            ).cpu().numpy()

            for name, distance in zip(names, batch_distances):
                distance = float(distance)
                distances.append(distance)
                all_rows.append({
                    "model": kind,
                    "image": name,
                    "cosine_distance": distance,
                })

            done = min(start + len(batch_pairs), len(pairs))
            if done % 100 < args.batch_pairs or done == len(pairs):
                print(f"{kind}: {done}/{len(pairs)} pairs", flush=True)

        values = np.asarray(distances)
        rng = np.random.default_rng(42)
        bootstrap_means = np.array([
            rng.choice(values, size=len(values), replace=True).mean()
            for _ in range(2000)
        ])
        low, high = np.percentile(bootstrap_means, [2.5, 97.5])

        summaries[kind] = {
            "n_pairs": len(values),
            "mean_cosine_distance": float(values.mean()),
            "bootstrap_95_ci": [float(low), float(high)],
        }
        print(
            f"{kind}: mean distance={values.mean():.6f}; "
            f"95% bootstrap CI=[{low:.6f}, {high:.6f}]",
            flush=True,
        )

        del model, vision, projector
        torch.cuda.empty_cache()

    output_csv = Path(args.output_csv)
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    with output_csv.open("w", newline="") as file:
        writer = csv.DictWriter(
            file, fieldnames=["model", "image", "cosine_distance"]
        )
        writer.writeheader()
        writer.writerows(all_rows)

    output_json = output_csv.with_suffix(".summary.json")
    output_json.write_text(json.dumps(summaries, indent=2))
    print(f"\nPer-image distances: {output_csv}")
    print(f"Summary and confidence intervals: {output_json}")


if __name__ == "__main__":
    main()

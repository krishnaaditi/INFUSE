import argparse
import io
import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace
from urllib.parse import urlparse

import requests
import torch
from PIL import Image
from transformers import AutoProcessor, LlavaNextForConditionalGeneration

BASE = Path("/home/hq1351@ad.wayne.edu/home/hal")
sys.path.insert(0, str(BASE))
import train_infuse as core


def load_image(record, image_dir, cache_dir):
    image_id = str(record.get("image_id", "image"))
    image_src = record["image_src"]

    # Use a local image if one is available.
    if image_dir:
        folder = Path(image_dir)
        url_name = Path(urlparse(image_src).path).name
        candidates = [
            folder / f"{image_id}{ext}" for ext in (".jpg", ".jpeg", ".png")
        ]
        if url_name:
            candidates.append(folder / url_name)
        for path in candidates:
            if path.is_file():
                with Image.open(path) as im:
                    return im.convert("RGB")

    # Otherwise download once and cache it.
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    cached = cache_dir / f"{image_id}.jpg"
    if cached.is_file():
        with Image.open(cached) as im:
            return im.convert("RGB")

    response = requests.get(image_src, timeout=60)
    response.raise_for_status()
    with Image.open(io.BytesIO(response.content)) as im:
        image = im.convert("RGB")
    image.save(cached, "JPEG", quality=95)
    return image


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", required=True)
    parser.add_argument("--checkpoint_dir", required=True)
    parser.add_argument("--input_json", required=True)
    parser.add_argument("--output_json", required=True)
    parser.add_argument("--image_dir", default=None)
    parser.add_argument("--image_cache", default=str(BASE / "datasets/MMHal/images_cache"))
    parser.add_argument("--max_new_tokens", type=int, default=128)
    parser.add_argument("--num_beams", type=int, default=1)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint_file = Path(args.checkpoint_dir) / "infuse_trainable.pt"
    if not checkpoint_file.is_file():
        raise FileNotFoundError(f"Checkpoint file not found: {checkpoint_file}")

    saved = torch.load(checkpoint_file, map_location="cpu", weights_only=False)
    train_args = SimpleNamespace(**saved.get("args", {}))
    for key, default in {
        "last_n_llm_layers": 4,
        "lora_r": 16,
        "lora_alpha": 32,
        "lora_dropout": 0.0,
    }.items():
        if not hasattr(train_args, key):
            setattr(train_args, key, default)

    processor = AutoProcessor.from_pretrained(
        args.model_path, trust_remote_code=True
    )
    if hasattr(processor, "tokenizer"):
        processor.tokenizer.padding_side = "left"

    model = LlavaNextForConditionalGeneration.from_pretrained(
        args.model_path,
        torch_dtype=torch.bfloat16,
        low_cpu_mem_usage=True,
        attn_implementation="eager",
    )

    core.configure_trainable(model, train_args)
    model.to(device)
    core.load_checkpoint(model, args.checkpoint_dir, train_args)
    model.eval()
    model.config.use_cache = True

    with open(args.input_json, "r", encoding="utf-8") as f:
        records = json.load(f)

    output_path = Path(args.output_json)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    for i, record in enumerate(records):
        image = load_image(record, args.image_dir, args.image_cache)
        inputs = core.move_batch(
            core.multimodal_inputs(
                processor, [image], [record["question"]]
            ),
            device,
        )

        with torch.inference_mode():
            if device.type == "cuda":
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    generated = model.generate(
                        **inputs,
                        do_sample=False,
                        num_beams=args.num_beams,
                        max_new_tokens=args.max_new_tokens,
                        use_cache=True,
                    )
            else:
                generated = model.generate(
                    **inputs,
                    do_sample=False,
                    num_beams=args.num_beams,
                    max_new_tokens=args.max_new_tokens,
                    use_cache=True,
                )

        prompt_len = inputs["input_ids"].shape[1]
        answer = processor.batch_decode(
            generated[:, prompt_len:], skip_special_tokens=True
        )[0].strip()
        record["model_answer"] = answer

        # Save progress after every item so an interruption does not lose work.
        temp_path = output_path.with_suffix(output_path.suffix + ".tmp")
        with open(temp_path, "w", encoding="utf-8") as f:
            json.dump(records, f, ensure_ascii=False, indent=2)
        temp_path.replace(output_path)

        print(f"Generated {i + 1}/{len(records)}", flush=True)

    print(f"Saved MMHal responses: {output_path}")


if __name__ == "__main__":
    main()

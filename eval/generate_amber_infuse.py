#!/usr/bin/env python3
import argparse
import json
import os
from types import SimpleNamespace

import torch
from PIL import Image
from transformers import AutoProcessor, LlavaNextForConditionalGeneration

import train_infuse as core


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model_path", required=True)
    p.add_argument("--query_file", required=True)
    p.add_argument("--image_dir", required=True)
    p.add_argument("--output_file", required=True)
    p.add_argument("--checkpoint_dir", default=None)
    p.add_argument("--max_new_tokens", type=int, default=256)
    p.add_argument("--num_beams", type=int, default=3)
    args = p.parse_args()

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    processor = AutoProcessor.from_pretrained(args.model_path, trust_remote_code=True)
    processor.tokenizer.padding_side = "left"

    model = LlavaNextForConditionalGeneration.from_pretrained(
        args.model_path,
        torch_dtype=torch.bfloat16,
        low_cpu_mem_usage=True,
        attn_implementation="eager",
    )

    if args.checkpoint_dir:
        ckpt_path = os.path.join(args.checkpoint_dir, "infuse_trainable.pt")
        saved = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        train_args = SimpleNamespace(**saved["args"])
        core.configure_trainable(model, train_args)
        core.load_checkpoint(model, args.checkpoint_dir, train_args)

    model.to(device)
    model.eval()
    model.config.use_cache = True

    with open(args.query_file, "r", encoding="utf-8") as f:
        queries = json.load(f)

    if len(queries) != 1004:
        raise ValueError(f"Expected 1004 generative queries; found {len(queries)}")

    results = []
    for i, row in enumerate(queries, 1):
        image_path = os.path.join(args.image_dir, row["image"])
        if not os.path.isfile(image_path):
            raise FileNotFoundError(image_path)

        with Image.open(image_path) as im:
            image = im.convert("RGB")

        inputs = core.multimodal_inputs(
            processor, [image], [row["query"]]
        )
        inputs = core.move_batch(inputs, device)

        with torch.inference_mode():
            output = model.generate(
                **inputs,
                do_sample=False,
                num_beams=args.num_beams,
                max_new_tokens=args.max_new_tokens,
                use_cache=True,
            )

        prompt_len = inputs["input_ids"].shape[1]
        answer = processor.tokenizer.decode(
            output[0, prompt_len:], skip_special_tokens=True
        ).strip()

        results.append({"id": int(row["id"]), "response": answer})
        os.makedirs(os.path.dirname(os.path.abspath(args.output_file)), exist_ok=True)
        tmp_file = args.output_file + ".tmp"
        with open(tmp_file, "w", encoding="utf-8") as f:
            json.dump(results, f, ensure_ascii=False, indent=2)
        os.replace(tmp_file, args.output_file)
        print(f"Generated and saved {i}/{len(queries)}", flush=True)

    os.makedirs(os.path.dirname(os.path.abspath(args.output_file)), exist_ok=True)
    with open(args.output_file, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    print(f"Saved predictions: {args.output_file}")


if __name__ == "__main__":
    main()

import argparse
import io
import json
from pathlib import Path
from types import SimpleNamespace

import requests
import torch
from PIL import Image
from transformers import AutoProcessor, LlavaNextForConditionalGeneration

import train_infuse as core


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model_path", required=True)
    p.add_argument("--checkpoint_dir", required=True)
    p.add_argument("--input_json", required=True)
    p.add_argument("--output_json", required=True)
    p.add_argument("--max_new_tokens", type=int, default=128)
    args = p.parse_args()

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    cfg = SimpleNamespace(
        last_n_llm_layers=4,
        lora_r=16,
        lora_alpha=32,
        lora_dropout=0.05,
    )

    processor = AutoProcessor.from_pretrained(
        args.model_path, trust_remote_code=True
    )
    if hasattr(processor, "tokenizer"):
        processor.tokenizer.padding_side = "right"

    model = LlavaNextForConditionalGeneration.from_pretrained(
        args.model_path,
        torch_dtype=torch.bfloat16 if device.type == "cuda" else torch.float32,
        low_cpu_mem_usage=True,
        attn_implementation="eager",
    )
    core.configure_trainable(model, cfg)
    core.load_checkpoint(model, args.checkpoint_dir, current_args=cfg)
    model.to(device).eval()
    model.config.use_cache = True

    records = json.loads(Path(args.input_json).read_text())
    output_path = Path(args.output_json)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    for i, row in enumerate(records):
        image_src = row["image_src"]
        if image_src.startswith(("http://", "https://")):
            response = requests.get(image_src, timeout=60)
            response.raise_for_status()
            image = Image.open(io.BytesIO(response.content)).convert("RGB")
        else:
            image = Image.open(image_src).convert("RGB")

        batch = core.move_batch(
            core.multimodal_inputs(processor, [image], [row["question"]]),
            device,
        )
        with torch.inference_mode():
            output = model.generate(
                **batch,
                max_new_tokens=args.max_new_tokens,
                num_beams=1,
                do_sample=False,
                use_cache=True,
            )

        new_tokens = output[:, batch["input_ids"].shape[1]:]
        row["model_answer"] = processor.batch_decode(
            new_tokens, skip_special_tokens=True
        )[0].strip()

        if (i + 1) % 10 == 0 or i + 1 == len(records):
            output_path.write_text(json.dumps(records, indent=2))
            print(f"Generated {i+1}/{len(records)}", flush=True)

    print(f"Saved responses: {output_path}")


if __name__ == "__main__":
    main()

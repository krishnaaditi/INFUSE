# INFUSE: Hallucination Mitigation for Large Vision-Language Models

<p align="center">
  <img src="images/fig3.png" alt="Overview of the two-stage INFUSE framework" width="95%">
</p>

The repository stores this overview as `images/fig3.pdf`. To display it inline above, convert it once to the PNG referenced here:

```bash
pdftoppm -png -r 180 -singlefile images/fig3.pdf images/fig3
```

**INFUSE** (Implicit Feature Stabilization and Alignment) is a two-stage training framework for reducing hallucinations in large vision-language models (LVLMs). It builds perturbation-stable representations during training and aligns the stabilized visual and textual features. The inference pipeline remains the same as the base model.

> **Paper:** *Hallucination Mitigation for Large Vision-Language Models via Implicit Feature Stabilization*  
> **Venue:** AAAI 2027, Main Technical Track  
> **Authors:** Aditi Sarker, Rafi Ibn Sultan, Hui Zhu, Dongxiao Zhu, and Prashant Khanduri  
> **Paper:** [arXiv:2608.29924](https://arxiv.org/abs/2608.29924)

## Method

INFUSE trains in two stages:

1. **Intra-modal stabilization (S1):** stabilizes visual features using masked image views and stabilizes textual features using truthful and rejected responses.
2. **Inter-modal alignment (S2):** starts from the S1 checkpoint and aligns visual and truthful-text representations in both directions, together with a generation loss.

The released LLaVA training launcher uses 100 masked views per image, a 0.97 mask ratio, and a global batch size of 16 across two GPUs.

## Training data

The training code expects a prepared RLHF-V Parquet file. The paper's controlled training uses 2,000 examples. Each row must contain:

- `image`: an image object with either `bytes` or a local `path`.
- `text`: a JSON string or dictionary with `question`, `chosen`, and `rejected` fields. `chosen` is the truthful response and `rejected` is the rejected response.

Example `text` value:

```json
{
  "question": "What is in the image?",
  "chosen": "A child is standing in a grassy field.",
  "rejected": "A child is sitting inside a living room."
}
```

Prepare the Parquet file according to this schema and the RLHF-V data terms before training. The repository does not include the RLHF-V dataset.

## Evaluation data

The repository includes response-generation scripts for AMBER and MMHal:

- **AMBER generative:** a JSON file containing exactly 1,004 query records. Each record needs `id`, `image`, and `query`; the image files must be available in the supplied image directory.
- **MMHal-Bench:** a JSON file containing records with `image_id`, `image_src`, and `question`. Images can be supplied locally with `--image_dir` or downloaded and cached with `--image_cache`.

The paper also reports results on ObjHal, HallusionBench, POPE, VQAv2, and TextVQA. Use each benchmark's official evaluation protocol for scoring. The scripts here generate model responses for AMBER and MMHal; they do not calculate all benchmark metrics.

## Setup

Clone the repository and install the listed dependencies in an environment with CUDA-enabled PyTorch and a Transformers version compatible with the selected LLaVA-Next checkpoint:

```bash
git clone https://github.com/krishnaaditi/INFUSE.git
cd INFUSE
pip install -r requirements.txt
```

Download or prepare the LLaVA-1.6 checkpoint and RLHF-V Parquet file separately. Set `MODEL_PATH` and `DATA_PATH` to their local paths before training.

## Training

The provided launcher runs S1 and then S2 on two GPUs. From the repository root:

```bash
cd train
export MODEL_PATH="/path/to/llava-v1.6-vicuna-7b-hf"
export DATA_PATH="/path/to/rlhf_v_2k.parquet"
export OUT_DIR="../outputs/llava16_infuse"
export NPROC=2
bash run_s1_s2.sh
```

The launcher trains each stage for five epochs and writes checkpoints under `$OUT_DIR/s1` and `$OUT_DIR/s2`. S2 loads the S1 checkpoint automatically. The launcher is configured for exactly two GPUs and a global batch size of 16.

## Evaluation

Run the generation scripts from the repository root. Add the training folder to `PYTHONPATH` so the evaluation scripts can import the training model utilities:

```bash
export PYTHONPATH="$PWD/train:$PYTHONPATH"
export MODEL_PATH="/path/to/llava-v1.6-vicuna-7b-hf"
export CHECKPOINT_DIR="outputs/llava16_infuse/s2/epoch-5"
```

### AMBER generation

```bash
python eval/generate_amber_infuse.py \
  --model_path "$MODEL_PATH" \
  --checkpoint_dir "$CHECKPOINT_DIR" \
  --query_file "/path/to/amber_gen_queries.json" \
  --image_dir "/path/to/amber/images" \
  --output_file "outputs/amber_infuse_predictions.json"
```

The AMBER script expects 1,004 generative queries and saves one JSON file with the generated responses.

### MMHal generation

```bash
python eval/generate_mmhal_infuse.py \
  --model_path "$MODEL_PATH" \
  --checkpoint_dir "$CHECKPOINT_DIR" \
  --input_json "/path/to/mmhal.json" \
  --output_json "outputs/mmhal_infuse_predictions.json" \
  --image_cache "outputs/mmhal_image_cache"
```

Use `--image_dir "/path/to/mmhal/images"` if the MMHal images are already stored locally. The script adds model responses to the input records and writes them to the output JSON.

## Reported results

On AMBER, INFUSE reduces CHAIR compared with each base model:

| Backbone | Base CHAIR | INFUSE CHAIR | Relative reduction |
|---|---:|---:|---:|
| LLaVA-1.5-7B | 7.8 | 4.2 | 46% |
| LLaVA-1.6-7B | 8.3 | 3.1 | 63% |
| Qwen3-VL-8B-Instruct | 5.9 | 2.9 | 51% |

The paper reports improvements across additional hallucination benchmarks, preserved or improved VQAv2 and TextVQA performance, and no additional inference-time overhead. See the paper for full protocols and results.

## Citation

```bibtex
@article{sarker2026infuse,
  title   = {Hallucination Mitigation for Large Vision-Language Models via Implicit Feature Stabilization},
  author  = {Sarker, Aditi and Ibn Sultan, Rafi and Zhu, Hui and Zhu, Dongxiao and Khanduri, Prashant},
  journal = {arXiv preprint arXiv:2608.29924},
  year    = {2026}
}
```

## Repository structure

```text
INFUSE/
├── eval/       # AMBER and MMHal response-generation scripts
├── images/     # Paper figures
└── train/      # Two-stage training code and launcher
```

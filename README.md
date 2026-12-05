# INFUSE: Hallucination Mitigation for Large Vision-Language Models

<p align="center">
  <strong>Hallucination Mitigation for Large Vision-Language Models via Implicit Feature Stabilization</strong><br>
  <a href="https://aaai.org/conference/aaai/aaai-27/">AAAI 2027</a> ·
  <a href="https://arxiv.org/abs/2608.29924">arXiv:2608.29924</a>
</p>

<p align="center">
  <img src="images/fig3.png" alt="Overview of the INFUSE framework" width="94%">
</p>

**INFUSE** (Implicit Feature Stabilization) is a two-stage training approach for reducing hallucinations in large vision-language models (LVLMs). Stage 1 stabilizes visual and textual representations under perturbations. Stage 2 aligns stabilized visual and truthful-text representations and trains the model to generate grounded responses.

## Paper

- **Title:** *Hallucination Mitigation for Large Vision-Language Models via Implicit Feature Stabilization*
- **Authors:** Aditi Sarker, Rafi Ibn Sultan, Hui Zhu, Dongxiao Zhu, and Prashant Khanduri
- **Venue:** AAAI 2027, Main Technical Track
- **Preprint:** [arXiv:2608.29924](https://arxiv.org/abs/2608.29924)

## Method overview

1. **Stage 1: Intra-modal stabilization.** Masked image views encourage stable visual features. Truthful and rejected responses provide textual supervision.
2. **Stage 2: Cross-modal alignment and generation.** The stabilized visual and truthful-text representations are aligned, together with a generation objective.

## Models and code

| Model | Training code | Response generation code |
|---|---|---|
| LLaVA-1.6 (LLaVA-NeXT) | `train/run_s1_s2.sh` and the scripts in `train/` | AMBER and MMHal generation scripts in `eval/` |
| Qwen3-VL | `train/qwen.py` starter included with this README | No Qwen3-VL response-generation script is currently included |
| LLaVA-1.5 | Reported in the paper; no separate training launcher is documented here | Check compatibility of the LLaVA-NeXT generation scripts with your checkpoint |

The Qwen3-VL script is a starter implementation, not a verified reproduction of the paper's Qwen3-VL experiment. It uses a pooled multimodal query representation as a proxy for stability and alignment. Validate the script with your Transformers/PEFT versions and compare its losses and settings with the exact Qwen training run before reporting results.

## Data

### Training data

The training code expects a prepared RLHF-V Parquet file. The paper's controlled training set uses 2,000 examples. Each row should contain:

- `image`: a decoded image, an image object containing `bytes` or `path`, or a local image path.
- `text`: a JSON string or dictionary containing `question`, `chosen`, and `rejected`.

`chosen` is the preferred/truthful response, and `rejected` is the rejected response. Example:

```json
{
  "question": "What is in the image?",
  "chosen": "A child is standing in a grassy field.",
  "rejected": "A child is sitting inside a living room."
}
```

The dataset is not included in this repository. Obtain it under its applicable access and usage terms, then prepare it in the format expected by the selected training script.

### Evaluation datasets

The paper evaluates hallucination and general visual question-answering performance using benchmarks including:

| Dataset or metric | Evaluation purpose | Repository notes |
|---|---|---|
| **AMBER** | Generative and discriminative hallucination evaluation; includes object-hallucination metrics | `eval/generate_amber_infuse.py` generates LLaVA responses. `eval/amber_inference.py` scores prepared predictions. AMBER data and resource files are external. |
| **CHAIR** | Caption-level object-hallucination metric | Requires COCO captions and annotations. The ObjHalBench evaluator is not a turnkey CHAIR-on-COCO captioning pipeline. |
| **MMHal-Bench** | Multimodal hallucination evaluation with judge-based scoring | `eval/generate_mmhal_infuse.py` generates LLaVA responses; `eval/eval_gpt_mmhal.py` evaluates saved responses. Benchmark files and the answer template are external. |
| **ObjHalBench** | Object-hallucination evaluation | `eval/eval_gpt_obj_halbench.py` is provided. Supply its question file, prediction files, COCO annotations, and judge API key if required. |
| **HallusionBench** | Visual-language reasoning and hallucination evaluation | `eval/hall_evaluation.py` contains evaluation utilities. Prepare predictions in the expected format; it is not a complete generation pipeline. |
| **POPE** | Object-existence hallucination evaluation | Use the benchmark data and evaluation protocol. |
| **VQAv2 and TextVQA** | General VQA and text-in-image performance | Use the official benchmark data and evaluation protocols. |

Evaluation datasets, COCO images and annotations, and other benchmark assets are not bundled here. Follow each dataset's access terms and official protocol.

## Installation

Clone the repository and install the listed dependencies in an environment with CUDA-enabled PyTorch. Match the Transformers and PEFT versions to the model and scripts you use.

```bash
git clone https://github.com/krishnaaditi/INFUSE.git
cd INFUSE
pip install -r requirements.txt
```

Download model checkpoints and prepare the training and evaluation data separately.

## Training

### LLaVA-1.6

The two-stage launcher is `train/run_s1_s2.sh`. Review the launcher and scripts it calls, set the model, dataset, and output paths for your machine, and run it from the `train/` directory:

```bash
cd train
bash run_s1_s2.sh
```

Check the launcher's expected environment variables, GPU count, paths, and training settings before starting a run.

### Qwen3-VL

Place the supplied Qwen starter at `train/qwen.py`. It reads the same Parquet schema described above and runs Stage 1 followed by Stage 2. Replace the model ID and file paths with your local values.

```bash
python train/qwen.py \
  --model Qwen/Qwen3-VL-8B-Instruct \
  --data /path/to/rlhf_v_2k.parquet \
  --stage s1 \
  --output_dir outputs/qwen_s1

python train/qwen.py \
  --model Qwen/Qwen3-VL-8B-Instruct \
  --data /path/to/rlhf_v_2k.parquet \
  --stage s2 \
  --stage1_checkpoint outputs/qwen_s1 \
  --output_dir outputs/qwen_s2
```

The script uses LoRA by default. It also supports `--full_finetune`, `--epochs`, `--learning_rate`, `--grad_accum`, `--mask_ratio`, `--masked_views`, and loss-weight options; see `python train/qwen.py --help` for the available arguments. This starter has not been validated against every Qwen3-VL/Transformers version and should be checked against the implementation and settings used in your experiment.

## Evaluation

The response-generation scripts currently included are LLaVA-specific. Set the training folder on `PYTHONPATH` before running them:

```bash
export PYTHONPATH="$PWD/train:$PYTHONPATH"
export MODEL_PATH="/path/to/llava-v1.6-vicuna-7b-hf"
export CHECKPOINT_DIR="/path/to/infuse/checkpoint"
mkdir -p outputs
```

### AMBER generation and scoring

The generation input JSON should contain records with `id`, `image`, and `query`; provide the matching image directory.

```bash
python eval/generate_amber_infuse.py \
  --model_path "$MODEL_PATH" \
  --checkpoint_dir "$CHECKPOINT_DIR" \
  --query_file "/path/to/amber_gen_queries.json" \
  --image_dir "/path/to/amber/images" \
  --output_file "outputs/amber_predictions.json"
```

Score the prepared predictions with the AMBER evaluator:

```bash
python eval/amber_inference.py \
  --inference_data "outputs/amber_predictions.json" \
  --evaluation_type g
```

`amber_inference.py` also accepts evaluation types `a`, `d`, `de`, `da`, and `dr`. Its default relation, safe-word, annotation, and metric resources must be available locally or configured for your AMBER data release.

### MMHal-Bench generation and scoring

Generate responses from the MMHal input JSON. Use `--image_dir` when images are local, or `--image_cache` to use a local image cache.

```bash
python eval/generate_mmhal_infuse.py \
  --model_path "$MODEL_PATH" \
  --checkpoint_dir "$CHECKPOINT_DIR" \
  --input_json "/path/to/mmhal.json" \
  --output_json "outputs/mmhal_predictions.json" \
  --image_cache "outputs/mmhal_image_cache"
```

Score the saved responses with the GPT evaluator. Keep the API key in an environment variable and do not commit it:

```bash
export OPENAI_API_KEY="your-api-key"
python eval/eval_gpt_mmhal.py \
  --response "outputs/mmhal_predictions.json" \
  --api-key "$OPENAI_API_KEY"
```

The evaluator also expects the MMHal answer-template file referenced by the script. Place that benchmark asset locally before evaluation.

### ObjHalBench

Provide the prediction files, question file, and COCO annotation path. Defaults in the script point to external files under `playground/data/`, which are not included here.

```bash
export OPENAI_API_KEY="your-api-key"
python eval/eval_gpt_obj_halbench.py \
  --cap_file "/path/to/predictions.jsonl" \
  --cap_folder "/path/to/prediction_folder" \
  --q_file "/path/to/obj_halbench_questions.jsonl" \
  --coco_path "/path/to/coco/annotations" \
  --openai_key "$OPENAI_API_KEY"
```

Check `eval/eval_gpt_obj_halbench.py` for the expected prediction format and optional arguments. `eval/summarize_gpt_obj_halbench_review.py` summarizes saved review outputs.

### HallusionBench

`eval/hall_evaluation.py` expects a prepared `HallusionBench_result.json`; its prediction-generation function is a placeholder. Prepare predictions in the expected format and configure the input/output paths in the script before running:

```bash
python eval/hall_evaluation.py
```

### CHAIR, POPE, VQAv2, and TextVQA

Use the corresponding official evaluation data and protocols. CHAIR requires COCO captions and annotations. The checked-in ObjHalBench evaluator is not a complete COCO-caption CHAIR pipeline. The repository does not include a Qwen3-VL response-generation script, so Qwen3-VL evaluation requires a compatible generator that writes the format expected by the relevant benchmark evaluator.

## Repository layout

```text
INFUSE/
├── eval/
│   ├── amber_inference.py
│   ├── eval_gpt_mmhal.py
│   ├── eval_gpt_obj_halbench.py
│   ├── eval_public.py
│   ├── generate_amber_infuse.py
│   ├── generate_mmhal_infuse.py
│   ├── hall_evaluation.py
│   └── summarize_gpt_obj_halbench_review.py
├── images/
│   ├── fig3.png
│   └── fig3.pdf
├── train/
│   ├── qwen.py
│   ├── run_s1_s2.sh
│   ├── train_infuse.py
│   └── additional training, ablation, and analysis scripts
├── requirements.txt
└── README.md
```

## Citation

```bibtex
@article{sarker2026infuse,
  title   = {Hallucination Mitigation for Large Vision-Language Models via Implicit Feature Stabilization},
  author  = {Sarker, Aditi and Ibn Sultan, Rafi and Zhu, Hui and Zhu, Dongxiao and Khanduri, Prashant},
  journal = {arXiv preprint arXiv:2608.29924},
  year    = {2026}
}
```

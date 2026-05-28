Hallucination Mitigation for Large Vision Language Models via Implicit Feature Stabilization and Hierarchical Alignment Optimization
...................................................................

IFS+HALO is a two-stage framework designed to mitigate hallucination in multimodal large language models (LVLMs) by first stabilizing each modality independently and then aligning them across modalities.

This repository contains:

-Stage-1 Training: Vision–Vision (V–V) and Text–Text (T–T) stability training
-Stage-2 Training: Vision–Text (V–T) and Text–Vision (T–V) cross-modal alignment
-Inference Code: Generate responses on all evaluation datasets
-Evaluation Scripts: Compute scores for,Object HalBench,MMHal-Bench,HallusionBench, AMBER
-Dataset Setup: Instructions for preparing RLHF-V training data and all evaluation datasets
-Environment Setup: Conda environment + requirements.txt
-Training Scripts: scripts/S1.sh (Stage-1), scripts/S2.sh (Stage-2)

.................Download Links for All Datasets...................
1. Preparing Dataset
........................

1.1. Training data : RLHF-V
1.2. Evaluation Benchmarks:
-Object HalBench (ObjHal) 
-MMHal-Bench (MMHal) 
-HallusionBench 
-AMBER 
see from -datasets.txt(for download)
...................Environment Setup................................
2. Environment Setup
..................................

conda create -n ifs python=3.10 -y
conda activate ifs
pip install -r requirements.txt
..................Training............................
3. Training

bash scripts/S1.sh
bash scripts/S2.sh
........................Inference...........................
4. Inference 
- Generate Response

python llava_inference.py --model_name {ckpt_name} --test_datasets {test_datasets} --eval_output {eval_output} 
[Dataset: Object HalBench,
MMHal-Bench, 
HallusionBench,
AMBER ]
...........................Compute Score.......................
5. Compute Score[for all four Evaluation  datasets ]
5.1. Evaluate on the Object HalBench

Prepare COCO2014 annotations.
Object HalBench evaluation relies on COCO caption + segmentation annotations.

-> mkdir coco2014
cd coco2014
wget http://images.cocodataset.org/annotations/annotations_trainval2014.zip [see from datasets.txt]

-> python ./eval/eval_gpt_obj_halbench.py --cap_file {cap_file} --openai_key {api_key}[cap_file-use response file  generated from inference]
-> python ./eval/summarize_gpt_obj_halbench_review.py --cap_file {cap_file}

5.2. Evaluate on the MMHal Bench
-> python ./eval/eval_gpt_mmhal.py --response {response} --openai_key {api_key}[cap_file-use response file  generated from inference]

5.3. Evaluate on the HallusionBench
-> python ./eval/eval_public.py   # use eval_hallusionbench function[cap_file-use response file  generated from inference]
->python ./eval/score_evaluation_halbench/hall_evaluation.py

5.4.Evaluate on the AMBER
-> python ./eval/eval_public.py   # use eval_amber function[cap_file-use response file  generated from inference]
->python ./eval/score_calculation_amber/amber_inference.py








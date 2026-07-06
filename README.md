# CAT Code

This repository contains the training and evaluation glue code for [CAT: Confidence-Adaptive Thinking for Efficient Reasoning of Large Reasoning Models](https://arxiv.org/abs/2607.00862). 

## Workflow

### 1. Compute Self-Certainty scores

Use the official Self-Certainty repository directly. 

```bash
git clone https://github.com/backprop07/Self-Certainty.git
cd Self-Certainty
python3 src/confidence_list.py --input_file /path/to/input.json
```

The input JSON should follow the Self-Certainty format:

- `generator`(optional): The path to the model used for generating responses.
- `output`: An array containing the model’s responses.
- `input`: The text input provided to the model.

By default, the Self-Certainty script writes scores to:

```text
/path/to/input-confidence-list.json
```

If the `--model_dir` option is not specified, the script defaults to using the generator value from the first entry in the input file.

**Upstream project:** [Self-Certainty](https://github.com/backprop07/Self-Certainty)

### 2. Training

The training code is meant to be used with the SimPO repository.

Prepare the environment following SimPO's README:
```bash
conda create -n handbook python=3.10
conda activate handbook
```

Install the remaining package dependencies of alignment-handbook as follows:

```bash
git clone https://github.com/huggingface/alignment-handbook.git 
cd ./alignment-handbook/
python -m pip install .
```

Install Flash Attention 2

```bash
python -m pip install flash-attn --no-build-isolation
```

Copy the CAT training files into the SimPO repository:

```bash
git clone https://github.com/princeton-nlp/SimPO.git 
cd ./SimPO
cp /path/to/CAT-code/train/run_simpo.py scripts/run_simpo.py
cp /path/to/CAT-code/train/simpo_trainer.py scripts/simpo_trainer.py
cp /path/to/CAT-code/train/simpo_config.py scripts/simpo_config.py
cp /path/to/CAT-code/train/lora-simpo.yaml training_configs/lora-simpo.yaml
```

Then launch training from the SimPO repository root:

```bash
ACCELERATE_LOG_LEVEL=info accelerate launch --config_file accelerate_configs/deepspeed_zero3.yaml scripts/run_simpo.py training_configs/lora-simpo.yaml
```

**Upstream projects:**
- [SimPO](https://github.com/princeton-nlp/SimPO)
- [Alignment Handbook](https://github.com/huggingface/alignment-handbook)

### 3. Evaluate models

The evaluation setup is consistent with [DAST: Difficulty-Adaptive Slow-Thinking for Large Reasoning Models](https://github.com/AnonymousUser0520/AnonymousRepo01).

#### Create Conda Environment

```bash
conda create -n openr1 python=3.11 -y
conda activate openr1
```

#### Install vLLM Inference Engine

```bash
pip install vllm==0.7.2
```

#### Deploy Open-R1 Evaluation Framework

```bash
git clone https://github.com/huggingface/open-r1
cd open-r1
```

#### Install LightEval Evaluation Library

```bash
pip install lighteval[math]==0.8.1
```

#### Evaluation Configuration

Use `eval/evaluate.py` as the custom LightEval task file:

```bash
cd ..
cp /path/to/CAT-code/eval/evaluate.py open-r1/
git clone https://www.modelscope.cn/unknown21/AnonymousRepo01.git
cp AnonymousRepo01/run.sh AnonymousRepo01/test_avg_len.py AnonymousRepo01/parquet2jsonl.py open-r1/
cd open-r1
# Modify run.sh script
# Set available GPU sources
CUDA_VISIBLE_DEVICES=0,1,2,3
NUM_GPUS=4
# Start evaluation
bash run.sh
```

**Upstream projects:**
- [DAST](https://github.com/AnonymousUser0520/AnonymousRepo01)
- [Open-R1](https://github.com/huggingface/open-r1)
# LogT: Logically Think with Images for Visual Search

[![Project Page](assets/badges/project.svg)](https://dynamite321.github.io/logt/) [![Paper](assets/badges/paper.svg)](https://arxiv.org/abs/2611.19200) [![HuggingFace Models](assets/badges/models.svg)](https://huggingface.co/collections/yanjunfu/logt) [![HuggingFace Dataset](assets/badges/dataset.svg)](https://huggingface.co/datasets/yanjunfu/LogT-SFT-Dataset)

This repository is the official codebase for our NeurIPS 2026 paper:

**[LogT: Logically Think with Images for Visual Search](https://arxiv.org/abs/2611.19200)**<br>
Yanjun Fu<sup>1,2</sup>, Quanzeng You<sup>1</sup>, Jiadong Guo<sup>1</sup>, Yujie Lu<sup>1</sup>, Sai Charitha Akula<sup>1</sup>, Haiping Wu<sup>1</sup>, Miao Liu<sup>1</sup>, Sanghamitra Dutta<sup>2</sup>, Lu Yuan<sup>1</sup><br>
<sup>1</sup>Meta Superintelligence Labs &nbsp; <sup>2</sup>University of Maryland, College Park

**[Project Page](https://dynamite321.github.io/logt/)** · **[Paper (arXiv)](https://arxiv.org/abs/2611.19200)** · **[LogT-SFT](https://huggingface.co/yanjunfu/LogT-SFT)** · **[LogT-RL](https://huggingface.co/yanjunfu/LogT-RL)** · **[SFT Dataset](https://huggingface.co/datasets/yanjunfu/LogT-SFT-Dataset)** · **[HF Collection](https://huggingface.co/collections/yanjunfu/logt)**

[![The LogT data engine](assets/logt_overview.webp)](assets/logt_overview.webp)

_The LogT data engine. The first stage decides what to ask: a generator proposes questions about small objects, and a judge checks them against image crops. The second stage records where to look and when to stop: a logic chain guides the sequence of zoom-ins that answers each question._

Thinking with images lets a vision-language model (VLM) call a Zoom-in tool for fine-grained visual search. Instead of making RL more complex, we identify **SFT data quality** as the key bottleneck and propose LogT (**Log**ically **T**hink with Images), a fully automated SFT data engine that enforces logic-chain-guided reasoning. Fine-tuned on LogT data, Qwen2.5-VL-7B outperforms the prior state of the art trained with both SFT and RL, using **3.1× less data** and **>120× fewer GPU hours**. A simple RL recipe on top, with no tool-specific design, surpasses prior methods with complex RL setups by **9.59 points** on average across seven test sets, while making fewer and more accurate tool calls.

## About

- **Object-oriented QA synthesis.** Starting from [SA-1B](https://ai.meta.com/datasets/segment-anything/) images, a generator (Qwen2.5-VL-72B) writes challenging, visually grounded questions about small objects, and a judge (GLM-4.5V) verifies each one against context and close-up crops.
- **Difficulty-aware traces.** The base model answers each question 8 times without tools. Questions it always solves get a direct answer; harder ones get multi-turn zoom-in traces.
- **Logic chain-driven reasoning.** For hard questions, a logic chain (multi-hop reasoning or exhaustive search) guides each zoom-in, so the trace follows a human-like plan: _find the security gate → find the person → zoom in on the backpack_.
- **Simple RL.** LogT-RL runs 100 steps of off-the-shelf GRPO with an LLM-judge correctness reward on top of LogT-SFT. The data also transfers to InternVL3.5-8B.

<table>
  <tr>
    <td width="50%"><a href="assets/object_oriented_qa_pair_synthesis.webp"><img src="assets/object_oriented_qa_pair_synthesis.webp" alt="Object-oriented QA pair synthesis"></a></td>
    <td width="50%"><a href="assets/logic_chain_reasoning_trace_synthesis.webp"><img src="assets/logic_chain_reasoning_trace_synthesis.webp" alt="Logic chain-driven reasoning trace synthesis"></a></td>
  </tr>
  <tr>
    <td><b>Object-oriented QA pair synthesis.</b> The context crop identifies which person the question refers to; the close-up reveals the color of a backpack that covers just 0.4% of the image.</td>
    <td><b>Logic chain-driven trace synthesis.</b> Easy questions get a direct answer. For harder ones, a multi-hop or exhaustive-search chain guides the zoom-ins.</td>
  </tr>
</table>

## Table of Contents

- **[Models and Data](#models-and-data)**
- **[Repository Structure](#repository-structure)**
- **[Installation](#installation)**
- **[Running LogT](#running-logt)**
  - [Step 1: SFT Data Generation](#step-1-sft-data-generation)
  - [Step 2: SFT Training](#step-2-sft-training)
  - [Step 3: RL Training](#step-3-rl-training)
  - [Step 4: Evaluation](#step-4-evaluation)
- **[Results](#results)**
- **[Acknowledgement](#acknowledgement)**
- **[Citation](#citation)**

## Models and Data

All releases are in the [Hugging Face collection](https://huggingface.co/collections/yanjunfu/logt).

| Release | Type | Description |
| ------- | ---- | ----------- |
| [yanjunfu/LogT-SFT](https://huggingface.co/yanjunfu/LogT-SFT) | Model | [Qwen2.5-VL-7B-Instruct](https://huggingface.co/Qwen/Qwen2.5-VL-7B-Instruct) fine-tuned on the 7.1k LogT examples |
| [yanjunfu/LogT-RL](https://huggingface.co/yanjunfu/LogT-RL) | Model | LogT-SFT after 100 GRPO steps |
| [yanjunfu/LogT-SFT-Dataset](https://huggingface.co/datasets/yanjunfu/LogT-SFT-Dataset) | Dataset | 7.1k multi-turn zoom-in traces on SA-1B images, with pixel boxes (`abs_bbox`, for Qwen2.5-VL) or 0–1000 boxes (`rel_bbox`, for InternVL3.5) |

## Repository Structure

```
LogT/
├── data_engine/          # Step 1: SFT data engine on SA-1B images
│   ├── prompts/          #   prompts for every stage
│   ├── scripts/          #   single-node and SLURM launchers for QA generation
│   └── utils/            #   model clients, bbox and image helpers
├── LLaMA-Factory/        # Step 2: SFT training (LLaMA-Factory)
│   └── configs/          #   logt_sft_qwen.yml, logt_sft_internvl.yml
├── verl/                 # Step 3: RL training (verl)
│   └── logt_recipe/      #   GRPO config, reward, data preprocessing, launchers
├── eval/                 # Step 4: inference and LLM-judge scoring
│   └── data_preprocess/  #   HR-Bench, VisualProbe and MME-RealWorld-Lite converters
└── assets/               # README figures
```

## Installation

```bash
git clone https://github.com/Dynamite321/LogT.git
cd LogT
```

Each step installs its own dependencies (see its **Setup** subsection), so use a separate Python environment per step. The launch scripts assume nodes with 8 GPUs.

## Running LogT

The pipeline has four steps, each run from its own folder. With the released data and checkpoints, you can start at any step.

---

## Step 1: SFT Data Generation

> **Skip:** to train on the released [LogT-SFT-Dataset](https://huggingface.co/datasets/yanjunfu/LogT-SFT-Dataset), go to [Step 2](#step-2-sft-training).

`data_engine/` builds the SFT data from [SA-1B](https://ai.meta.com/datasets/segment-anything/) images. Run every command below from `data_engine/`.

### Setup

```bash
pip install vllm openai requests pillow tqdm qwen-vl-utils
```

### Models

Serve each model with vLLM. The scripts find them through these variables:

| Model | Variable | Default |
| ----- | -------- | ------- |
| Qwen2.5-VL-72B-Instruct | `QA_GENERATOR_BASE` | `http://localhost:18902/v1` |
| GLM-4.5V | `VLM_BASE` | `http://localhost:18901/v1` |
| gpt-oss-120b | `CHAIN_GENERATOR_BASE`, `LLM_JUDGE_BASE` | `http://localhost:18903/v1` |
| Qwen2.5-VL-7B-Instruct | `LLM_GENERATOR_BASE` | `http://localhost:18904/v1` |

```bash
vllm serve Qwen/Qwen2.5-VL-72B-Instruct --port 18902 --tensor-parallel-size 4 --limit-mm-per-prompt image=10
vllm serve zai-org/GLM-4.5V --port 18901 --tensor-parallel-size 4 --reasoning-parser glm45 --limit-mm-per-prompt image=32
vllm serve openai/gpt-oss-120b --port 18903 --tensor-parallel-size 4
vllm serve Qwen/Qwen2.5-VL-7B-Instruct --port 18904
```

To use GLM-4.5V through the Z.AI API instead, set `VLM_BACKEND=zai` and `ZAI_API_KEY`.

### Data

Extract SA-1B archives ([download](https://ai.meta.com/datasets/segment-anything-downloads/)) into `data/sa1b/`, so that each `<image_id>.jpg` sits next to its `<image_id>.json`. Step 7 also needs V\* Bench, downloaded as in [Step 3](#step-3-rl-training).

### Pipeline

Each step resumes from its output file if rerun.

```bash
# 1. Generate QA pairs (on one 8-GPU node; this script also starts the models it needs)
IMAGE_DIR=data/sa1b OUTPUT=data/logt/qa_raw.json bash scripts/generate_qa_node.sh

# 2. Collect accepted questions
python collect_qa.py --input data/logt/qa_raw*.json --output data/logt/qa.json

# 3. avg@8
python avg_at_k.py sample --input data/logt/qa.json --image_dir data/sa1b --output data/logt/samples.json
python avg_at_k.py judge --input data/logt/samples.json --output data/logt/difficulty.json

# 4. Reasoning traces
P="--image_dir data/sa1b"
python generate_traces.py caption --input data/logt/difficulty.json $P --output data/logt/captions.json
python generate_traces.py chain --input data/logt/difficulty.json --captions data/logt/captions.json $P --output data/logt/chains.json
python generate_traces.py multi_turn --input data/logt/chains.json $P --output data/logt/traces_multi_turn.json
python generate_traces.py single_turn --input data/logt/difficulty.json $P --output data/logt/traces_single_turn.json

# 5. Filter and convert
python convert_traces.py --input data/logt/traces_single_turn.json data/logt/traces_multi_turn.json \
    --image_dir data/sa1b --output data/logt/traces_converted.json

# 6. Refine
python refine_traces.py --input data/logt/traces_converted.json --output data/logt/traces_refined.json

# 7. Build the SFT data
python build_sft.py --input data/logt/traces_refined.json --image_dir data/sa1b --vstar_dir ../verl/data/vstar_bench \
    --output data/logt/sft.json --image_out_dir data/logt/sft_images
```

For step 1 on SLURM, run `scripts/generate_qa_slurm.sh $SLURM_JOB_ID` inside an allocation. With model servers already running, call `python generate_qa.py --image_dir data/sa1b --output data/logt/qa_raw.json`.

---

## Step 2: SFT Training

> **Skip:** to start RL from the released [LogT-SFT](https://huggingface.co/yanjunfu/LogT-SFT), run `hf download yanjunfu/LogT-SFT --local-dir <dir>` and set `HF_MODEL_PATH=<dir>` in [Step 3](#step-3-rl-training).

`LLaMA-Factory/` holds the SFT code. Run every command below from `LLaMA-Factory/`.

### Setup

```bash
pip install -e .   # Python >= 3.11
pip install -r requirements/logt.txt --no-build-isolation
```

### Data

Download [yanjunfu/LogT-SFT-Dataset](https://huggingface.co/datasets/yanjunfu/LogT-SFT-Dataset):

```bash
hf download yanjunfu/LogT-SFT-Dataset --repo-type dataset --local-dir data/logt_sft
unzip -q data/logt_sft/images.zip -d data/logt_sft/images
```

To use your own `data_engine/` output instead, set `file_name` of `logt_sft_abs_bbox` in `data/dataset_info.json` to the absolute path of `sft.json`, and `media_dir` in the config to its `--image_out_dir`.

### Training

| Config | Model | Data | Output |
| ------ | ----- | ---- | ------ |
| `configs/logt_sft_qwen.yml` | [Qwen2.5-VL-7B-Instruct](https://huggingface.co/Qwen/Qwen2.5-VL-7B-Instruct) | `abs_bbox` (pixel boxes) | `saves/logt-sft-qwen2.5-vl-7b/` |
| `configs/logt_sft_internvl.yml` | [InternVL3.5-8B](https://huggingface.co/OpenGVLab/InternVL3_5-8B-HF) | `rel_bbox` (0–1000 boxes) | `saves/logt-sft-internvl3.5-8b/` |

```bash
wandb login   # or set report_to: none in the config
llamafactory-cli train configs/logt_sft_qwen.yml
```

For multiple nodes, run on each node:

```bash
FORCE_TORCHRUN=1 NNODES=2 NODE_RANK=<0 or 1> MASTER_ADDR=<address of node 0> MASTER_PORT=29500 \
    llamafactory-cli train configs/logt_sft_qwen.yml
```

---

## Step 3: RL Training

> **Skip:** the commands in [Step 4](#step-4-evaluation) load the released [LogT-RL](https://huggingface.co/yanjunfu/LogT-RL) directly.

`verl/` holds the RL code. Run every command below from `verl/`.

### Setup

```bash
pip install -e ".[vllm]"   # details: docs/start/install.rst
pip install qwen-vl-utils huggingface_hub
```

### Data

```bash
# 1. Download
for name in VisualProbe_train VisualProbe_Easy VisualProbe_Medium VisualProbe_Hard DeepEyes_train_4K; do
  hf download Mini-o3/$name --repo-type dataset --local-dir data/$name
done
hf download craigwu/vstar_bench --repo-type dataset --local-dir data/vstar_bench
for res in 4k 8k; do
  python ../eval/data_preprocess/hrbench.py --resolution $res --output_dir data/hrbench
done

# 2. avg@8 of the training questions
vllm serve Qwen/Qwen2.5-VL-7B-Instruct --port 18904
vllm serve openai/gpt-oss-120b --port 18901 --tensor-parallel-size 4
export LLM_GENERATOR_BASE=http://<generator-host>:18904/v1
export LLM_JUDGE_BASE=http://<judge-host>:18901/v1
for ds in visual_probe deepeyes; do
  python logt_recipe/data_preprocess/avg_at_k.py --dataset $ds --task_type sample
  python logt_recipe/data_preprocess/avg_at_k.py --dataset $ds --task_type judge
done

# 3. Convert to parquet
P=logt_recipe/data_preprocess
python $P/visual_probe_train_w_tool.py
python $P/deepeyes_w_tool.py
for tag in Easy Medium Hard; do python $P/visual_probe_test_w_tool.py --tag $tag; done
python $P/vstar_w_tool.py
for tag in 4k 8k; do python $P/hrbench_w_tool.py --tag $tag; done
```

### Training

| Variable | Default | Description |
| -------- | ------- | ----------- |
| `HF_MODEL_PATH` | (required) | Local folder of the SFT checkpoint |
| `LLM_JUDGE_BASE` | `http://0.0.0.0:18901/v1` | Judge server URL |
| `DATA_ROOT` | `verl/data` | Preprocessed data |
| `CKPT_ROOT` | `verl/checkpoints` | Checkpoint folder |
| `n_nodes` | `1` | Number of 8-GPU nodes |
| `freeze_vision` | `False` | Freeze the vision tower |

Start the judge (`vllm serve openai/gpt-oss-120b --port 18901 --tensor-parallel-size 4`) and run `wandb login` first.

```bash
export HF_MODEL_PATH=/path/to/logt-sft-checkpoint
export LLM_JUDGE_BASE=http://<judge-host>:18901/v1

# Single node
bash logt_recipe/scripts/logt_rl.sh local

# Ray cluster at localhost:8265 (DATA_ROOT and CKPT_ROOT must be absolute paths shared by all nodes)
bash logt_recipe/scripts/logt_rl.sh

# SLURM: starts Ray and serves the judge on the last node
salloc --nodes=3 --gres=gpu:8 --ntasks-per-node=8 --cpus-per-task=8 --time=30:00:00
bash logt_recipe/scripts/launch_7b_w_jobid.sh $SLURM_JOB_ID logt_recipe/scripts/logt_rl.sh tool False
```

The SLURM launcher's arguments are `<job_id> <entrypoint> [sys_prompt=tool] [freeze_vision=False] [judge=on|off]`. With `off`, set `LLM_JUDGE_BASE` to a running judge. Checkpoints are saved to `$CKPT_ROOT/verl_rl/<experiment>/`.

---

## Step 4: Evaluation

`eval/` evaluates on V\* Bench, VisualProbe, HR-Bench and MME-RealWorld-Lite. Run every command below from `eval/`.

### Setup

```bash
pip install vllm qwen-vl-utils openai requests numpy datasets huggingface_hub pillow tqdm
```

### Models

| Model | Checkpoint | `--crop_from_original` |
| ----- | ---------- | ---------------------- |
| LogT-SFT | [yanjunfu/LogT-SFT](https://huggingface.co/yanjunfu/LogT-SFT) | do not set |
| LogT-RL | [yanjunfu/LogT-RL](https://huggingface.co/yanjunfu/LogT-RL) | set |

### Data

Benchmarks are read from `$DATA_ROOT` (default `verl/data`). Skip any download already done for RL.

| `--bench_name` | `--tag` | Folder under `$DATA_ROOT` |
| -------------- | ------- | ------------------------- |
| `vstar` | | `vstar_bench` |
| `visual_probe` | `Easy`, `Medium`, `Hard` | `VisualProbe_<tag>` |
| `hrbench` | `4k`, `8k` | `hrbench/hrbench_<tag>` |
| `mme` | | `MME-RealWorld-Lite/data` |

```bash
D=${DATA_ROOT:-../verl/data}
hf download craigwu/vstar_bench --repo-type dataset --local-dir $D/vstar_bench
for tag in Easy Medium Hard; do
  hf download Mini-o3/VisualProbe_$tag --repo-type dataset --local-dir $D/VisualProbe_$tag
done
hf download yifanzhang114/MME-RealWorld-Lite --repo-type dataset --local-dir $D/MME-RealWorld-Lite
unzip -q $D/MME-RealWorld-Lite/data.zip -d $D/MME-RealWorld-Lite

for res in 4k 8k; do python data_preprocess/hrbench.py --resolution $res; done
for d in easy medium hard; do python data_preprocess/visual_probe.py --difficulty $d; done
python data_preprocess/mme.py
```

### Inference

```bash
# LogT-RL
python logt_vllm_inference.py --model_path yanjunfu/LogT-RL --crop_from_original \
    --bench_name visual_probe --tag Hard --save_dir results/logt-rl --multi_gpu

# LogT-SFT
python logt_vllm_inference.py --model_path yanjunfu/LogT-SFT \
    --bench_name visual_probe --tag Hard --save_dir results/logt-sft --multi_gpu
```

Results go to `<save_dir>[_use_original]_<bench_name>[_<tag>]/`, e.g. `results/logt-rl_use_original_visual_probe_hard/`. Run with `--help` for other options.

### Scoring

Start a judge server (e.g. `vllm serve openai/gpt-oss-120b --port 18901 --tensor-parallel-size 4`), then:

```bash
python judge_result.py --save_dir results/logt-rl_use_original_visual_probe_hard \
    --bench_name visual_probe --tag Hard --api_url http://<judge-host>:18901/v1 --num_workers 16
```

The accuracy is printed and saved to `final_acc.json` in the same folder.

## Results

Greedy pass@1 accuracy (%) on V\*, VisualProbe, HR-Bench and MME-RealWorld-Lite. LogT-SFT and LogT-RL are based on Qwen2.5-VL-7B.

<table>
  <thead>
    <tr><th rowspan="2" align="left">Model</th><th colspan="2">Data</th><th rowspan="2">V*</th><th colspan="3">VisualProbe</th><th colspan="2">HR-Bench</th><th rowspan="2">MME-RW<br>Lite</th><th rowspan="2">Mean</th></tr>
    <tr><th>SFT</th><th>RL</th><th>Easy</th><th>Medium</th><th>Hard</th><th>4K</th><th>8K</th></tr>
  </thead>
  <tbody>
    <tr><td colspan="11"><i>Proprietary models</i></td></tr>
    <tr><td>GPT-4o</td><td align="center">—</td><td align="center">—</td><td align="center">66.00</td><td align="center">47.50</td><td align="center">15.40</td><td align="center">11.20</td><td align="center">59.00</td><td align="center">55.50</td><td align="center">46.40</td><td align="center">43.00</td></tr>
    <tr><td>o3</td><td align="center">—</td><td align="center">—</td><td align="center">95.70</td><td align="center">69.50</td><td align="center">47.01</td><td align="center">32.08</td><td align="center">—</td><td align="center">—</td><td align="center">—</td><td align="center">—</td></tr>
    <tr><td colspan="11"><i>Open models without tools</i></td></tr>
    <tr><td>Qwen2.5-VL-7B</td><td align="center">—</td><td align="center">—</td><td align="center">79.58</td><td align="center">41.81</td><td align="center">23.13</td><td align="center">19.81</td><td align="center">72.38</td><td align="center">66.25</td><td align="center">48.46</td><td align="center">50.20</td></tr>
    <tr><td>Qwen2.5-VL-72B</td><td align="center">—</td><td align="center">—</td><td align="center">79.06</td><td align="center">39.72</td><td align="center">32.09</td><td align="center">28.30</td><td align="center"><b>76.25</b></td><td align="center">73.00</td><td align="center">50.13</td><td align="center">54.08</td></tr>
    <tr><td colspan="11"><i>Open SFT models with tools</i></td></tr>
    <tr><td>Pixel Reasoner-SFT</td><td align="center">4k</td><td align="center">0</td><td align="center">74.87</td><td align="center">49.65</td><td align="center">18.66</td><td align="center">20.75</td><td align="center">64.75</td><td align="center">59.88</td><td align="center">47.06</td><td align="center">47.95</td></tr>
    <tr><td>Chain-of-Focus-SFT</td><td align="center">5.4k</td><td align="center">0</td><td align="center">83.77</td><td align="center">53.90</td><td align="center">27.61</td><td align="center">34.91</td><td align="center">71.50</td><td align="center">65.25</td><td align="center">48.05</td><td align="center">55.00</td></tr>
    <tr><td>Mini-o3-SFT</td><td align="center">7.3k</td><td align="center">0</td><td align="center">64.40</td><td align="center">32.62</td><td align="center">28.73</td><td align="center">14.15</td><td align="center">53.75</td><td align="center">51.75</td><td align="center">38.56</td><td align="center">40.57</td></tr>
    <tr><td><b>LogT-SFT</b></td><td align="center">4k</td><td align="center">0</td><td align="center">85.34</td><td align="center">61.70</td><td align="center">34.70</td><td align="center">36.79</td><td align="center">71.50</td><td align="center">67.25</td><td align="center">43.93</td><td align="center">57.32</td></tr>
    <tr><td><b>LogT-SFT</b></td><td align="center">5.4k</td><td align="center">0</td><td align="center">85.86</td><td align="center">60.99</td><td align="center">38.06</td><td align="center">37.74</td><td align="center">72.25</td><td align="center">70.62</td><td align="center">48.15</td><td align="center">59.10</td></tr>
    <tr><td><b>LogT-SFT</b></td><td align="center">7.1k</td><td align="center">0</td><td align="center">87.43</td><td align="center">60.99</td><td align="center">41.04</td><td align="center">39.62</td><td align="center">72.00</td><td align="center">70.12</td><td align="center">45.96</td><td align="center">59.59</td></tr>
    <tr><td colspan="11"><i>Open RL models with tools</i></td></tr>
    <tr><td>Pixel Reasoner-RL</td><td align="center">4k</td><td align="center">7k</td><td align="center">81.68</td><td align="center">58.87</td><td align="center">24.25</td><td align="center">26.42</td><td align="center">73.00</td><td align="center">67.38</td><td align="center">52.42</td><td align="center">54.86</td></tr>
    <tr><td>Chain-of-Focus-RL</td><td align="center">5.4k</td><td align="center">8.9k</td><td align="center">83.25</td><td align="center">55.32</td><td align="center">28.36</td><td align="center">36.79</td><td align="center">72.50</td><td align="center">65.88</td><td align="center">48.83</td><td align="center">55.85</td></tr>
    <tr><td>DeepEyes-RL</td><td align="center">0</td><td align="center">47k</td><td align="center">83.25</td><td align="center">62.41</td><td align="center">27.99</td><td align="center">30.19</td><td align="center">74.62</td><td align="center">69.50</td><td align="center"><b>53.47</b></td><td align="center">57.35</td></tr>
    <tr><td>Li et al.</td><td align="center">4k</td><td align="center">7k</td><td align="center">85.86</td><td align="center">—</td><td align="center">—</td><td align="center">—</td><td align="center">73.40</td><td align="center">66.60</td><td align="center">—</td><td align="center">—</td></tr>
    <tr><td>Mini-o3-RL</td><td align="center">7.3k</td><td align="center">9.7k</td><td align="center">89.53</td><td align="center">51.77</td><td align="center">45.15</td><td align="center">36.79</td><td align="center">71.25</td><td align="center">66.62</td><td align="center">42.73</td><td align="center">57.69</td></tr>
    <tr><td><b>LogT-RL</b></td><td align="center">7.1k</td><td align="center">6.4k</td><td align="center"><b>92.15</b></td><td align="center"><b>70.92</b></td><td align="center"><b>52.24</b></td><td align="center"><b>51.89</b></td><td align="center">76.12</td><td align="center"><b>74.62</b></td><td align="center">53.00</td><td align="center"><b>67.28</b></td></tr>
    <tr><td colspan="3"><i>Δ vs. best prior</i></td><td align="center">+2.62</td><td align="center">+8.51</td><td align="center">+7.09</td><td align="center">+15.10</td><td align="center">+1.50</td><td align="center">+5.12</td><td align="center">−0.47</td><td align="center">+9.59</td></tr>
    <tr><td colspan="3"><i>Δ vs. Qwen2.5-VL-7B</i></td><td align="center">+12.57</td><td align="center">+29.11</td><td align="center">+29.11</td><td align="center">+32.08</td><td align="center">+3.74</td><td align="center">+8.37</td><td align="center">+4.54</td><td align="center">+17.08</td></tr>
  </tbody>
</table>

Data gives the number of SFT and RL training examples. **Bold** numbers mark the best open model in each column; — marks an unavailable value. The mean weights all seven test sets equally. The Δ rows compare LogT-RL with the best prior open RL model in each column and with Qwen2.5-VL-7B.

<table>
  <tr>
    <td width="50%"><img src="assets/result_highlights.png" alt="Mean accuracy versus training data"></td>
    <td width="50%"><img src="assets/tool_efficiency.png" alt="Mean accuracy versus tool calls"></td>
  </tr>
  <tr>
    <td><b>Less data, less compute.</b> With 5.4k examples and 25.6 A100 GPU-hours, LogT-SFT reaches 59.10%. Mini-o3-RL uses 17k examples and more than 3,100 GPU-hours to reach 57.69%.</td>
    <td><b>Fewer zoom-ins.</b> Mini-o3-RL averages 4.3 tool calls per question, 2.7× as many as LogT-SFT and 2.3× as many as LogT-RL.</td>
  </tr>
</table>

- **More accurate crops.** On V\*, 94.21% of LogT-RL responses that need a tool include a crop covering at least 80% of the target box (72.09% for LogT-SFT).
- **Preferred by humans.** Three annotators compared reasoning traces on 100 random V\* questions and preferred LogT-RL in 59% of judgments (14% ties).
- **Transfers to other backbones.** Fine-tuning InternVL3.5-8B on the same 7.1k examples raises its mean accuracy from 37.33% to 51.33%, with gains on all seven test sets.

See the [project page](https://dynamite321.github.io/logt/) and the [paper](https://arxiv.org/abs/2611.19200) for ablations and case studies.

## Acknowledgement

This repository builds on the following open-source projects:

- [LLaMA-Factory](https://github.com/hiyouga/LLaMA-Factory) — SFT training (`LLaMA-Factory/`)
- [verl](https://github.com/volcengine/verl) — RL training (`verl/`)
- [vLLM](https://github.com/vllm-project/vllm) — model serving for data generation, judging and evaluation
- [Qwen2.5-VL](https://github.com/QwenLM/Qwen2.5-VL) and [InternVL](https://github.com/OpenGVLab/InternVL) — base models
- [Segment Anything (SA-1B)](https://ai.meta.com/datasets/segment-anything/) — source images for the SFT data
- [Mini-o3](https://github.com/Mini-o3/Mini-o3) — VisualProbe benchmark and RL training data
- [DeepEyes](https://github.com/Visual-Agent/DeepEyes) — RL training data
- [V\* Bench](https://github.com/penghao-wu/vstar), [HR-Bench](https://github.com/DreamMr/HR-Bench) and [MME-RealWorld](https://github.com/yfzhang114/MME-RealWorld) — evaluation benchmarks

## Citation

If you find LogT useful, please cite:

```bibtex
@inproceedings{
  fu2026logt,
  title={LogT: Logically Think with Images for Visual Search},
  author={Yanjun Fu and Quanzeng You and Jiadong Guo and Yujie Lu and Sai Charitha Akula and Haiping Wu and Miao Liu and Sanghamitra Dutta and Lu Yuan},
  booktitle={The Fortieth Annual Conference on Neural Information Processing Systems},
  year={2026}
}
```

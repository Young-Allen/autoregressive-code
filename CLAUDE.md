# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

This is an autoregressive design-to-code project that trains fine-grained HTML/CSS generators from web page snapshots using Qwen models. The system learns to generate web frontend code by:
1. Using the WebSight dataset (web page screenshots + corresponding HTML/CSS)
2. Applying a data washing pipeline that parses HTML/CSS into semantic blocks
3. Fine-tuning Qwen code models with LoRA and DeepSpeed ZeRO-3

## Common Commands

### Download models and datasets
```bash
# Downloads Qwen2.5-Coder-14B-Instruct and WebSight dataset
python download.py
```

### Prepare SFT training data
```bash
# Wash WebSight dataset into training examples
python wash_dataset.py --local_dir /mnt/d/datasets/WebSight --out_dir ./sft_data --max_samples 200
```

### Launch distributed training (4 GPUs)
```bash
# Activate conda environment first:
source /mnt/d/Anaconda/etc/profile.d/condaconda activate happy-llm

# Launch training:
bash launch_train.sh
```

### Training via DeepSpeed directly
```bash
deepspeed --num_gpus=4 train.py \
    --model_name_or_path /mnt/d/models/Qwen3-Coder-30B-A3B-Instruct \
    --dataset_path /mnt/d/datasets/WebSight/data \
    --output_dir ./output/qwen3-websight-lora \
    --deepspeed_config ./deepspeed_config.json \
    --num_train_epochs 3 \
    --per_device_train_batch_size 1 \
    --gradient_accumulation_steps 8 \
    --learning_rate 2e-4 \
    --max_seq_length 4096 \
    --lora_r 16 \
    --lora_alpha 32
```

### Install dependencies
```bash
pip install -r requirements.txt
```

## Architecture

### Training Pipeline (`train.py`)
- Uses `trl.SFTTrainer` for supervised fine-tuning
- LoRA fine-tuning with target modules: `q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj`
- DeepSpeed ZeRO-3 for distributed training with BF16 mixed precision
- WebSight data loading from parquet files with caching at `/mnt/d/datasets/cache/huggingface`

### Data Washing Pipeline (`wash_dataset.py`)
The data washing process transforms raw WebSight HTML/CSS into autoregressive training examples:

1. **HTML Parsing**: `extract_style_and_body()` extracts `<style>` content and `<body>` markup
2. **Block Segmentation**: `build_blocks()` intelligently splits pages into semantic blocks (header, hero, features, cards, pricing, footer, etc.)
3. **Quality Filtering**: `page_quality_ok()` removes low-quality pages (too few blocks, too short, etc.)
4. **SOT Sample Construction**: `build_sft_examples_from_manifest()` creates training samples for autoregressive generation

Each training sample contains:
- `instruction`: "Generate the next frontend block."
- `input`: Page metadata (page type, layout summary, global style, previous blocks)
- `output`: The HTML markup for the next block to generate

### DeepSpeed Configuration (`deepspeed_config.json`)
- ZeRO-3 optimization stage with contiguous gradients
- BF16 mixed precision (auto-detected)
- Gradient accumulation and clipping set to "auto"
- No offloading (device: "none")

### Dataset Structure
- WebSight dataset stored in parquet files at `/mnt/d/datasets/WebSight/data/`
- Processed SFT data output to `./sft_data/`:
  - `page_manifest.jsonl`: Page-level metadata and blocks
  - `train.jsonl`: Individual SFT training samples

### Environment Setup
The project expects:
- Conda environment: `happy-llm`
- Models path: `/mnt/d/models/` (Qwen2.5-Coder-14B-Instruct, Qwen3-Coder-30B-A3B-Instruct)
- Datasets path: `/mnt/d/datasets/` (WebSight)
- Proxy for HF downloads: `http://172.31.179.177:4780`

### Jupyter Notebooks
- `inference.ipynb`: Model inference examples and testing
- `pretrain.ipynb`: Pretraining pipeline examples (not actively used)

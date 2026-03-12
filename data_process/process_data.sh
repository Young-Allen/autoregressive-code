#!/bin/bash

# 激活 conda 环境
conda activate happy-llm

# 获取脚本所在目录
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(dirname "$SCRIPT_DIR")"

# 1. 运行双阶段提取器 (产出 skeleton_rollout_train.jsonl 和 container_refine_train.jsonl)
echo "🚀 开始提取 WebSight 数据..."
cd "$PROJECT_ROOT"
python data_process/websight_dual_dataset_builder.py \
  --local_dir /mnt/d/datasets/WebSight \
  --out_dir ./sft_data \
  --max_samples 5000

# 2. 清洗 Stage 1: 骨架推演数据 (防复读机、规范检查)
echo "🧹 开始清洗 Stage 1 (Rollout) 数据..."
python data_process/filter_rollout_dataset.py \
    --input_path ./sft_data/skeleton_rollout_train.jsonl \
    --output_path ./sft_data/skeleton_rollout_train_filtered.jsonl \
    --rejected_path ./sft_data/skeleton_rollout_train_rejected.jsonl

# 3. 清洗 Stage 2: 容器填充数据 (仅仅去皮 <html><body> 包裹)
echo "🧼 开始清洗 Stage 2 (Refine) 数据..."
python data_process/filter_refine_dataset.py \
    --input_path ./sft_data/container_refine_train.jsonl \
    --output_path ./sft_data/container_refine_train_filtered.jsonl

echo "✅ 所有数据处理完毕！"
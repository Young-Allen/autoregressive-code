#!/bin/bash

# 激活 conda 环境
source /mnt/d/Anaconda/etc/profile.d/conda.sh
conda activate happy-llm

# 设置使用前4张 GPU 卡
export CUDA_VISIBLE_DEVICES=0,1,2,3

# 设置环境变量
export NCCL_P2P_DISABLE=1  # 禁用 P2P 通信（某些多 GPU 系统需要）
export NCCL_IB_DISABLE=1   # 禁用 InfiniBand（如果不需要）

# DeepSpeed 启动命令
deepspeed --num_gpus=4 \
    train.py \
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


deepspeed --num_gpus 8 train_stage2_scaffold_to_full.py --config configs/stage2_scaffold_to_full.yaml
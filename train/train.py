"""
4卡并行微调 Qwen3-Coder-30B-A3B-Instruct 脚本
使用 DeepSpeed ZeRO-2 + BF16
"""

import os
from dataclasses import dataclass, field
from typing import Optional

import torch
from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForCausalLM, TrainingArguments
from peft import LoraConfig
from trl import SFTTrainer
from transformers import HfArgumentParser


@dataclass
class ScriptArguments:
    """训练配置参数"""
    model_name_or_path: str = field(
        default="/mnt/d/models/Qwen3-Coder-30B-A3B-Instruct",
        metadata={"help": "基础模型路径"}
    )
    dataset_path: str = field(
        default="/mnt/d/datasets/WebSight/data",
        metadata={"help": "WebSight 数据集路径"}
    )
    output_dir: str = field(
        default="./output/qwen3-websight-lora",
        metadata={"help": "输出目录"}
    )
    deepspeed_config: str = field(
        default="./deepspeed_config.json",
        metadata={"help": "DeepSpeed 配置文件"}
    )
    # 训练超参数
    num_train_epochs: int = field(
        default=3,
        metadata={"help": "训练轮数"}
    )
    per_device_train_batch_size: int = field(
        default=1,
        metadata={"help": "每张卡的 batch size"}
    )
    gradient_accumulation_steps: int = field(
        default=8,
        metadata={"help": "梯度累积步数"}
    )
    learning_rate: float = field(
        default=2e-4,
        metadata={"help": "学习率"}
    )
    warmup_steps: int = field(
        default=100,
        metadata={"help": "预热步数"}
    )
    max_seq_length: int = field(
        default=4096,
        metadata={"help": "最大序列长度"}
    )
    logging_steps: int = field(
        default=10,
        metadata={"help": "日志输出步数"}
    )
    save_steps: int = field(
        default=500,
        metadata={"help": "保存模型步数"}
    )
    # LoRA 参数
    lora_r: int = field(
        default=16,
        metadata={"help": "LoRA rank"}
    )
    lora_alpha: int = field(
        default=32,
        metadata={"help": "LoRA alpha"}
    )
    lora_dropout: float = field(
        default=0.05,
        metadata={"help": "LoRA dropout"}
    )


def formatting_prompts_func(example):
    """
    格式化 WebSight 数据样本

    WebSight 数据集结构:
    - image: 网页截图（PNG二进制 + 路径）
    - text: HTML/CSS 代码（完整的网页代码，包含内联样式）

    训练目标：让模型学习生成高质量的 HTML/CSS 代码
    """
    # 提取 HTML/CSS 代码
    html_css_code = example.get("text", "")

    # 简单的数据清洗：去除多余的空行和空白
    html_css_code = "\n".join([line for line in html_css_code.split("\n") if line.strip()])

    # 构建训练样本的提示词
    # 方式1：简单的代码补全任务 - 模型学习生成完整的 HTML/CSS
    prompt = f"""生成以下网页的完整 HTML 和 CSS 代码：

"""

    # 方式2：基于描述的代码生成（如果有设计描述的话）
    # 由于 WebSight 没有提供设计描述，我们使用前半部分代码作为提示
    # 让模型学习补全剩余部分

    # 这里采用方式1：将完整的 HTML/CSS 代码作为目标输出
    # SFTTrainer 会自动将 prompt + target 作为训练样本

    return {
        "text": html_css_code  # 直接使用完整的代码作为训练目标
    }


def main():
    parser = HfArgumentParser(ScriptArguments)
    script_args = parser.parse_args_into_dataclasses()[0]

    print(f"🚀 开始训练: {script_args.model_name_or_path}")
    print(f"📊 数据集路径: {script_args.dataset_path}")
    print(f"💾 输出目录: {script_args.output_dir}")

    # 1. 加载 Tokenizer
    print("\n📝 加载 Tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(
        script_args.model_name_or_path,
        trust_remote_code=True,
    )
    tokenizer.pad_token = tokenizer.eos_token  # 设置 pad token

    # 2. 加载数据集
    print("\n📂 加载数据集...")

    # 获取所有 parquet 文件
    from pathlib import Path
    data_dir = Path(script_args.dataset_path)
    parquet_files = sorted(data_dir.glob("*.parquet"))

    # 按划分分组
    data_files = {"train": [str(f) for f in parquet_files[:50]]}  # 取前50个文件作为训练集

    print(f"找到 {len(data_files['train'])} 个训练文件")

    # 指定缓存目录到有空间的磁盘
    cache_dir = "/mnt/d/datasets/cache/huggingface"

    dataset = load_dataset(
        "parquet",
        data_files=data_files,
        cache_dir=cache_dir
    )
    print(f"使用缓存目录: {cache_dir}")

    # 应用格式化函数
    dataset = dataset.map(formatting_prompts_func, remove_columns=dataset["train"].column_names)

    # 3. 配置 LoRA
    print("\n⚙️  配置 LoRA...")
    lora_config = LoraConfig(
        r=script_args.lora_r,
        lora_alpha=script_args.lora_alpha,
        lora_dropout=script_args.lora_dropout,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        task_type="CAUSAL_LM",
        bias="none",
    )

    # 4. 配置训练参数
    training_args = TrainingArguments(
        output_dir=script_args.output_dir,
        num_train_epochs=script_args.num_train_epochs,
        per_device_train_batch_size=script_args.per_device_train_batch_size,
        gradient_accumulation_steps=script_args.gradient_accumulation_steps,
        learning_rate=script_args.learning_rate,
        warmup_steps=script_args.warmup_steps,
        logging_steps=script_args.logging_steps,
        save_steps=script_args.save_steps,
        save_total_limit=3,
        bf16=True,
        fp16=False,
        max_grad_norm=1.0,
        weight_decay=0.01,
        ddp_find_unused_parameters=False,
        remove_unused_columns=False,
        report_to=["tensorboard"],
        run_name=f"qwen3-websight-lora",
    )

    # 5. 初始化 Trainer
    print("\n🎯 初始化 Trainer...")
    trainer = SFTTrainer(
        model=script_args.model_name_or_path,
        tokenizer=tokenizer,
        args=training_args,
        train_dataset=dataset["train"],
        peft_config=lora_config,
        dataset_text_field="text",
        max_seq_length=script_args.max_seq_length,
        packing=True,  # 自动打包多个样本
    )

    # 6. 开始训练
    print("\n🚀 开始训练...")
    trainer.train()

    # 7. 保存模型
    print("\n💾 保存模型...")
    trainer.save_model(script_args.output_dir)
    tokenizer.save_pretrained(script_args.output_dir)

    print(f"\n✅ 训练完成！模型已保存到: {script_args.output_dir}")


if __name__ == "__main__":
    main()

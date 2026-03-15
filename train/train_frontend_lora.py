import os
import json
import shutil
import argparse
from pathlib import Path

import yaml


def load_yaml(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def set_cache_env(cfg: dict) -> None:
    os.environ["HF_DATASETS_CACHE"] = cfg["paths"]["hf_datasets_cache"]
    os.environ["HF_HUB_CACHE"] = cfg["paths"]["hf_hub_cache"]
    os.environ["TRANSFORMERS_CACHE"] = cfg["paths"]["transformers_cache"]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config",
        type=str,
        default="configs/frontend_lora_skeleton.yaml",
        help="Path to YAML config file."
    )
    parser.add_argument(
        "--local_rank",
        type=int,
        default=-1,
        help="Local rank passed by DeepSpeed launcher."
    )
    args = parser.parse_args()

    cfg = load_yaml(args.config)
    set_cache_env(cfg)

    import torch
    from datasets import load_dataset
    from modelscope import AutoTokenizer
    from peft import LoraConfig, TaskType, get_peft_model
    from swanlab.integration.transformers import SwanLabCallback
    from transformers import (
        AutoModelForCausalLM,
        TrainingArguments,
        Trainer,
        set_seed,
    )
    import swanlab

    set_seed(cfg["experiment"]["seed"])

    model_id = cfg["paths"]["model_id"]
    dataset_path = cfg["paths"]["dataset_path"]
    output_dir = cfg["paths"]["output_dir"]
    max_length = cfg["data"]["max_length"]
    num_proc = cfg["data"]["num_proc"]
    validation_size = cfg["data"]["validation_size"]
    system_prompt = cfg["prompt"]["system_prompt"]

    Path(output_dir).mkdir(parents=True, exist_ok=True)
    shutil.copy2(args.config, os.path.join(output_dir, "used_config.yaml"))

    dtype_map = {
        "bfloat16": torch.bfloat16,
        "float16": torch.float16,
        "float32": torch.float32,
    }
    model_dtype = dtype_map[cfg["model"]["dtype"]]

    print("正在加载模型与分词器...")
    tokenizer = AutoTokenizer.from_pretrained(
        model_id,
        use_fast=cfg["tokenizer"]["use_fast"],
        trust_remote_code=cfg["tokenizer"]["trust_remote_code"],
    )

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = cfg["tokenizer"]["padding_side"]

    def build_prompt_text(example):
        user_content = f"{example['instruction']}\n\n{example['input']}"
        prompt_text = (
            f"<|im_start|>system\n{system_prompt}<|im_end|>\n"
            f"<|im_start|>user\n{user_content}<|im_end|>\n"
            f"<|im_start|>assistant\n"
        )
        return prompt_text

    def process_func(example):
        assistant_content = example["output"]
        prompt_text = build_prompt_text(example)

        instruction_tokens = tokenizer(
            prompt_text,
            add_special_tokens=False,
        )
        response_tokens = tokenizer(
            f"{assistant_content}<|im_end|>",
            add_special_tokens=False,
        )

        prompt_len = len(instruction_tokens["input_ids"])
        response_len = len(response_tokens["input_ids"])

        input_ids = instruction_tokens["input_ids"] + response_tokens["input_ids"]
        attention_mask = (
            instruction_tokens["attention_mask"] + response_tokens["attention_mask"]
        )
        labels = [-100] * prompt_len + response_tokens["input_ids"]

        total_len_before_trunc = len(input_ids)

        if len(input_ids) > max_length:
            input_ids = input_ids[:max_length]
            attention_mask = attention_mask[:max_length]
            labels = labels[:max_length]

        kept_response_len = sum(1 for x in labels if x != -100)

        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": labels,
            "prompt_len": prompt_len,
            "response_len": response_len,
            "total_len_before_trunc": total_len_before_trunc,
            "kept_response_len": kept_response_len,
        }

    def causal_lm_collator(features):
        max_len_in_batch = max(len(f["input_ids"]) for f in features)

        batch_input_ids = []
        batch_attention_mask = []
        batch_labels = []

        for f in features:
            seq_len = len(f["input_ids"])
            pad_len = max_len_in_batch - seq_len

            batch_input_ids.append(
                f["input_ids"] + [tokenizer.pad_token_id] * pad_len
            )
            batch_attention_mask.append(
                f["attention_mask"] + [0] * pad_len
            )
            batch_labels.append(
                f["labels"] + [-100] * pad_len
            )

        return {
            "input_ids": torch.tensor(batch_input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(batch_attention_mask, dtype=torch.long),
            "labels": torch.tensor(batch_labels, dtype=torch.long),
        }

    def print_length_stats(dataset, name="train"):
        prompt_lens = [x["prompt_len"] for x in dataset]
        response_lens = [x["response_len"] for x in dataset]
        total_lens = [x["total_len_before_trunc"] for x in dataset]
        kept_response_lens = [x["kept_response_len"] for x in dataset]

        def avg(xs):
            return sum(xs) / len(xs) if xs else 0.0

        print(f"\n===== {name} stats =====")
        print(f"num samples: {len(dataset)}")
        print(
            f"prompt_len avg/min/max: "
            f"{avg(prompt_lens):.2f} / {min(prompt_lens)} / {max(prompt_lens)}"
        )
        print(
            f"response_len avg/min/max: "
            f"{avg(response_lens):.2f} / {min(response_lens)} / {max(response_lens)}"
        )
        print(
            f"total_len avg/min/max: "
            f"{avg(total_lens):.2f} / {min(total_lens)} / {max(total_lens)}"
        )
        print(
            f"kept_response_len avg/min/max: "
            f"{avg(kept_response_lens):.2f} / {min(kept_response_lens)} / {max(kept_response_lens)}"
        )

        n = len(kept_response_lens)
        small_8 = sum(1 for x in kept_response_lens if x < 8)
        small_16 = sum(1 for x in kept_response_lens if x < 16)
        small_32 = sum(1 for x in kept_response_lens if x < 32)
        zero = sum(1 for x in kept_response_lens if x == 0)
        full_cut = sum(1 for x in total_lens if x > max_length)

        print(f"truncated samples: {full_cut} ({full_cut / n * 100:.2f}%)")
        print(f"kept_response_len == 0: {zero} ({zero / n * 100:.2f}%)")
        print(f"kept_response_len < 8 : {small_8} ({small_8 / n * 100:.2f}%)")
        print(f"kept_response_len < 16: {small_16} ({small_16 / n * 100:.2f}%)")
        print(f"kept_response_len < 32: {small_32} ({small_32 / n * 100:.2f}%)")

    def print_decoded_samples(raw_dataset, tokenized_dataset, num_samples=3):
        print("\n===== Decoded sample check =====")
        for i in range(min(num_samples, len(raw_dataset))):
            raw_ex = raw_dataset[i]
            tok_ex = tokenized_dataset[i]

            prompt_text = build_prompt_text(raw_ex)
            label_ids = [x for x in tok_ex["labels"] if x != -100]
            label_text = tokenizer.decode(label_ids, skip_special_tokens=False)

            full_ids = tok_ex["input_ids"]
            full_text = tokenizer.decode(full_ids, skip_special_tokens=False)

            print(f"\n----- Sample {i} -----")
            print("[Prompt text]")
            print(prompt_text[:2000])

            print("\n[Gold response text from labels]")
            print(label_text[:2000])

            print("\n[Decoded full tokenized text]")
            print(full_text[:3000])

            print("\n[Lengths]")
            print({
                "prompt_len": tok_ex["prompt_len"],
                "response_len": tok_ex["response_len"],
                "total_len_before_trunc": tok_ex["total_len_before_trunc"],
                "kept_response_len": tok_ex["kept_response_len"],
            })

    print("正在加载 base model...")
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        dtype=model_dtype,
        trust_remote_code=cfg["model"]["trust_remote_code"],
    )
    model.enable_input_require_grads()

    print("正在读取并处理数据集...")
    raw_dataset = load_dataset(
        "json",
        data_files=dataset_path,
        split="train",
        cache_dir=cfg["paths"]["hf_datasets_cache"],
    )

    if validation_size > 0:
        split_dataset = raw_dataset.train_test_split(
            test_size=validation_size,
            seed=cfg["experiment"]["seed"],
        )
        raw_train_dataset = split_dataset["train"]
        raw_eval_dataset = split_dataset["test"]
    else:
        raw_train_dataset = raw_dataset
        raw_eval_dataset = None

    train_dataset = raw_train_dataset.map(
        process_func,
        remove_columns=raw_dataset.column_names,
        num_proc=num_proc,
        desc="Tokenizing train dataset",
    )

    eval_dataset = None
    if raw_eval_dataset is not None:
        eval_dataset = raw_eval_dataset.map(
            process_func,
            remove_columns=raw_dataset.column_names,
            num_proc=num_proc,
            desc="Tokenizing eval dataset",
        )

    print_length_stats(train_dataset, "train")
    if eval_dataset is not None:
        print_length_stats(eval_dataset, "eval")

    print_decoded_samples(raw_train_dataset, train_dataset, num_samples=3)

    # 保存长度统计结果
    stats_summary = {
        "max_length": max_length,
        "num_raw_train_examples": len(raw_train_dataset),
        "num_raw_eval_examples": len(raw_eval_dataset) if raw_eval_dataset is not None else 0,
        "num_train_examples": len(train_dataset),
        "num_eval_examples": len(eval_dataset) if eval_dataset is not None else 0,
    }
    with open(os.path.join(output_dir, "run_summary.json"), "w", encoding="utf-8") as f:
        json.dump(stats_summary, f, ensure_ascii=False, indent=2)

    lora_task_type = getattr(TaskType, cfg["lora"]["task_type"])
    peft_config = LoraConfig(
        task_type=lora_task_type,
        target_modules=cfg["lora"]["target_modules"],
        inference_mode=cfg["lora"]["inference_mode"],
        r=cfg["lora"]["r"],
        lora_alpha=cfg["lora"]["lora_alpha"],
        lora_dropout=cfg["lora"]["lora_dropout"],
    )

    model = get_peft_model(model, peft_config)
    model.print_trainable_parameters()

    train_cfg = cfg["train"]

    training_args = TrainingArguments(
        output_dir=output_dir,
        per_device_train_batch_size=train_cfg["per_device_train_batch_size"],
        per_device_eval_batch_size=train_cfg["per_device_eval_batch_size"],
        gradient_accumulation_steps=train_cfg["gradient_accumulation_steps"],
        num_train_epochs=train_cfg["num_train_epochs"],
        learning_rate=train_cfg["learning_rate"],
        logging_steps=train_cfg["logging_steps"],
        save_steps=train_cfg["save_steps"],
        eval_steps=train_cfg["eval_steps"],
        lr_scheduler_type=train_cfg["lr_scheduler_type"],
        warmup_steps=train_cfg["warmup_steps"],
        gradient_checkpointing=train_cfg["gradient_checkpointing"],
        bf16=train_cfg["bf16"],
        fp16=train_cfg["fp16"],
        report_to=train_cfg["report_to"],
        remove_unused_columns=train_cfg["remove_unused_columns"],
        ddp_find_unused_parameters=train_cfg["ddp_find_unused_parameters"],
        dataloader_num_workers=train_cfg["dataloader_num_workers"],
        save_strategy="steps",
        eval_strategy="steps" if eval_dataset is not None else "no",
        logging_strategy="steps",
        deepspeed=cfg["deepspeed"]["config_path"],   # 新增这一行
    )

    callbacks = []
    if cfg["swanlab"]["enabled"]:
        swanlab_callback = SwanLabCallback(
            project=cfg["swanlab"]["project"],
            experiment_name=cfg["swanlab"]["experiment_name"],
            config={
                "model_id": model_id,
                "dataset_path": dataset_path,
                "output_dir": output_dir,
                "dataset_name": cfg["swanlab"]["dataset_name"],
                "max_length": max_length,
                "validation_size": validation_size,
                "lora": cfg["lora"],
                "train": cfg["train"],
                "prompt": cfg["prompt"],
            },
        )
        callbacks.append(swanlab_callback)

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        data_collator=causal_lm_collator,
        callbacks=callbacks,
    )

    print("🚀 开始训练...")
    trainer.train()

    print("💾 保存最终模型...")
    trainer.save_model(os.path.join(output_dir, "final_checkpoint"))
    tokenizer.save_pretrained(os.path.join(output_dir, "final_checkpoint"))

    if cfg["swanlab"]["enabled"]:
        swanlab.finish()

    print("✅ 训练完成。")


if __name__ == "__main__":
    main()
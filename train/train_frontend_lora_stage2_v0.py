import os
import json
import shutil
import argparse
import inspect
from pathlib import Path

import yaml


def load_yaml(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def resolve_path(base_dir: Path, path_str: str) -> str:
    path = Path(path_str)
    if path.is_absolute():
        return str(path.resolve())

    candidates = [
        (base_dir / path),
        (base_dir.parent / path),
        (Path.cwd() / path),
    ]

    for cand in candidates:
        if cand.exists():
            return str(cand.resolve())

    return str((base_dir / path).resolve())


def set_cache_env(cfg: dict) -> None:
    os.environ["HF_DATASETS_CACHE"] = cfg["paths"]["hf_datasets_cache"]
    os.environ["HF_HUB_CACHE"] = cfg["paths"]["hf_hub_cache"]
    os.environ["TRANSFORMERS_CACHE"] = cfg["paths"]["transformers_cache"]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config",
        type=str,
        default="config/frontend_lora_stage2.yaml",
        help="Path to YAML config file.",
    )
    parser.add_argument(
        "--local_rank",
        type=int,
        default=-1,
        help="Local rank passed by DeepSpeed launcher.",
    )
    args = parser.parse_args()

    is_main_process = args.local_rank in (-1, 0)

    config_path = Path(args.config).resolve()
    config_dir = config_path.parent

    cfg = load_yaml(str(config_path))

    # 路径解析
    cfg["paths"]["model_id"] = resolve_path(config_dir, cfg["paths"]["model_id"])
    cfg["paths"]["stage1_lora_path"] = resolve_path(config_dir, cfg["paths"]["stage1_lora_path"])
    cfg["paths"]["dataset_path"] = resolve_path(config_dir, cfg["paths"]["dataset_path"])
    cfg["paths"]["output_dir"] = resolve_path(config_dir, cfg["paths"]["output_dir"])
    cfg["paths"]["hf_datasets_cache"] = resolve_path(config_dir, cfg["paths"]["hf_datasets_cache"])
    cfg["paths"]["hf_hub_cache"] = resolve_path(config_dir, cfg["paths"]["hf_hub_cache"])
    cfg["paths"]["transformers_cache"] = resolve_path(config_dir, cfg["paths"]["transformers_cache"])
    cfg["deepspeed"]["config_path"] = resolve_path(config_dir, cfg["deepspeed"]["config_path"])

    set_cache_env(cfg)

    import torch
    import swanlab
    from datasets import load_dataset
    from peft import LoraConfig, TaskType, get_peft_model, PeftModel
    from swanlab.integration.transformers import SwanLabCallback
    from transformers import (
        AutoTokenizer,
        AutoModelForCausalLM,
        TrainingArguments,
        Trainer,
        DataCollatorForSeq2Seq,
        set_seed,
    )

    set_seed(cfg["experiment"]["seed"])

    model_id = cfg["paths"]["model_id"]
    stage1_lora_path = cfg["paths"]["stage1_lora_path"]
    dataset_path = cfg["paths"]["dataset_path"]
    output_dir = cfg["paths"]["output_dir"]
    deepspeed_config_path = cfg["deepspeed"]["config_path"]

    max_length = cfg["data"]["max_length"]
    num_proc = cfg["data"]["num_proc"]
    validation_size = cfg["data"]["validation_size"]

    system_prompt = cfg["prompt"]["system_prompt"].strip()
    use_dataset_instruction = cfg["prompt"].get("use_dataset_instruction", False)

    merge_stage1_lora = cfg["stage1"]["merge_stage1_lora"]
    save_merged_model = cfg["stage1"].get("save_merged_model", False)
    merged_model_save_path = cfg["stage1"].get("merged_model_save_path", "")

    if merged_model_save_path:
        merged_model_save_path = resolve_path(config_dir, merged_model_save_path)

    if is_main_process:
        Path(output_dir).mkdir(parents=True, exist_ok=True)
        shutil.copy2(str(config_path), os.path.join(output_dir, "used_config.yaml"))

        print("\n===== Resolved Paths =====")
        print(f"config_path: {config_path}")
        print(f"model_id: {model_id}")
        print(f"stage1_lora_path: {stage1_lora_path}")
        print(f"dataset_path: {dataset_path}")
        print(f"output_dir: {output_dir}")
        print(f"deepspeed_config_path: {deepspeed_config_path}")
        print("==========================\n")

    dtype_map = {
        "bfloat16": torch.bfloat16,
        "float16": torch.float16,
        "float32": torch.float32,
    }
    model_dtype = dtype_map[cfg["model"]["dtype"]]

    if is_main_process:
        print("正在加载 tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(
        model_id,
        use_fast=cfg["tokenizer"]["use_fast"],
        trust_remote_code=cfg["tokenizer"]["trust_remote_code"],
    )

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = cfg["tokenizer"]["padding_side"]

    def build_messages(example):
        sample_instruction = str(example.get("instruction", "")).strip()

        if use_dataset_instruction and sample_instruction:
            final_system_prompt = sample_instruction
        else:
            final_system_prompt = system_prompt

        user_content = str(example["input"]).strip()

        return [
            {"role": "system", "content": final_system_prompt},
            {"role": "user", "content": user_content},
        ]

    def process_func(example):
        messages = build_messages(example)
        assistant_content = str(example["output"]).strip()

        prompt_text = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )

        full_messages = messages + [
            {"role": "assistant", "content": assistant_content}
        ]
        full_text = tokenizer.apply_chat_template(
            full_messages,
            tokenize=False,
            add_generation_prompt=False,
        )

        prompt_enc = tokenizer(
            prompt_text,
            add_special_tokens=False,
            truncation=False,
        )
        full_enc = tokenizer(
            full_text,
            add_special_tokens=False,
            truncation=False,
        )

        prompt_len = len(prompt_enc["input_ids"])
        input_ids = full_enc["input_ids"]
        attention_mask = full_enc["attention_mask"]

        labels = [-100] * prompt_len + input_ids[prompt_len:]

        total_len_before_trunc = len(input_ids)
        response_len = len(input_ids) - prompt_len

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

    def print_decoded_samples(raw_dataset, tokenized_dataset, num_samples=2):
        print("\n===== Decoded sample check =====")
        for i in range(min(num_samples, len(raw_dataset))):
            raw_ex = raw_dataset[i]
            tok_ex = tokenized_dataset[i]

            messages = build_messages(raw_ex)
            prompt_text = tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )

            label_ids = [x for x in tok_ex["labels"] if x != -100]
            label_text = tokenizer.decode(label_ids, skip_special_tokens=False)
            full_ids = tok_ex["input_ids"]
            full_text = tokenizer.decode(full_ids, skip_special_tokens=False)

            print(f"\n----- Sample {i} -----")
            print("[Prompt text]")
            print(prompt_text[:1200])

            print("\n[Gold response text from labels]")
            print(label_text[:1200])

            print("\n[Decoded full tokenized text]")
            print(full_text[:1600])

            print("\n[Raw input]")
            print(str(raw_ex["input"])[:1200])

            print("\n[Raw output]")
            print(str(raw_ex["output"])[:1200])

            print("\n[Lengths]")
            print({
                "prompt_len": tok_ex["prompt_len"],
                "response_len": tok_ex["response_len"],
                "total_len_before_trunc": tok_ex["total_len_before_trunc"],
                "kept_response_len": tok_ex["kept_response_len"],
            })

    if is_main_process:
        print("正在加载 base model...")
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        dtype=model_dtype,
        trust_remote_code=cfg["model"]["trust_remote_code"],
    )

    if merge_stage1_lora:
        if is_main_process:
            print("正在加载第一阶段 LoRA 并合并到基模...")
        model = PeftModel.from_pretrained(
            model,
            stage1_lora_path,
            is_trainable=False,
        )
        model = model.merge_and_unload()

        if is_main_process:
            print("第一阶段 LoRA 合并完成。")

        if save_merged_model and merged_model_save_path:
            if is_main_process:
                print(f"保存合并后的中间模型到: {merged_model_save_path}")
                Path(merged_model_save_path).mkdir(parents=True, exist_ok=True)
                model.save_pretrained(merged_model_save_path)
                tokenizer.save_pretrained(merged_model_save_path)

    model.enable_input_require_grads()
    if cfg["train"]["gradient_checkpointing"]:
        model.config.use_cache = False

    if is_main_process:
        print("正在读取并处理第二阶段数据集...")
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

    if is_main_process:
        print_length_stats(train_dataset, "train")
        if eval_dataset is not None:
            print_length_stats(eval_dataset, "eval")
        print_decoded_samples(raw_train_dataset, train_dataset, num_samples=2)

        stats_summary = {
            "max_length": max_length,
            "num_raw_train_examples": len(raw_train_dataset),
            "num_raw_eval_examples": len(raw_eval_dataset) if raw_eval_dataset is not None else 0,
            "num_train_examples": len(train_dataset),
            "num_eval_examples": len(eval_dataset) if eval_dataset is not None else 0,
            "model_id": model_id,
            "stage1_lora_path": stage1_lora_path,
            "dataset_path": dataset_path,
            "output_dir": output_dir,
            "deepspeed_config_path": deepspeed_config_path,
            "use_dataset_instruction": use_dataset_instruction,
            "merge_stage1_lora": merge_stage1_lora,
        }
        with open(os.path.join(output_dir, "run_summary.json"), "w", encoding="utf-8") as f:
            json.dump(stats_summary, f, ensure_ascii=False, indent=2)

    # 第二阶段 LoRA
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

    if is_main_process:
        model.print_trainable_parameters()

    train_cfg = cfg["train"]

    training_args_kwargs = dict(
        output_dir=output_dir,
        per_device_train_batch_size=train_cfg["per_device_train_batch_size"],
        per_device_eval_batch_size=train_cfg["per_device_eval_batch_size"],
        gradient_accumulation_steps=train_cfg["gradient_accumulation_steps"],
        num_train_epochs=train_cfg["num_train_epochs"],
        learning_rate=float(train_cfg["learning_rate"]),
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
        logging_strategy="steps",
        save_strategy="steps",
        deepspeed=deepspeed_config_path,
        save_on_each_node=True,
    )

    eval_mode = "steps" if eval_dataset is not None else "no"
    ta_params = inspect.signature(TrainingArguments.__init__).parameters
    if "evaluation_strategy" in ta_params:
        training_args_kwargs["evaluation_strategy"] = eval_mode
    elif "eval_strategy" in ta_params:
        training_args_kwargs["eval_strategy"] = eval_mode
    else:
        raise RuntimeError(
            "Current transformers version supports neither "
            "`evaluation_strategy` nor `eval_strategy`."
        )

    training_args = TrainingArguments(**training_args_kwargs)

    data_collator = DataCollatorForSeq2Seq(
        tokenizer=tokenizer,
        padding=True,
        return_tensors="pt",
    )

    callbacks = []
    if is_main_process and cfg["swanlab"]["enabled"]:
        swanlab_callback = SwanLabCallback(
            project=cfg["swanlab"]["project"],
            experiment_name=cfg["swanlab"]["experiment_name"],
            config={
                "model_id": model_id,
                "stage1_lora_path": stage1_lora_path,
                "dataset_path": dataset_path,
                "output_dir": output_dir,
                "dataset_name": cfg["swanlab"]["dataset_name"],
                "max_length": max_length,
                "validation_size": validation_size,
                "system_prompt": system_prompt,
                "use_dataset_instruction": use_dataset_instruction,
                "merge_stage1_lora": merge_stage1_lora,
                "lora": cfg["lora"],
                "train": cfg["train"],
                "deepspeed_config_path": deepspeed_config_path,
            },
        )
        callbacks.append(swanlab_callback)

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        data_collator=data_collator,
        callbacks=callbacks,
    )

    if is_main_process:
        print("🚀 开始第二阶段训练...")
    trainer.train()

    if is_main_process:
        print("💾 保存第二阶段最终模型...")
    final_dir = os.path.join(output_dir, "final_checkpoint")
    trainer.save_model(final_dir)

    if is_main_process:
        tokenizer.save_pretrained(final_dir)

    if is_main_process and cfg["swanlab"]["enabled"]:
        swanlab.finish()

    if is_main_process:
        print("✅ 第二阶段训练完成。")


if __name__ == "__main__":
    main()
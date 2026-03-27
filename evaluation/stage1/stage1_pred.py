import json
import multiprocessing as mp
from pathlib import Path

import torch
import yaml
from peft import PeftModel
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

RUN_MODE = "base"   # "base" or "lora"

CONFIG_PATH = "../output/Qwen2.5-Coder-Scaffold-Stage1-v5/used_config.yaml"
LORA_PATH = "../output/Qwen2.5-Coder-Scaffold-Stage1-v5/checkpoint-3000"

USE_LORA = (RUN_MODE == "lora")

INPUT_JSONL = "../sft_data/v2/stage1_scaffold_test.jsonl"
OUTPUT_JSONL = f"../sft_data/v2/stage1_scaffold_pred_{RUN_MODE}.jsonl"

GPU_IDS = [4, 5, 6, 7]
MAX_NEW_TOKENS = 512
REPETITION_PENALTY = 1.05


def load_yaml(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def resolve_path(base_dir: Path, path_str: str) -> str:
    path = Path(path_str)
    if path.is_absolute():
        return str(path.resolve())

    candidates = [base_dir / path, base_dir.parent / path, Path.cwd() / path]
    for cand in candidates:
        if cand.exists():
            return str(cand.resolve())

    return str((base_dir / path).resolve())


def clean_output(text: str) -> str:
    text = text.replace("<|im_end|>", "").strip()

    if text.startswith("```html"):
        text = text[len("```html"):].strip()
    elif text.startswith("```"):
        text = text[len("```"):].strip()

    if text.endswith("```"):
        text = text[:-3].strip()

    return text.strip()


def build_messages(example: dict, cfg: dict):
    system_prompt = cfg["prompt"]["system_prompt"].strip()
    use_dataset_instruction = cfg["prompt"].get("use_dataset_instruction", False)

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


def load_model_and_tokenizer(device: str):
    config_path = Path(CONFIG_PATH).resolve()
    config_dir = config_path.parent
    cfg = load_yaml(str(config_path))

    model_id = resolve_path(config_dir, cfg["paths"]["model_id"])

    dtype_map = {
        "bfloat16": torch.bfloat16,
        "float16": torch.float16,
        "float32": torch.float32,
    }
    model_dtype = dtype_map[cfg["model"]["dtype"]]

    tokenizer = AutoTokenizer.from_pretrained(
        model_id,
        use_fast=cfg["tokenizer"]["use_fast"],
        trust_remote_code=cfg["tokenizer"]["trust_remote_code"],
    )

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = cfg["tokenizer"]["padding_side"]

    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        torch_dtype=model_dtype,
        trust_remote_code=cfg["model"]["trust_remote_code"],
    )

    if USE_LORA:
        model = PeftModel.from_pretrained(model, LORA_PATH)
        model = model.merge_and_unload()
        model.to(device)
        model.eval()
    else:
        model.to(device)
        model.eval()

    return cfg, tokenizer, model


def generate_prediction(example: dict, cfg: dict, tokenizer, model, device: str) -> str:
    messages = build_messages(example, cfg)
    prompt_text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )

    inputs = tokenizer(
        prompt_text,
        return_tensors="pt",
        add_special_tokens=False,
    ).to(device)

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=MAX_NEW_TOKENS,
            do_sample=True,
            num_beams=1,
            repetition_penalty=REPETITION_PENALTY,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
            use_cache=True,
        )

    gen_ids = outputs[0][inputs["input_ids"].shape[1]:]
    raw_text = tokenizer.decode(gen_ids, skip_special_tokens=False)
    return clean_output(raw_text)


def count_lines(path: Path) -> int:
    total = 0
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                total += 1
    return total


def worker(worker_rank: int, gpu_id: int, world_size: int, input_path: str, temp_dir: str):
    torch.cuda.set_device(gpu_id)
    device = f"cuda:{gpu_id}"

    input_path = Path(input_path)
    temp_dir = Path(temp_dir)
    shard_out = temp_dir / f"pred_part_gpu{gpu_id}.jsonl"
    err_out = temp_dir / f"pred_part_gpu{gpu_id}.errors.jsonl"

    # Load existing processed IDs for resume support
    processed_ids = set()
    if shard_out.exists():
        with shard_out.open("r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    record = json.loads(line)
                    processed_ids.add(record["id"])

    cfg, tokenizer, model = load_model_and_tokenizer(device)

    total = count_lines(input_path)
    local_total = (total + world_size - 1 - worker_rank) // world_size
    skipped_count = len([pid for pid in processed_ids if (pid - 1) % world_size == worker_rank])

    with (
        input_path.open("r", encoding="utf-8") as fin,
        shard_out.open("a", encoding="utf-8") as fout,
        err_out.open("a", encoding="utf-8") as ferr,
    ):
        valid_idx = 0
        pbar = tqdm(total=local_total, initial=skipped_count, desc=f"GPU {gpu_id}", position=worker_rank)
        if skipped_count > 0:
            pbar.set_postfix_str(f"resuming, skipped {skipped_count}")

        for line in fin:
            line = line.strip()
            if not line:
                continue

            valid_idx += 1
            sample_id = valid_idx

            if (sample_id - 1) % world_size != worker_rank:
                continue

            # Skip already processed samples
            if sample_id in processed_ids:
                continue

            sample = json.loads(line)

            try:
                pred = generate_prediction(sample, cfg, tokenizer, model, device)
                result = {
                    "id": sample_id,
                    "instruction": sample.get("instruction", ""),
                    "input": sample.get("input", ""),
                    "output": sample.get("output", ""),
                    "pred": pred,
                }
                fout.write(json.dumps(result, ensure_ascii=False) + "\n")
                fout.flush()
            except Exception as e:
                ferr.write(
                    json.dumps(
                        {
                            "id": sample_id,
                            "gpu_id": gpu_id,
                            "error": str(e),
                            "input": sample.get("input", ""),
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )
                ferr.flush()
                raise

            pbar.update(1)

        pbar.close()


def merge_outputs(temp_dir: Path, final_output: Path):
    records = []
    for part_file in sorted(temp_dir.glob("pred_part_gpu*.jsonl")):
        with part_file.open("r", encoding="utf-8") as fin:
            for line in fin:
                line = line.strip()
                if line:
                    records.append(json.loads(line))

    records.sort(key=lambda x: x["id"])

    with final_output.open("w", encoding="utf-8") as fout:
        for record in records:
            fout.write(json.dumps(record, ensure_ascii=False) + "\n")


def main():
    input_path = Path(INPUT_JSONL)
    output_path = Path(OUTPUT_JSONL)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    run_name = RUN_MODE
    temp_dir = output_path.parent / f"stage1_pred_parts_{run_name}"
    temp_dir.mkdir(parents=True, exist_ok=True)

    # Note: Not deleting existing files for resume support

    ctx = mp.get_context("spawn")
    procs = []

    for rank, gpu_id in enumerate(GPU_IDS):
        p = ctx.Process(
            target=worker,
            args=(rank, gpu_id, len(GPU_IDS), str(input_path), str(temp_dir)),
        )
        p.start()
        procs.append(p)

    failed = False
    for p in procs:
        p.join()
        if p.exitcode != 0:
            failed = True

    if failed:
        raise RuntimeError("One or more worker processes failed. Prediction aborted.")

    merge_outputs(temp_dir, output_path)
    print(f"done: {output_path}")


if __name__ == "__main__":
    main()

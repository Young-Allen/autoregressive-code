import json
import random
from pathlib import Path


def split_jsonl(
    input_path: str,
    train_path: str,
    test_path: str,
    test_size: int = 25000,
    seed: int = 42,
):
    input_path = Path(input_path)
    train_path = Path(train_path)
    test_path = Path(test_path)

    with input_path.open("r", encoding="utf-8") as f:
        lines = [line for line in f if line.strip()]

    total = len(lines)
    if total == 0:
        raise ValueError(f"Empty file: {input_path}")

    if test_size <= 0 or test_size >= total:
        raise ValueError(
            f"test_size must be in (0, {total}), but got {test_size}"
        )

    random.seed(seed)
    indices = list(range(total))
    random.shuffle(indices)

    test_indices = set(indices[:test_size])

    train_count = 0
    test_count = 0

    train_path.parent.mkdir(parents=True, exist_ok=True)
    test_path.parent.mkdir(parents=True, exist_ok=True)

    with train_path.open("w", encoding="utf-8") as f_train, \
         test_path.open("w", encoding="utf-8") as f_test:
        for i, line in enumerate(lines):
            # 顺手校验一下每行是否是合法 JSON
            obj = json.loads(line)

            if i in test_indices:
                f_test.write(json.dumps(obj, ensure_ascii=False) + "\n")
                test_count += 1
            else:
                f_train.write(json.dumps(obj, ensure_ascii=False) + "\n")
                train_count += 1

    print("===== Split Done =====")
    print(f"Input file : {input_path}")
    print(f"Total      : {total}")
    print(f"Train file : {train_path}")
    print(f"Train size : {train_count}")
    print(f"Test file  : {test_path}")
    print(f"Test size  : {test_count}")
    print(f"Seed       : {seed}")


if __name__ == "__main__":
    # split_jsonl(
    #     input_path="/mnt/d/code/Autoregressive-Design-to-Code/sft_data/v2/stage2_slot_fill.jsonl",
    #     train_path="/mnt/d/code/Autoregressive-Design-to-Code/sft_data/v2/stage2_slot_fill_train.jsonl",
    #     test_path="/mnt/d/code/Autoregressive-Design-to-Code/sft_data/v2/stage2_slot_fill_test.jsonl",
    #     test_size=25000,
    #     seed=42,
    # )

    split_jsonl(
        input_path="/mnt/d/code/Autoregressive-Design-to-Code/sft_data/v2/stage1_scaffold.jsonl",
        train_path="/mnt/d/code/Autoregressive-Design-to-Code/sft_data/v2/stage1_scaffold_train.jsonl",
        test_path="/mnt/d/code/Autoregressive-Design-to-Code/sft_data/v2/stage1_scaffold_test.jsonl",
        test_size=10000,
        seed=42,
    )
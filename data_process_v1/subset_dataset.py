import json
import random
from pathlib import Path


def sample_jsonl(
    input_path: str,
    output_path: str,
    sample_size: int = 20000,
    seed: int = 42,
):
    """
    从大 JSONL 中随机抽取固定数量样本，生成一个子集文件。

    参数：
    - input_path: 原始 jsonl 文件路径
    - output_path: 输出子集 jsonl 文件路径
    - sample_size: 抽样数量
    - seed: 随机种子，保证可复现
    """

    random.seed(seed)

    input_path = Path(input_path)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    print(f"Reading from: {input_path}")
    print(f"Writing to : {output_path}")
    print(f"Sample size: {sample_size}")
    print(f"Seed       : {seed}")

    # 先把所有行读进来
    with input_path.open("r", encoding="utf-8") as f:
        lines = f.readlines()

    total = len(lines)
    print(f"Total lines : {total}")

    if sample_size >= total:
        print("Sample size >= total lines, directly copying all samples.")
        sampled_lines = lines
    else:
        indices = random.sample(range(total), sample_size)
        indices = sorted(indices)  # 保持原始相对顺序，便于后续查看
        sampled_lines = [lines[i] for i in indices]

    # 简单校验 JSON 格式
    valid_count = 0
    with output_path.open("w", encoding="utf-8") as f:
        for line in sampled_lines:
            try:
                obj = json.loads(line)
                f.write(json.dumps(obj, ensure_ascii=False) + "\n")
                valid_count += 1
            except Exception:
                continue

    print(f"Saved valid samples: {valid_count}")
    print("Done.")


if __name__ == "__main__":
    sample_jsonl(
        input_path="../sft_data_v1/websight_stage1_sft_v1.jsonl",
        output_path="../sft_data_v1/websight_stage1_sft_v1_subset.jsonl",
        sample_size=20000,
        seed=42,
    )
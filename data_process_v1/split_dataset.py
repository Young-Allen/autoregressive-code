import json
import random
from pathlib import Path

# 配置
INPUT_FILE = "/mnt/d/code/Autoregressive-Design-to-Code/sft_data/v3/websight_sft_total.jsonl"
TEST_SIZE = 15000
OUTPUT_DIR = "/mnt/d/code/Autoregressive-Design-to-Code/sft_data/v3"
TRAIN_FILE = "websight_sft_train.jsonl"
TEST_FILE = "websight_sft_test.jsonl"

random.seed(42)

# 读取所有数据
samples = []
print(f"正在读取 {INPUT_FILE}...")
with open(INPUT_FILE, "r", encoding="utf-8") as f:
    for line in f:
        if line.strip():
            samples.append(json.loads(line))

print(f"总共读取 {len(samples)} 条样本")

# 随机打乱
random.shuffle(samples)

# 划分
test_samples = samples[:TEST_SIZE]
train_samples = samples[TEST_SIZE:]

print(f"测试集: {len(test_samples)} 条")
print(f"训练集: {len(train_samples)} 条")

# 写入测试集
test_path = Path(OUTPUT_DIR) / TEST_FILE
with open(test_path, "w", encoding="utf-8") as f:
    for sample in test_samples:
        f.write(json.dumps(sample, ensure_ascii=False) + "\n")
print(f"测试集已保存到: {test_path}")

# 写入训练集
train_path = Path(OUTPUT_DIR) / TRAIN_FILE
with open(train_path, "w", encoding="utf-8") as f:
    for sample in train_samples:
        f.write(json.dumps(sample, ensure_ascii=False) + "\n")
print(f"训练集已保存到: {train_path}")

print("\n✅ 划分完成！")

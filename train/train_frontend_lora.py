import json
import torch
from datasets import load_dataset
from modelscope import AutoTokenizer
from swanlab.integration.transformers import SwanLabCallback
from peft import LoraConfig, TaskType, get_peft_model
from transformers import (
    AutoModelForCausalLM,
    TrainingArguments,
    Trainer,
    DataCollatorForSeq2Seq,
)
import swanlab

# ================= 配置区域 =================
MODEL_ID = "/mnt/d/models/Qwen2.5-Coder-14B-Instruct" # 或使用 7B-Instruct
DATASET_PATH = "../sft_data/skeleton_rollout_train_filtered.jsonl" # 替换为您当前想训练的阶段
OUTPUT_DIR = "../output/Qwen2.5-Coder-Frontend"
MAX_LENGTH = 4096 # 【关键修改】前端代码非常长，必须给够上下文
# ============================================

def process_func(example):
    """
    将前端数据集预处理为 Qwen2.5 ChatML 格式，并正确计算 Loss 遮罩
    """
    # 定义系统人设
    system_prompt = "You are an expert frontend engineer. You write highly structured, clean, and exact HTML/CSS code."
    
    # 组合我们的 instruction 和 input
    user_content = f"{example['instruction']}\n\n{example['input']}"
    assistant_content = example['output']

    input_ids, attention_mask, labels = [], [], []
    
    # 构造 Input 部分 (System + User)
    instruction_tokens = tokenizer(
        f"<|im_start|>system\n{system_prompt}<|im_end|>\n<|im_start|>user\n{user_content}<|im_end|>\n<|im_start|>assistant\n",
        add_special_tokens=False,
    )
    
    # 构造 Output 部分
    response_tokens = tokenizer(f"{assistant_content}<|im_end|>", add_special_tokens=False)
    
    # 拼接
    input_ids = instruction_tokens["input_ids"] + response_tokens["input_ids"]
    attention_mask = instruction_tokens["attention_mask"] + response_tokens["attention_mask"]
    
    # 【关键】对输入部分进行 -100 遮罩，只对生成的 HTML 代码计算 Loss
    labels = [-100] * len(instruction_tokens["input_ids"]) + response_tokens["input_ids"]
    
    # 截断处理
    if len(input_ids) > MAX_LENGTH:
        input_ids = input_ids[:MAX_LENGTH]
        attention_mask = attention_mask[:MAX_LENGTH]
        labels = labels[:MAX_LENGTH]
        
    return {"input_ids": input_ids, "attention_mask": attention_mask, "labels": labels}


# 1. 加载本地模型
print("正在加载模型与分词器...")
tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, use_fast=False, trust_remote_code=True)
model = AutoModelForCausalLM.from_pretrained(MODEL_ID, device_map="auto", torch_dtype=torch.bfloat16)
model.enable_input_require_grads()

# 2. 加载数据集 (使用 HF datasets，避免 Pandas OOM)
print("正在处理数据集...")
raw_dataset = load_dataset("json", data_files=DATASET_PATH, split="train")

# 划分出 5 条作为验证/主观测试，剩下的作为训练
train_test_split = raw_dataset.train_test_split(test_size=5, seed=42)
train_dataset = train_test_split["train"].map(process_func, remove_columns=raw_dataset.column_names, num_proc=8)
test_dataset = train_test_split["test"]

# 3. 配置 LoRA (全面挂载所有的 Linear 层)
config = LoraConfig(
    task_type=TaskType.CAUSAL_LM,
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    inference_mode=False,
    r=16,          # 推荐前端代码生成 r=16 或 32
    lora_alpha=32,
    lora_dropout=0.05,
)
peft_model = get_peft_model(model, config)
peft_model.print_trainable_parameters()

# 4. 配置训练参数
args = TrainingArguments(
    output_dir=OUTPUT_DIR,
    per_device_train_batch_size=2,
    gradient_accumulation_steps=8, # 相当于总 batch_size = 16
    logging_steps=10,
    num_train_epochs=3,            # 代码训练建议多跑几个 epoch
    save_steps=100,
    learning_rate=1e-4,
    lr_scheduler_type="cosine",    # 加入余弦退火
    warmup_ratio=0.05,
    save_on_each_node=True,
    gradient_checkpointing=True,
    report_to="none",              # 关闭默认 wandb，使用自定义 SwanLab
    bf16=True,
)

# 5. SwanLab 监控回调 (保留了原有的优质可视化功能)
swanlab_callback = SwanLabCallback(
    project="Zero-Code-Frontend-Generation",
    experiment_name="Qwen2.5-14B-Stage1-Rollout",
    config={
        "model": MODEL_ID,
        "dataset": "WebSight-Progressive",
        "lora_rank": 16,
        "max_length": MAX_LENGTH
    },
)

# 6. 启动训练
trainer = Trainer(
    model=peft_model,
    args=args,
    train_dataset=train_dataset,
    data_collator=DataCollatorForSeq2Seq(tokenizer=tokenizer, padding=True),
    callbacks=[swanlab_callback],
)

print("🚀 开始炼丹...")
trainer.train()

swanlab.finish()
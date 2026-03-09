"""
Qwen3-Coder-30B-A3B-Instruct 模型推理脚本
使用自动设备分配加载到多张 GPU
"""

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM


def main():
    model_path = "/mnt/d/models/Qwen3-Coder-30B-A3B-Instruct"

    print("🚀 加载模型...")
    print(f"模型路径: {model_path}")

    tokenizer = AutoTokenizer.from_pretrained(
        model_path,
        trust_remote_code=True,
    )

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # 使用自动设备分配，让 transformers 自动将模型分配到多张 GPU
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        trust_remote_code=True,
        low_cpu_mem_usage=True,
        offload_folder="./offload",  # CPU 卸载文件夹
        offload_state_dict=True,  # 卸载状态字典到 CPU
    )

    print(f"✅ 模型已加载")
    print(f"设备映射: {model.hf_device_map}")

    # 获取第一个模块的设备作为输入设备
    device = next(model.parameters()).device

    print("\n" + "="*50)
    print("📝 示例 1: 简单对话")
    print("="*50)

    prompt = "你好，请介绍一下你自己。"
    messages = [{"role": "user", "content": prompt}]
    print(f"输入: {prompt}\n")

    text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer(text, return_tensors="pt").to(device)

    # 使用贪婪解码生成
    with torch.no_grad():
        outputs = model.generate(
            input_ids=inputs.input_ids,
            attention_mask=inputs.attention_mask,
            max_new_tokens=256,
            do_sample=False,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )

    # 解码输出
    response = tokenizer.decode(outputs[0][len(inputs.input_ids[0]):], skip_special_tokens=True)
    print(f"输出: {response}\n")


if __name__ == "__main__":
    main()

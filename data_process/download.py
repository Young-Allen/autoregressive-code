from huggingface_hub import snapshot_download
import os

# 设置环境变量，使用镜像源
os.environ["HTTP_PROXY"] = "http://172.31.179.177:4780"
os.environ["HTTPS_PROXY"] = "http://172.31.179.177:4780"
os.environ['HF_ENDPOINT'] = 'https://hf-mirror.com'

# 模型目标目录
model_target_dir = '/mnt/d/models/Qwen2.5-Coder-14B-Instruct'

print(f"开始下载模型到: {model_target_dir}")
print("使用镜像源: https://hf-mirror.com")

try:
    snapshot_download(
        repo_id="Qwen/Qwen2.5-Coder-14B-Instruct",
        local_dir=model_target_dir,
        resume_download=True,           # 支持断点续传
    )
    print("✓ 模型下载完成! 地址：", model_target_dir)
except Exception as e:
    print(f"✗ 下载失败: {e}")
    exit(1)


dataset_target_dir = "/mnt/d/datasets/WebSight"  # 你想放的目录（仓库文件会在这里可见）

# snapshot_download(
#     repo_id="HuggingFaceM4/WebSight",
#     repo_type="dataset",
#     local_dir=dataset_target_dir,
#     local_dir_use_symlinks=False,
#     allow_patterns=["*.parquet", "data/*"]  # 仅下载数据文件，跳过不必要的元数据
# )

try:
    snapshot_download(
        repo_id="HuggingFaceM4/WebSight",
        repo_type="dataset",
        local_dir=dataset_target_dir,
        local_dir_use_symlinks=False,
        # 使用更宽的匹配规则，或者直接不写 allow_patterns 让它全量检查
        # allow_patterns=["data/train-000*-of-00071*"], 
        resume_download=True
    )
    print("✓ 数据集下载完成! 地址：", dataset_target_dir)
    print("Downloaded to:", model_target_dir)
except Exception as e:
    print(f"✗ 下载失败: {e}")
    exit(1)

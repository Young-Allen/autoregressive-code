import argparse
import json

def unwrap_html_body(fragment: str) -> str:
    """
    极简版：专门剥离 lxml 自动添加的 <html><body> 包裹
    """
    fragment = fragment.strip()
    # 兼容去除可能带有的 <html><body> 外壳
    if fragment.startswith("<html><body>") and fragment.endswith("</body></html>"):
        return fragment[12:-14].strip()
    return fragment

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_path", type=str, required=True, help="输入的 refine_train.jsonl")
    parser.add_argument("--output_path", type=str, required=True, help="输出的清洗后的 jsonl")
    args = parser.parse_args()

    processed_rows = []
    
    with open(args.input_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            
            row = json.loads(line)
            
            # 核心动作：只对 output 进行去皮，不碰任何逻辑
            row["output"] = unwrap_html_body(row["output"])
            
            processed_rows.append(row)

    with open(args.output_path, "w", encoding="utf-8") as f:
        for row in processed_rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    print(f"✅ 成功清洗 Refine 数据集！")
    print(f"输入样本数: {len(processed_rows)}")
    print(f"输出文件: {args.output_path}")

if __name__ == "__main__":
    main()
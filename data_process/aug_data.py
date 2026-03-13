import json

src_path = "../sft_data/skeleton_rollout_train_filtered.jsonl"
dst_path = "../sft_data/skeleton_rollout_train_filtered_v2.jsonl"

new_instruction = (
    "Generate the next structural skeleton block.\n"
    "Return only the exact empty HTML skeleton snippet for the next block.\n"
    "No markdown. No explanation. No inner content.\n"
)

constraint_text = (
    "\n\nOutput constraint:\n"
    "Return only the empty skeleton HTML for the next block.\n"
    "Do not include text content or child elements."
)

with open(src_path, "r", encoding="utf-8") as f_in, open(dst_path, "w", encoding="utf-8") as f_out:
    for line in f_in:
        item = json.loads(line)
        item["instruction"] = new_instruction
        item["input"] = item["input"] + constraint_text
        f_out.write(json.dumps(item, ensure_ascii=False) + "\n")

print("done")
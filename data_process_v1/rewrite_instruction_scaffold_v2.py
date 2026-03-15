import os
import json
import argparse


NEW_INSTRUCTION = (
    "Generate a shallow HTML scaffold based on the webpage idea."
    "Keep only the HTML root, required stylesheet link tags, the body-to-skeleton path, the first parallel scaffold DOM elements, and their original class attributes."
    "Do not generate DOCTYPE, head, meta, title, text, images, buttons, forms, explanations, or deep nested content."
    "Output only the shallow scaffold HTML."
)


def rewrite_jsonl(input_path: str, output_path: str, new_instruction: str) -> None:
    total = 0
    success = 0
    skipped = 0

    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)

    with open(input_path, "r", encoding="utf-8") as fin, \
         open(output_path, "w", encoding="utf-8") as fout:

        for line_idx, line in enumerate(fin, start=1):
            line = line.strip()
            if not line:
                continue

            total += 1

            try:
                obj = json.loads(line)

                # 覆盖 instruction
                obj["instruction"] = new_instruction

                fout.write(json.dumps(obj, ensure_ascii=False) + "\n")
                success += 1

            except Exception as e:
                skipped += 1
                print(f"[Warning] Line {line_idx} skipped: {e}")

    print("\n===== Rewrite Finished =====")
    print(f"Input file : {input_path}")
    print(f"Output file: {output_path}")
    print(f"Total lines: {total}")
    print(f"Success    : {success}")
    print(f"Skipped    : {skipped}")


def main():
    parser = argparse.ArgumentParser(
        description="Rewrite instruction field in a JSONL dataset for scaffold generation."
    )
    parser.add_argument(
        "--input",
        type=str,
        required=True,
        help="Path to the source JSONL file."
    )
    parser.add_argument(
        "--output",
        type=str,
        required=True,
        help="Path to the rewritten JSONL file."
    )
    parser.add_argument(
        "--instruction",
        type=str,
        default=NEW_INSTRUCTION,
        help="New instruction text. If omitted, the built-in scaffold-only instruction is used."
    )

    args = parser.parse_args()

    rewrite_jsonl(
        input_path=args.input,
        output_path=args.output,
        new_instruction=args.instruction,
    )


if __name__ == "__main__":
    main()
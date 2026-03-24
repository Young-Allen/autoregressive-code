import argparse
import json
from pathlib import Path


def load_stage1_test_inputs(stage1_test_path: Path) -> set[str]:
    """Load all stage1 test inputs into a set for exact matching."""
    inputs: set[str] = set()

    with stage1_test_path.open("r", encoding="utf-8") as f:
        for line_number, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue

            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"Invalid JSON in {stage1_test_path} at line {line_number}: {exc}"
                ) from exc

            raw_input = record.get("input")
            if not isinstance(raw_input, str):
                raise ValueError(
                    f"Missing or invalid 'input' in {stage1_test_path} at line {line_number}"
                )

            inputs.add(raw_input.strip())

    return inputs


def extract_webpage_idea(stage2_input: str) -> str:
    """
    Extract the Webpage idea block from a stage2 input.

    Expected format:
    Webpage idea:
    ...

    Scaffold nodes:
    """
    prefix = "Webpage idea:\n"
    marker = "\n\nScaffold nodes:"

    if not stage2_input.startswith(prefix):
        raise ValueError("stage2 record does not start with 'Webpage idea:\\n'")

    marker_index = stage2_input.find(marker)
    if marker_index == -1:
        raise ValueError("stage2 record does not contain '\\n\\nScaffold nodes:'")

    return stage2_input[len(prefix):marker_index].strip()


def split_stage2_dataset(
    stage1_test_path: Path,
    stage2_path: Path,
    stage2_test_path: Path,
    stage2_train_path: Path,
) -> tuple[int, int]:
    stage1_test_inputs = load_stage1_test_inputs(stage1_test_path)

    test_count = 0
    train_count = 0

    with (
        stage2_path.open("r", encoding="utf-8") as src,
        stage2_test_path.open("w", encoding="utf-8") as test_out,
        stage2_train_path.open("w", encoding="utf-8") as train_out,
    ):
        for line_number, line in enumerate(src, start=1):
            stripped = line.strip()
            if not stripped:
                continue

            try:
                record = json.loads(stripped)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"Invalid JSON in {stage2_path} at line {line_number}: {exc}"
                ) from exc

            raw_input = record.get("input")
            if not isinstance(raw_input, str):
                raise ValueError(
                    f"Missing or invalid 'input' in {stage2_path} at line {line_number}"
                )

            webpage_idea = extract_webpage_idea(raw_input)
            serialized = json.dumps(record, ensure_ascii=False)

            if webpage_idea in stage1_test_inputs:
                test_out.write(serialized + "\n")
                test_count += 1
            else:
                train_out.write(serialized + "\n")
                train_count += 1

    return test_count, train_count


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Split stage2_slot_fill.jsonl into train/test by matching its "
            "'Webpage idea' against the inputs in stage1_scaffold_test.jsonl."
        )
    )
    parser.add_argument(
        "--stage1-test",
        type=Path,
        default=Path("../sft_data/v2/stage1_scaffold_test.jsonl"),
        help="Path to stage1_scaffold_test.jsonl",
    )
    parser.add_argument(
        "--stage2",
        type=Path,
        default=Path("../sft_data/v2/stage2_slot_fill.jsonl"),
        help="Path to stage2_slot_fill.jsonl",
    )
    parser.add_argument(
        "--stage2-test-out",
        type=Path,
        default=Path("../sft_data/v2/stage2_slot_fill_test.jsonl"),
        help="Output path for the stage2 test split",
    )
    parser.add_argument(
        "--stage2-train-out",
        type=Path,
        default=Path("../sft_data/v2/stage2_slot_fill_train.jsonl"),
        help="Output path for the stage2 train split",
    )
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    for path in (args.stage1_test, args.stage2):
        if not path.exists():
            raise FileNotFoundError(f"Input file not found: {path}")

    args.stage2_test_out.parent.mkdir(parents=True, exist_ok=True)
    args.stage2_train_out.parent.mkdir(parents=True, exist_ok=True)

    test_count, train_count = split_stage2_dataset(
        stage1_test_path=args.stage1_test,
        stage2_path=args.stage2,
        stage2_test_path=args.stage2_test_out,
        stage2_train_path=args.stage2_train_out,
    )

    print(f"stage1 test inputs: {args.stage1_test}")
    print(f"stage2 source: {args.stage2}")
    print(f"stage2 test output: {args.stage2_test_out} ({test_count} records)")
    print(f"stage2 train output: {args.stage2_train_out} ({train_count} records)")


if __name__ == "__main__":
    main()

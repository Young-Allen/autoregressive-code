#!/usr/bin/env python3
"""
CLI script to run the multi-agent frontend code generation pipeline.

Usage:
    python scripts/run_pipeline.py \
        --input "E-commerce Store" \
        --output_dir ./runs/demo_001 \
        --mode html

Options:
    --input: Required. User's webpage description
    --output_dir: Optional. Base output directory (default: ./runs)
    --mode: Optional. Output mode, html or react (default: html)
    --task_id: Optional. Task identifier (default: auto-generated)
    --disable_rewriter: Disable input rewriter
    --disable_validation: Disable validation
    --device: GPU device to use (default: cuda:0)
    --stage1_lora: Path to Stage1 LoRA checkpoint
    --stage2_lora: Path to Stage2 LoRA checkpoint
    --config_stage1: Path to Stage1 config YAML
    --config_stage2: Path to Stage2 config YAML
"""

import argparse
import sys
from pathlib import Path

# Add parent directory to path to import workflow module
script_dir = Path(__file__).parent
project_dir = script_dir.parent.parent
sys.path.insert(0, str(project_dir))

from workflow.orchestrator import run_pipeline


def parse_args():
    """Parse command line arguments arguments."""
    parser = argparse.ArgumentParser(
        description="Multi-Agent Frontend Code Generation Pipeline",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""Examples:
  python scripts/run_pipeline.py --input "E-commerce Store"
  python scripts/run_pipeline.py --input "Portfolio Website" --mode html --device cuda:1
  python scripts/run_pipeline.py --input "Blog" --output_dir ./outputs/demo_001
        """,
    )

    parser.add_argument(
        "--input",
        type=str,
        required=True,
        help="User's webpage description"
    )

    parser.add_argument(
        "--output_dir",
        type=str,
        default="./runs",
        help="Base output directory (default: ./runs)"
    )

    parser.add_argument(
        "--mode",
        type=str,
        default="html",
        choices=["html", "react"],
        help="Output mode: html or react (default: html)"
    )

    parser.add_argument(
        "--task_id",
        type=str,
        default=None,
        help="Task identifier (default: auto-generated from input)"
    )

    parser.add_argument(
        "--disable_rewriter",
        action="store_true",
        help="Disable input rewriter"
    )

    parser.add_argument(
        "--disable_validation",
        action="store_true",
        help="Disable validation"
    )

    parser.add_argument(
        "--device",
        type=str,
        default="cuda:0",
        help="GPU device to use (default: cuda:0)"
    )

    parser.add_argument(
        "--stage1_lora",
        type=str,
        default=None,
        help="Path to Stage1 LoRA checkpoint"
    )

    parser.add_argument(
        "--stage2_lora",
        type=str,
        default=None,
        help="Path to Stage2 LoRA checkpoint"
    )

    parser.add_argument(
        "--config_stage1",
        type=str,
        default=None,
        help="Path to Stage1 config YAML"
    )

    parser.add_argument(
        "--config_stage2",
        type=str,
        default=None,
        help="Path to Stage2 config YAML"
    )

    return parser.parse_args()


def generate_task_id(user_input: str) -> str:
    """Generate a task ID from user input."""
    # Take first 20 chars, replace spaces with underscores
    return user_input[:20].strip().replace(" ", "_")


def main():
    """Main entry point."""
    args = parse_args()

    # Generate task ID if not provided
    task_id = args.task_id or generate_task_id(args.input)

    print("=" * 60)
    print("Multi-Agent Frontend Code Generation Pipeline")
    print("=" * 60)
    print(f"Task ID: {task_id}")
    print(f"Input: {args.input}")
    print(f"Output directory: {args.output_dir}")
    print(f"Mode: {args.mode}")
    print(f"Device: {args.device}")
    print("=" * 60)
    print()

    try:
        # Run the pipeline
        result = run_pipeline(
            task_id=task_id,
            raw_user_input=args.input,
            output_dir=args.output_dir,
            target_mode=args.mode,
            enable_rewriter=not args.disable_rewriter,
            enable_validation=not args.disable_validation,
            device=args.device,
            stage1_lora_path=args.stage1_lora,
            stage2_lora_path=args.stage2_lora,
            config_path_stage1=args.config_stage1,
            config_path_stage2=args.config_stage2,
        )

        # Print summary
        print()
        print("=" * 60)
        print("Pipeline Summary")
        print("=" * 60)

        if result.success:
            print("Status: SUCCESS")
            print()

            if result.rewriter_result:
                rewrite_status = "Applied" if result.rewriter_result.rewrite_applied else "Skipped"
                print(f"Rewriter: {rewrite_status}")

            if result.stage1_result:
                print(f"Stage1: Generated {len(result.stage1_result.scaffold_nodes)} scaffold nodes")

            if result.stage2_result:
                print(f"Stage2: Expanded {result.stage2_result.successful_nodes}/{result.stage2_result.total_nodes} nodes")

            if result.runtime_result:
                print(f"Runtime: Completed with {len(result.runtime_result.notes)} repairs")

            if result.validation_result:
                status = "Valid" if result.validation_result.overall_valid else "Issues found"
                print(f"Validation: {status}")

            print()
            print("Output files:")
            if result.final_html_path:
                print(f"  HTML: {result.final_html_path}")
            if result.final_css_path:
                print(f"  CSS: {result.final_css_path}")
            if result.final_js_path:
                print(f"  JS: {result.final_js_path}")

            print()
            print("Open the HTML file in a browser to view the generated page.")

        else:
            print("Status: FAILED")
            print()
            print(f"Error: {result.error_message}")
            print()
            print("Check pipeline logs for details.")
            sys.exit(1)

        print("=" * 60)

    except KeyboardInterrupt:
        print()
        print("Pipeline interrupted by user.")
        sys.exit(130)
    except Exception as e:
        print()
        print(f"Unexpected error: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()

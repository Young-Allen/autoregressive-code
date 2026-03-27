"""
Artifact Writer.

This module writes intermediate results and final outputs to files.
"""

import json
import os
from pathlib import Path
from typing import Optional
from datetime import datetime

from workflow.orchestrator.schemas import (
    PipelineResult,
    RewriterResult,
    Stage1Result,
    Stage2NodeResult,
    Stage2MergedResult,
    RuntimeCompletionResult,
    ValidationResult,
)


class ArtifactWriter:
    """
    Writer for saving pipeline artifacts to files.

    Structure:
    runs/{task_id}/
      input.json
      rewritten.json
      stage1_result.json
      stage2_nodes/
        node_{id}.json
      stage2_merged.html
      final/
        index.html
        styles.css
        script.js
      validation_report.json
      pipeline_log.txt
    """

    def __init__(self, base_output_dir: str = "./runs"):
        """
        Initialize artifact writer.

        Args:
            base_output_dir: Base directory for all runs
        """
        self.base_output_dir = Path(base_output_dir)
        self.base_output_dir.mkdir(parents=True, exist_ok=True)

    def create_run_directory(self, task: str) -> Path:
        """
        Create a new run directory for the given task.

        Args:
            task: Task identifier (e.g., task_id or user input snippet)

        Returns:
            Path to the run directory
        """
        # Create task-safe directory name
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        safe_task = "".join(c if c.isalnum() or c in ('_', '-') else '_' for c in task)
        run_name = f"{timestamp}_{safe_task[:50]}"  # Limit length

        run_dir = self.base_output_dir / run_name
        run_dir.mkdir(parents=True, exist_ok=True)

        # Create subdirectories
        (run_dir / "stage2_nodes").mkdir(exist_ok=True)
        (run_dir / "final").mkdir(exist_ok=True)

        return run_dir

    def write_input(
        self,
        run_dir: Path,
        raw_input: str,
    ) -> Path:
        """
        Write original user input.

        Args:
            run_dir: Run directory path
            raw_input: Original user input string

        Returns:
            Path to written file
        """
        data = {"raw_user_input": raw_input}
        return self._write_json(run_dir / "input.json", data)

    def write_rewriter_result(
        self,
        run_dir: Path,
        result: RewriterResult,
    ) -> Path:
        """
        Write input rewriter result.

        Args:
            run_dir: Run directory path
            result: RewriterResult

        Returns:
            Path to written file
        """
        data = {
            "raw_user_input": result.raw_user_input,
            "rewritten_prompt": result.rewritten_prompt,
            "rewrite_applied": result.rewrite_applied,
            "few_shot_used": result.few_shot_used,
            "reason": result.reason,
        }
        return self._write_json(run_dir / "rewritten.json", data)

    def write_stage1_result(
        self,
        run_dir: Path,
        result: Stage1Result,
    ) -> tuple[Path, Path]:
        """
        Write Stage1 result.

        Args:
            run_dir: Run directory path
            result: Stage1Result

        Returns:
            Tuple of (json_file_path, html_file_path)
        """
        # Write JSON result
        data = {
            "rewritten_prompt": result.rewritten_prompt,
            "scaffold_nodes": result.scaffold_nodes,
            "scaffold_html": result.scaffold_html,
            "raw_output": result.raw_output,
            "full_output": result.full_output,
            "scaffold_nodes_count": len(result.scaffold_nodes),
            "scaffold_html_length": len(result.scaffold_html),
        }
        json_path = self._write_json(run_dir / "stage1_result.json", data)

        # Write scaffold HTML
        html_path = run_dir / "stage1_scaffold.html"
        self._write_text(html_path, result.scaffold_html)

        return json_path, html_path

    def write_stage2_node_result(
        self,
        run_dir: Path,
        result: Stage2NodeResult,
    ) -> Path:
        """
        Write a single Stage2 node result.

        Args:
            run_dir: Run directory path
            result: Stage2NodeResult

        Returns:
            Path to written file
        """
        data = {
            "node_id": result.node_id,
            "target_node_html": result.target_node_html,
            "expanded_node_html": result.expanded_node_html,
            "raw_output": result.raw_output,
            "status": result.status.value,
            "error_message": result.error_message,
        }
        return self._write_json(
            run_dir / "stage2_nodes" / f"node_{result.node_id}.json",
            data
        )

    def write_stage2_merged(
        self,
        run_dir: Path,
        result: Stage2MergedResult,
    ) -> Path:
        """
        Write Stage2 merged result.

        Args:
            run_dir: Run directory path
            result: Stage2MergedResult

        Returns:
            Path to written file
        """
        # Write merged HTML
        html_path = run_dir / "stage2_merged.html"
        self._write_text(html_path, result.merged_html)

        # Write metadata
        metadata = {
            "total_nodes": result.total_nodes,
            "successful_nodes": result.successful_nodes,
            "failed_nodes": result.failed_nodes,
            "merged_html_length": len(result.merged_html),
        }
        json_path = self._write_json(run_dir / "stage2_metadata.json", metadata)

        return html_path

    def write_runtime_result(
        self,
        run_dir: Path,
        result: RuntimeCompletionResult,
    ) -> tuple[Optional[Path], Optional[Path], Optional[Path]]:
        """
        Write Runtime Completion result.

        Args:
            run_dir: Run directory path
            result: RuntimeCompletionResult

        Returns:
            Tuple of (html_path, css_path, js_path)
        """
        html_path: Optional[Path] = None
        css_path: Optional[Path] = None
        js_path: Optional[Path] = None

        # Write HTML
        if result.final_html:
            html_path = run_dir / "final" / "index.html"
            self._write_text(html_path, result.final_html)

        # Write CSS if present
        if result.final_css:
            css_path = run_dir / "final" / "styles.css"
            self._write_text(css_path, result.final_css)

        # Write JS if present
        if result.final_js:
            js_path = run_dir / "final" / "script.js"
            self._write_text(js_path, result.final_js)

        return html_path, css_path, js_path

    def write_validation_result(
        self,
        run_dir: Path,
        result: ValidationResult,
    ) -> Path:
        """
        Write validation result.

        Args:
            run_dir: Run directory path
            result: ValidationResult

        Returns:
            Path to written file
        """
        data = {
            "stage1_valid": result.stage1_valid,
            "stage2_valid": result.stage2_valid,
            "runtime_valid": result.runtime_valid,
            "overall_valid": result.overall_valid,
            "issues": result.issues,
            "repairs_applied": result.repairs_applied,
            "issues_count": len(result.issues),
            "repairs_count": len(result.repairs_applied),
        }
        return self._write_json(run_dir / "validation_report.json", data)

    def write_pipeline_log(
        self,
        run_dir: Path,
        log_lines: list[str],
    ) -> Path:
        """
        Write pipeline log.

        Args:
            run_dir: Run directory path
            log_lines: List of log lines

        Returns:
            Path to written file
        """
        log_text = "\n".join(log_lines)
        return self._write_text(run_dir / "pipeline_log.txt", log_text)

    def write_full_pipeline_result(
        self,
        run_dir: Path,
        result: PipelineResult,
    ) -> None:
        """
        Write all artifacts from a complete pipeline result.

        Args:
            run_dir: Run directory path
            result: Complete PipelineResult
        """
        # Write input
        self.write_input(run_dir, result.raw_user_input)

        # Write rewriter result if available
        if result.rewriter_result:
            self.write_rewriter_result(run_dir, result.rewriter_result)

        # Write Stage1 result if available
        if result.stage1_result:
            self.write_stage1_result(run_dir, result.stage1_result)

        # Write Stage2 results if available
        if result.stage2_result:
            for node_result in result.stage2_result.expanded_nodes:
                self.write_stage2_node_result(run_dir, node_result)
            self.write_stage2_merged(run_dir, result.stage2_result)

        # Write runtime result if available
        if result.runtime_result:
            self.write_runtime_result(run_dir, result.runtime_result)

        # Write validation result if available
        if result.validation_result:
            self.write_validation_result(run_dir, result.validation_result)

        # Write summary
        summary = result.to_dict()
        self._write_json(run_dir / "summary.json", summary)

    def _write_json(self, path: Path, data: dict) -> Path:
        """Write data as JSON file."""
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, ensure_ascii=False)
        return path

    def _write_text(self, path: Path, content: str) -> Path:
        """Write content as text file."""
        with open(path, "w", encoding="utf-8") as f:
            f.write(content)
        return path


def write_artifacts(
    base_output_dir: str,
    task_id: str,
    pipeline_result: PipelineResult,
) -> Path:
    """
    Convenience function to write all artifacts.

    Args:
        base_output_dir: Base output directory
        task_id: Task identifier
        pipeline_result: Complete PipelineResult

    Returns:
        Path to the run directory
    """
    writer = ArtifactWriter(base_output_dir)
    run_dir = writer.create_run_directory(task_id)
    writer.write_full_pipeline_result(run_dir, pipeline_result)
    return run_dir

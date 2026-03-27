""""Pipeline Orchestrator."""

import time
from typing import Optional
from pathlib import Path
import yaml

from workflow.orchestrator.schemas import (
    PipelineRequest,
    PipelineResult,
    RewriterResult,
    Stage1Result,
    Stage2MergedResult,
    RuntimeCompletionResult,
    ValidationResult,
)
from workflow.agents import (
    InputRewriterAgent,
    Stage1ScaffoldAgent,
    Stage2NodeExpansionAgent,
    Stage2Aggregator,
    RuntimeCompletionAgentHTML,
    Validator,
)
from workflow.artifacts import ArtifactWriter
from workflow.runtime import GlobalModelRuntime, get_global_runtime


# Load default configuration
# Load default configuration
def _load_default_config():
    """Load default configuration from config file."""
    try:
        config_path = Path(__file__).parent.parent / 'configs' / 'default.yaml'
        if config_path.exists():
            with open(config_path, 'r') as f:
                return yaml.safe_load(f)
    except Exception:
        pass
    return {}

DEFAULT_CONFIG = _load_default_config()
DEFAULT_DEVICE = DEFAULT_CONFIG.get("model", {}).get("device", "cuda:0")


class PipelineLogger:
    """Simple logger for pipeline execution."""

    def __init__(self):
        """Initialize logger."""
        self.logs = []

    def log(self, message: str) -> None:
        """Log a message."""
        timestamp = time.strftime("%Y-%m-%d %H:%M:%S")
        log_line = f"[{timestamp}] {message}"
        print(log_line)
        self.logs.append(log_line)

    def get_logs(self) -> list:
        """Get all logged messages."""
        return self.logs

    def clear(self) -> None:
        """Clear all logged messages."""
        self.logs.clear()


class PipelineOrchestrator:
    """Orchestrator for complete multi-agent pipeline."""

    def __init__(
        self,
        model_runtime: Optional[GlobalModelRuntime] = None,
    ):
        self.model_runtime = model_runtime or get_global_runtime()
        self.logger = PipelineLogger()

    def run(
        self,
        request: PipelineRequest,
    ) -> PipelineResult:
        """Run complete pipeline."""
        self.logger.log(f"Starting pipeline for task: {request.task_id}")
        self.logger.log(f"Input: {request.raw_user_input}")
        self.logger.log(f"Output mode: {request.target_mode}")
        self.logger.log(f"Rewriter enabled: {request.enable_rewriter}")
        self.logger.log(f"Validation enabled: {request.enable_validation}")
        self.logger.log("")

        result = PipelineResult(
            task_id=request.task_id,
            raw_user_input=request.raw_user_input,
            output_dir=request.output_dir,
            target_mode=request.target_mode,
        )

        try:
            # Step 1: Input Rewriter (optional)
            if request.enable_rewriter:
                result.rewriter_result = self._run_input_rewriter(
                    raw_input=request.raw_user_input,
                )
            else:
                result.rewriter_result = RewriterResult(
                    raw_user_input=request.raw_user_input,
                    rewritten_prompt=request.raw_user_input,
                    rewrite_applied=False,
                    few_shot_used=False,
                    reason="Rewriter disabled",
                )

            prompt_to_use = result.rewriter_result.rewritten_prompt

            # Step 2: Stage1 Scaffold Generation
            result.stage1_result = self._run_stage1(
                prompt=prompt_to_use,
            )

            if not result.stage1_result or not result.stage1_result.scaffold_nodes:
                raise RuntimeError("Stage1 failed: No scaffold nodes generated")

            # Step 3: Stage2 Node Expansion (loop)
            result.stage2_result = self._run_stage2(
                webpage_description=prompt_to_use,
                scaffold_nodes=result.stage1_result.scaffold_nodes,
                scaffold_html=result.stage1_result.scaffold_html,
            )

            if not result.stage2_result or not result.stage2_result.merged_html:
                raise RuntimeError("Stage2 failed: No merged HTML generated")

            # Step 4: Runtime Completion
            result.runtime_result = self._run_runtime_completion(
                merged_html=result.stage2_result.merged_html,
                description=prompt_to_use,
                mode=request.target_mode,
            )

            # Step 5: Validation (optional)
            if request.enable_validation:
                result.validation_result = self._run_validation(
                    stage1_result=result.stage1_result,
                    stage2_result=result.stage2_result,
                    runtime_result=result.runtime_result,
                )

            # Step 6: Artifact Writing
            self._write_artifacts(
                output_dir=request.output_dir,
                task_id=request.task_id,
                result=result,
            )

            result.success = True

            self.logger.log("=" * 50)
            self.logger.log("Pipeline completed successfully!")
            self.logger.log(f"Final output: {result.final_html_path}")
            self.logger.log("=" * 50)

        except Exception as e:
            result.success = False
            result.error_message = str(e)
            self.logger.log("=" * 50)
            self.logger.log(f"Pipeline failed with error: {e}")
            self.logger.log("=" * 50)

            # Still try to write artifacts
            self._write_artifacts(
                output_dir=request.output_dir,
                task_id=request.task_id,
                result=result,
            )

        return result

    def _run_input_rewriter(
        self,
        raw_input: str,
        max_retries: int = 1,
    ) -> RewriterResult:
        """Run Input Rewriter Agent with retry."""
        self.logger.log("=" * 50)
        self.logger.log("Step 1: Input Rewriter")
        self.logger.log("=" * 50)

        agent = InputRewriterAgent(
            model=self.model_runtime.model,
            tokenizer=self.model_runtime.tokenizer,
            device=self.model_runtime.device,
        )

        for attempt in range(max_retries + 1):
            try:
                rewritten, applied, reason = agent.rewrite(raw_input)

                self.logger.log(f"Original: {raw_input}")
                self.logger.log(f"Rewritten: {rewritten}")
                self.logger.log(f"Applied: {applied}")
                self.logger.log(f"Reason: {reason}")

                return RewriterResult(
                    raw_user_input=raw_input,
                    rewritten_prompt=rewritten,
                    rewrite_applied=applied,
                    few_shot_used=applied,
                    reason=reason,
                )

            except Exception as e:
                if attempt < max_retries:
                    self.logger.log(f"Retry {attempt + 1}/{max_retries}...")
                    time.sleep(1)
                else:
                    self.logger.log(f"Input rewriter failed: {e}")
                    return RewriterResult(
                        raw_user_input=raw_input,
                        rewritten_prompt=raw_input,
                        rewrite_applied=False,
                        few_shot_used=False,
                        reason="Rewriter failed",
                    )

    def _run_stage1(
        self,
        prompt: str,
        max_retries: int = 1,
    ) -> Stage1Result:
        """Run Stage1 Scaffold Agent with retry."""
        agent = Stage1ScaffoldAgent(model_runtime=self.model_runtime)

        for attempt in range(max_retries + 1):
            try:
                return agent.generate_scaffold(
                    prompt_description=prompt,
                    max_new_tokens=256,
                    do_sample=False,
                )

            except Exception as e:
                if attempt < max_retries:
                    self.logger.log(f"Retry {attempt + 1}/{max_retries}...")
                    time.sleep(1)
                else:
                    raise RuntimeError(f"Stage1 failed after {max_retries + 1} attempts: {e}")

    def _run_stage2(
        self,
        webpage_description: str,
        scaffold_nodes: list,
        scaffold_html: str,
    ) -> Stage2MergedResult:
        """Run Stage2 Node Expansion + Aggregation."""
        agent = Stage2NodeExpansionAgent(model_runtime=self.model_runtime)

        # Expand all nodes
        expanded_results = agent.expand_all_nodes(
            webpage_description=webpage_description,
            scaffold_nodes=scaffold_nodes,
            scaffold_html=scaffold_html,
            max_new_tokens=1024,
            do_sample=True,
            skip_failed=True,
        )

        # Aggregate
        aggregator = Stage2Aggregator()
        return aggregator.aggregate(
            scaffold_nodes=scaffold_nodes,
            scaffold_html=scaffold_html,
            expanded_results=expanded_results,
        )

    def _run_runtime_completion(
        self,
        merged_html: str,
        description: str,
        mode: str = "html",
    ) -> RuntimeCompletionResult:
        """Run Runtime Completion Agent."""
        agent = RuntimeCompletionAgentHTML()
        return agent.complete(
            merged_html=merged_html,
            description=description,
        )

    def _run_validation(
        self,
        stage1_result: Stage1Result,
        stage2_result: Stage2MergedResult,
        runtime_result: RuntimeCompletionResult,
    ) -> ValidationResult:
        """Run validation on all pipeline stages."""
        validator = Validator()
        return validator.validate_full_pipeline(
            stage1_result=stage1_result,
            stage2_result=stage2_result,
            runtime_result=runtime_result,
            do_repair=True,
        )

    def _write_artifacts(
        self,
        output_dir: str,
        task_id: str,
        result: PipelineResult,
    ) -> None:
        """Write all artifacts to disk."""
        try:
            writer = ArtifactWriter(base_output_dir=output_dir)
            run_dir = writer.create_run_directory(task_id)

            writer.write_full_pipeline_result(run_dir, result)

            # Update result with final file paths
            if result.runtime_result:
                html_path = run_dir / "final" / "index.html"
                css_path = run_dir / "final" / "styles.css"
                js_path = run_dir / "final" / "script.js"

                result.final_html_path = str(html_path) if html_path.exists() else None
                result.final_css_path = str(css_path) if css_path.exists() else None
                result.final_js_path = str(js_path) if js_path.exists() else None

            self.logger.log(f"Artifacts written to: {run_dir}")

        except Exception as e:
            self.logger.log(f"Failed to write artifacts: {e}")


def run_pipeline(
    task_id: str,
    raw_user_input: str,
    output_dir: str = "./runs",
    target_mode: str = "html",
    enable_rewriter: bool = True,
    enable_validation: bool = True,
    device: str = "cuda:4",
    stage1_lora_path: Optional[str] = None,
    stage2_lora_path: Optional[str] = None,
    config_path_stage1: Optional[str] = None,
    config_path_stage2: Optional[str] = None,
) -> PipelineResult:
    """Convenience function to run complete pipeline."""
    # Initialize model runtime
    model_runtime = get_global_runtime(
        config_path_stage1=config_path_stage1,
        config_path_stage2=config_path_stage2,
        stage1_lora_path=stage1_lora_path,
        stage2_lora_path=stage2_lora_path,
        device=device,
        use_stage1_lora=True,
        use_stage2_lora=True,
    )

    # Create request
    request = PipelineRequest(
        task_id=task_id,
        raw_user_input=raw_user_input,
        output_dir=output_dir,
        target_mode=target_mode,
        enable_rewriter=enable_rewriter,
        enable_validation=enable_validation,
        device=device,
        stage1_lora_path=stage1_lora_path,
        stage2_lora_path=stage2_lora_path,
        config_path_stage1=config_path_stage1,
        config_path_stage2=config_path_stage2,
    )

    # Run pipeline
    orchestrator = PipelineOrchestrator(model_runtime=model_runtime)
    return orchestrator.run(request)

"""
Multi-Agent Frontend Code Generation Workflow.

A system that generates complete, runnable HTML web pages from
user descriptions using a multi-stage autoregressive approach.

Main components:
- Input Rewriter Agent: Enhances user input to match training distribution
- Stage1 Scaffold Agent: Generates page structure (nodes + scaffold HTML)
- Stage2 Node Expansion Agent: Expands each scaffold node with content
- Stage2 Aggregator: Merges expanded nodes into complete HTML
- Runtime Completion Agent: Repairs and completes HTML for execution
- Validator: Validates and lightly repairs all stage outputs
- Pipeline Orchestrator: Coordinates the entire flow

Usage:
    from workflow import run_pipeline

    result = run_pipeline(
        task_id="test_001",
        raw_user_input="E-commerce Store",
        output_dir="./runs",
        target_mode="html",
    )

    if result.success:
        print(f"HTML saved to: {result.final_html_path}")
"""

from .orchestrator import (
    PipelineRequest,
    PipelineResult,
    run_pipeline,
)
from .runtime import (
    GlobalModelRuntime,
    get_global_runtime,
)
from .agents import (
    InputRewriterAgent,
    Stage1ScaffoldAgent,
    Stage2NodeExpansionAgent,
    Stage2Aggregator,
    RuntimeCompletionAgentHTML,
    Validator,
)

__version__ = "1.0.0"
__all__ = [
    "PipelineRequest",
    "PipelineResult",
    "run_pipeline",
    "GlobalModelRuntime",
    "get_global_runtime",
    "InputRewriterAgent",
    "Stage1ScaffoldAgent",
    "Stage2NodeExpansionAgent",
    "Stage2Aggregator",
    "RuntimeCompletionAgentHTML",
    "Validator",
]

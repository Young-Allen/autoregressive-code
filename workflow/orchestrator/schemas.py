"""
Unified data structures for the multi-agent frontend code generation system.

All schemas use dataclass for simplicity while maintaining type safety.
"""

from dataclasses import dataclass, field
from typing import Optional, List, Dict, Any
from enum import Enum


class GenerationMode(Enum):
    """Output generation mode."""
    HTML = "html"
    REACT = "react"


class NodeStatus(Enum):
    """Status of Stage2 node expansion."""
    SUCCESS = "success"
    FAILED = "failed"
    SKIPPED = "skipped"


@dataclass
class PipelineRequest:
    """Request to run the entire pipeline."""
    task_id: str
    raw_user_input: str
    output_dir: str
    target_mode: str = "html"
    enable_rewriter: bool = True
    enable_validation: bool = True
    device: str = "cuda:0"
    stage1_lora_path: Optional[str] = None
    stage2_lora_path: Optional[str] = None
    config_path_stage1: Optional[str] = None
    config_path_stage2: Optional[str] = None


@dataclass
class RewriterResult:
    """Result from Input Rewriter Agent."""
    raw_user_input: str
    rewritten_prompt: str
    rewrite_applied: bool
    few_shot_used: bool
    reason: str = ""


@dataclass
class Stage1Result:
    """Result from Stage1 Scaffold Agent."""
    rewritten_prompt: str
    scaffold_nodes: List[Dict[str, Any]]
    scaffold_html: str
    raw_output: str
    full_output: str


@dataclass
class Stage2NodeResult:
    """Result from Stage2 Node Expansion Agent for a single node."""
    node_id: int
    target_node_html: str
    expanded_node_html: str
    raw_output: str
    status: NodeStatus
    error_message: Optional[str] = None


@dataclass
class Stage2MergedResult:
    """Result from Stage2 Aggregator."""
    expanded_nodes: List[Stage2NodeResult]
    merged_html: str
    total_nodes: int
    successful_nodes: int
    failed_nodes: int


@dataclass
class RuntimeCompletionResult:
    """Result from Runtime Completion Agent."""
    merged_html: str
    final_html: str
    final_css: str = ""
    final_js: str = ""
    mode: str = "html"
    notes: List[str] = field(default_factory=list)


@dataclass
class ValidationResult:
    """Result from Validator / Repair module."""
    stage1_valid: bool
    stage2_valid: bool
    runtime_valid: bool
    issues: List[str] = field(default_factory=list)
    repairs_applied: List[str] = field(default_factory=list)
    overall_valid: bool = True


@dataclass
class PipelineResult:
    """Complete result from the pipeline."""
    task_id: str
    raw_user_input: str
    output_dir: str
    target_mode: str

    # Intermediate results
    rewriter_result: Optional[RewriterResult] = None
    stage1_result: Optional[Stage1Result] = None
    stage2_result: Optional[Stage2MergedResult] = None
    runtime_result: Optional[RuntimeCompletionResult] = None
    validation_result: Optional[ValidationResult] = None

    # Success flags
    success: bool = False
    error_message: Optional[str] = None

    # Output file paths
    final_html_path: Optional[str] = None
    final_css_path: Optional[str] = None
    final_js_path: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for JSON serialization."""
        return {
            "task_id": self.task_id,
            "raw_user_input": self.raw_user_input,
            "output_dir": self.output_dir,
            "target_mode": self.target_mode,
            "success": self.success,
            "error_message": self.error_message,
            "final_html_path": self.final_html_path,
            "final_css_path": self.final_css_path,
            "final_js_path": self.final_js_path,
        }

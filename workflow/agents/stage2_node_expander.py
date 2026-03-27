"""
Stage2 Node Expansion Agent.

This agent generates the full HTML content for each target scaffold node
based on the webpage description and existing scaffold.

CRITICAL: This implementation strictly follows patterns from
infer/inference_stage2.py. No changes to core logic.
"""

from typing import Dict, Any, Optional, List

from workflow.orchestrator.schemas import Stage2NodeResult, NodeStatus
from workflow.runtime import (
    GlobalModelRuntime,
    clean_output,
)


class Stage2NodeExpansionAgent:
    """
    Agent for expanding individual scaffold nodes into full HTML.

    Uses the exact generation pattern from inference_stage2.py:
    - Uses Stage2 config for system prompt
    - Builds input with webpage description, scaffold nodes, and target node
    - Uses model.generate() with specific parameters
    - Cleans output using same clean_output() function
    """

    def __init__(
        self,
        model_runtime: Optional[GlobalModelRuntime] = None,
    ):
        """
        Initialize Stage2ra Expansion Agent.

        Args:
            model_runtime: Global model runtime instance.
                If None, will get singleton instance.
        """
        self.model_runtime = model_runtime or GlobalModelRuntime()

    def expand_node(
        self,
        webpage_description: str,
        scaffold_nodes: List[Dict[str, Any]],
        scaffold_html: str,
        target_node_id: int,
        target_node_html: str,
        max_new_tokens: int = 1024,
        do_sample: bool = True,
    ) -> Stage2NodeResult:
        """
        Expand a single scaffold node into full HTML content.

        Args:
            webpage_description: Original webpage description
            scaffold_nodes: List of all scaffold nodes
            scaffold_html: The scaffold HTML
            target_node_id: ID of node to expand
            target_node_html: HTML of the target node
            max_new_tokens: Maximum tokens to generate (default: 1024)
            do_sample: Whether to use sampling (default: True as in script)

        Returns:
            Stage2NodeResult with expanded HTML
        """
        print(f"Stage2: Expanding node {target_node_id}...")

        # Build example dict following inference_stage2.py pattern
        example = {
            "instruction": (
                "You are a professional frontend code generation expert. "
                "Generate the full HTML content for the target scaffold node "
                "based on the webpage description and the existing scaffold."
            ),
            "input": self._build_stage2_input(
                webpage_description=webpage_description,
                scaffold_nodes=scaffold_nodes,
                scaffold_html=scaffold_html,
                target_node_id=target_node_id,
                target_node_html=target_node_html,
            ),
        }

        # Get Stage2 config
        cfg = self.model_runtime.get_stage2_config()
        if not cfg:
            raise RuntimeError("Stage2 config not loaded")

        # Build messages using exact method from runtime
        messages = self.model_runtime.build_messages(example, cfg)

        print(f"  Input length: {len(example['input'])} chars")
        print(f"  Generating content (max_tokens={max_new_tokens})...")

        try:
            # Generate using exact parameters from inference_stage2.py
            raw_output = self.model_runtime.generate(
                messages=messages,
                max_new_tokens=max_new_tokens,
                do_sample=do_sample,
                # temperature=0.4,  # Only used if do_sample=True
                num_beams=1,
                repetition_penalty=1.05,
                use_cache=True,
                return_full_text=False,
            )

            # Clean output using exact method from
            cleaned_output = clean_output(raw_output)

            print(f"  Raw output: {len(raw_output)} chars")
            print(f"  Cleaned output: {len(cleaned_output)} chars")

            return Stage2NodeResult(
                node_id=target_node_id,
                target_node_html=target_node_html,
                expanded_node_html=cleaned_output,
                raw_output=raw_output,
                status=NodeStatus.SUCCESS,
            )

        except Exception as e:
            print(f"  Error expanding node {target_node_id}: {e}")
            return Stage2NodeResult(
                node_id=target_node_id,
                target_node_html=target_node_html,
                expanded_node_html=target_node_html,  # Fallback to original
                raw_output="",
                status=NodeStatus.FAILED,
                error_message=str(e),
            )

    def _build_stage2_input(
        self,
        webpage_description: str,
        scaffold_nodes: List[Dict[str, Any]],
        scaffold_html: str,
        target_node_id: int,
        target_node_html: str,
    ) -> str:
        """
        Build Stage2 input string following inference_stage2.py format.

        Format:
        Webpage idea: {description}

        Scaffold nodes:
        {scaffold_nodes_list}

        Existing scaffold:
        {scaffold_html}

        Target scaffold node id: {node_id}
        Target scaffold node:
        {target_node_html}
        """
        # Format scaffold nodes as string
        nodes_str = json.dumps(scaffold_nodes, indent=2)

        # Build input string
        input_str = (
            f"Webpage idea:\n"
            f"{webpage_description}\n\n"
            f"Scaffold nodes:\n"
            f"{nodes_str}\n\n"
            f"Existing scaffold:\n"
            f"{scaffold_html}\n\n"
            f"Target scaffold node id: {target_node_id}\n"
            f"Target scaffold node:\n"
            f"{target_node_html}"
        )

        return input_str

    def expand_all_nodes(
        self,
        webpage_description: str,
        scaffold_nodes: List[Dict[str, Any]],
        scaffold_html: str,
        max_new_tokens: int = 1024,
        do_sample: bool = True,
        skip_failed: bool = True,
    ) -> List[Stage2NodeResult]:
        """
        Expand all scaffold nodes in sequence.

        Args:
            webpage_description: Original webpage description
            scaffold_nodes: List of all scaffold nodes
            scaffold_html: The scaffold HTML
            max_new_tokens: Maximum tokens to generate per node
            do: Whether to use sampling
            skip_failed: If True, continue on node failure

        Returns:
            List of Stage2NodeResult for all nodes
        """
        print("=" * 50)
        print(f"Stage2: Expanding {len(scaffold_nodes)} scaffold nodes")
        print("=" * 50)

        results = []

        for i, node in enumerate(scaffold_nodes):
            node_id = node.get("node_id", i)
            node_html = node.get("node", "")

            result = self.expand_node(
                webpage_description=webpage_description,
                scaffold_nodes=scaffold_nodes,
                scaffold_html=scaffold_html,
                target_node_id=node_id,
                target_node_html=node_html,
                max_new_tokens=max_new_tokens,
                do_sample=do_sample,
            )

            results.append(result)

            # Stop if failed and not skipping
            if result.status == NodeStatus.FAILED and not skip_failed:
                print(f"Stopping due to failure at node {node_id}")
                break

        print(f"Stage2: Completed expanding {len(results)} nodes")
        print(f"  Successful: {sum(1 for r in results if r.status == NodeStatus.SUCCESS)}")
        print(f"  Failed: {sum(1 for r in results if r.status == NodeStatus.FAILED)}")
        print("=" * 50)
        print()

        return results


import json


def expand_stage2_nodes(
    webpage_description: str,
    scaffold_nodes: List[Dict[str, Any]],
    scaffold_html: str,
    model_runtime: Optional[GlobalModelRuntime] = None,
    max_new_tokens: int = 1024,
    do_sample: bool = True,
    expand_all: bool = True,
) -> List[Stage2NodeResult]:
    """
    Convenience function to expand Stage2 nodes.

    Args:
        webpage_description: Original webpage description
        scaffold_nodes: List of scaffold nodes
        scaffold_html: The scaffold HTML
        model_runtime: Global model runtime instance
        max_new_tokens: Maximum tokens to generate
        do_sample: Whether to use sampling
        expand_all: If True, expand all nodes; otherwise expand first only

    Returns:
        List of Stage2NodeResult
    """
    agent = Stage2NodeExpansionAgent(model_runtime=model_runtime)

    if expand_all:
        return agent.expand_all_nodes(
            webpage_description=webpage_description,
            scaffold_nodes=scaffold_nodes,
            scaffold_html=scaffold_html,
            max_new_tokens=max_new_tokens,
            do_sample=do_sample,
        )
    else:
        # Only expand first node
        if scaffold_nodes:
            node = scaffold_nodes[0]
            node_id = node.get("node_id", 0)
            node_html = node.get("node", "")
            return [agent.expand_node(
                webpage_description=webpage_description,
                scaffold_nodes=scaffold_nodes,
                scaffold_html=scaffold_html,
                target_node_id=node_id,
                target_node_html=node_html,
                max_new_tokens=max_new_tokens,
                do_sample=do_sample,
            )]
        return []

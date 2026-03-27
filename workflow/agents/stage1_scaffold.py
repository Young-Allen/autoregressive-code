"""
Stage1 Scaffold Agent.

This agent generates the webpage scaffold structure (scaffold node list
and scaffold HTML) based on the user's description.

CRITICAL: This implementation strictly follows patterns from
infer/inference_stage1.py. No changes to core logic.
"""

import json
import re
from typing import Dict, Any, Optional

from workflow.orchestrator.schemas import Stage1Result
from workflow.runtime import (
    GlobalModelRuntime,
    clean_output,
)


class Stage1ScaffoldAgent:
    """
    Agent for generating webpage scaffold structure.

    Uses the exact generation pattern from inference_stage1.py:
    - Uses Stage1 config for system prompt
    - Uses model.generate() with specific parameters
    - Cleans output using the same clean_output() function
    """

    def __init__(
        self,
        model_runtime: Optional[GlobalModelRuntime] = None,
    ):
        """
        Initialize Stage1 Scaffold Agent.

        Args:
            model_runtime: Global model runtime instance.
                If None, will get the singleton instance.
        """
        self.model_runtime = model_runtime or GlobalModelRuntime()

    def generate_scaffold(
        self,
        prompt_description: str,
        max_new_tokens: int = 256,
        do_sample: bool = False,
    ) -> Stage1Result:
        """
        Generate scaffold nodes and scaffold HTML from description.

        Args:
            prompt_description: Webpage description
            max_new_tokens: Maximum tokens to generate (default: 256 as in script)
            do_sample: Whether to use sampling (default: False as in script)

        Returns:
            Stage1Result containing scaffold nodes and HTML
        """
        print("=" * 50)
        print("Stage1: Generating scaffold structure")
        print("=" * 50)

        # Build example dict following inference_stage1.py pattern
        example = {
            "instruction": (
                "You are a professional frontend code generation expert. "
                "Generate the webpage scaffold structure based on the user's description, "
                "including both the scaffold node list and the corresponding scaffold HTML."
            ),
            "input": prompt_description,
        }

        # Get Stage1 config
        cfg = self.model_runtime.get_stage1_config()
        if not cfg:
            raise RuntimeError("Stage1 config not loaded")

        # Build messages using exact method from runtime
        messages = self.model_runtime.build_messages(example, cfg)

        print(f"Input description length: {len(prompt_description)} chars")
        print(f"Generating scaffold (max_tokens={max_new_tokens})...")

        # Generate using exact parameters from inference_stage1.py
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

        print(f"Raw output length: {len(raw_output)} chars")
        print(f"Cleaned output length: {len(cleaned_output)} chars")

        # Parse scaffold nodes and HTML from output
        scaffold_nodes, scaffold_html = self._parse_scaffold_output(cleaned_output)

        print(f"Parsed {len(scaffold_nodes)} scaffold nodes")
        print(f"Scaffold HTML length: {len(scaffold_html)} chars")
        print("=" * 50)
        print()

        return Stage1Result(
            rewritten_prompt=prompt_description,
            scaffold_nodes=scaffold_nodes,
            scaffold_html=scaffold_html,
            raw_output=raw_output,
            full_output=raw_output,  # For compatibility
        )

    def _parse_scaffold_output(
        self,
        output: str,
    ) -> tuple[list[Dict[str, Any]], str]:
        """
        Parse scaffold nodes and HTML from Stage1 output.

        Args:
            output: Raw output text from Stage1 model

        Returns:
            Tuple of (scaffold_nodes list, scaffold_html string)

        Expected output format from training:
        Usually contains:
        - A list of scaffold nodes in JSON or list format
        - A scaffold HTML section

        This is a best-effort parser; if exact format varies,
        it will attempt to extract what it can.
        """
        scaffold_nodes = []
        scaffold_html = output

        # Try to find JSON list of nodes
        # Look for patterns like: [ ... ] or "scaffold_nodes": [ ... ]
        list_pattern = r'\[\s*\{.*?\}\s*\]'

        # Try to find a JSON list
        json_matches = re.findall(list_pattern, output, re.DOTALL)
        if json_matches:
            # Try the longest match (most complete)
            best_match = max(json_matches, key=len)
            try:
                scaffold_nodes = json.loads(best_match)
                print(f"Successfully parsed scaffold nodes from JSON")
            except json.JSONDecodeError:
                print(f"Failed to parse scaffold nodes as JSON")
                scaffold_nodes = []

        # If no nodes found, try alternative parsing
        if not scaffold_nodes:
            # Look for patterns like:
            # - Node 0: <div>...</div>
            # - { "node_id": 0, "node": "..." }
            node_pattern = r'\{\s*"node_id"\s*:\s*(\d+)\s*,\s*"node"\s*:\s*"([^"]+)"\s*\}'
            matches = re.findall(node_pattern, output, re.DOTALL)
            if matches:
                for node_id, node_html in matches:
                    scaffold_nodes.append({
                        "node_id": int(node_id),
                        "node": node_html
                    })
                print(f"Parsed {len(scaffold_nodes)} nodes from regex")

        # Extract scaffold HTML
        # Look for common patterns:
        # - "scaffold HTML": ...
        # - "scaffold": ...
        # - "HTML": ...
        # Or if nodes found, HTML might be in a separate section

        html_patterns = [
            r'(?:scaffold\s*)?(?:HTML)?\s*[:=]\s*(```(?:html)?\s*([\s\S]*?)```)',
            r'(?:scaffold\s*)?(?:HTML)?\s*[:=]\s*([\s\S]*?)(?=\n\n|\Z)',
        ]

        for pattern in html_patterns:
            html_match = re.search(pattern, output, re.DOTALL | re.IGNORECASE)
            if html_match:
                html_content = html_match.group(1) if len(html_match.groups()) == 1 else html_match.group(2)
                if html_content:
                    # Clean up HTML content
                    html_content = re.sub(r'```\s*(html)?\s*', '', html_content, flags=re.IGNORECASE)
                    html_content = html_content.strip()
                    if html_content:
                        scaffold_html = html_content
                        print("Extracted scaffold HTML")
                        break

        # If still no separate HTML section, try to use nodes to build it
        if not scaffold_html or scaffold_html == output:
            if scaffold_nodes:
                # Try to build HTML from nodes
                html_parts = []
                for node in scaffold_nodes:
                    node_html = node.get("node", "")
                    if node_html:
                        html_parts.append(node_html)
                if html_parts:
                    scaffold_html = '\n'.join(html_parts)
                    print("Built scaffold HTML from nodes")

        return scaffold_nodes, scaffold_html


def generate_stage1_scaffold(
    prompt_description: str,
    model_runtime: Optional[GlobalModelRuntime] = None,
    max_new_tokens: int = 256,
    do_sample: bool = False,
) -> Stage1Result:
    """
    Convenience function to generate Stage1 scaffold.

    Args:
        prompt_description: Webpage description
        model_runtime: Global model runtime instance
        max_new_tokens: Maximum tokens to generate
        do_sample: Whether to use sampling

    Returns:
        Stage1Result
    """
    agent = Stage1ScaffoldAgent(model_runtime=model_runtime)
    return agent.generate_scaffold(
        prompt_description=prompt_description,
        max_new_tokens=max_new_tokens,
        do_sample=do_sample,
    )

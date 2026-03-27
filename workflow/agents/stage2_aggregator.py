"""
Stage2 Aggregator.

This module merges the expanded node results from Stage2 back into
the scaffold HTML to create a complete page.
"""

import re
from typing import Dict, Any, List, Optional

from workflow.orchestrator.schemas import Stage2MergedResult, Stage2NodeResult, NodeStatus


class Stage2Aggregator:
    """
    Aggregator for merging Stage2 node expansions into complete HTML.

    Handles:
    - Replacing scaffold node placeholders with expanded content
    - Building merged HTML
    - Handling node failures gracefully
    """

    def __init__(self):
        """Initialize aggregator."""
        pass

    def aggregate(
        self,
        scaffold_nodes: List[Dict[str, Any]],
        scaffold_html: str,
        expanded_results: List[Stage2NodeResult],
    ) -> Stage2MergedResult:
        """
        Aggregate expanded nodes into merged HTML.

        Args:
            scaffold_nodes: Original scaffold nodes from Stage1
            scaffold_html: Original scaffold HTML from Stage1
            expanded_results: Stage2 expansion results for each node

        Returns:
            Stage2MergedResult with merged HTML
        """
        print("=" * 50)
        print("Stage2 Aggregator: Merging node expansions")
        print("=" * 50)

        # Build mapping of node_id to expanded HTML
        node_expansions: Dict[int, Stage2NodeResult] = {}
        for result in expanded_results:
            node_expansions[result.node_id] = result

        # Count statistics
        total_nodes = len(scaffold_nodes)
        successful_nodes = sum(
            1 for r in expanded_results if r.status == NodeStatus.SUCCESS
        )
        failed_nodes = sum(
            1 for r in expanded_results if r.status == NodeStatus.FAILED
        )

        print(f"Total nodes: {total_nodes}")
        print(f"Successful expansions: {successful_nodes}")
        print(f"Failed expansions: {failed_nodes}")

        # Merge HTML
        merged_html = self._merge_html(
            scaffold_html=scaffold_html,
            scaffold_nodes=scaffold_nodes,
            node_expansions=node_expansions,
        )

        print(f"Merged HTML length: {len(merged_html)} chars")
        print("=" * 50)
        print()

        return Stage2MergedResult(
            expanded_nodes=expanded_results,
            merged_html=merged_html,
            total_nodes=total_nodes,
            successful_nodes=successful_nodes,
            failed_nodes=failed_nodes,
        )

    def _merge_html(
        self,
        scaffold_html: str,
        scaffold_nodes: List[Dict[str, Any]],
        node_expansions: Dict[int, Stage2NodeResult],
    ) -> str:
        """
        Merge expanded HTML into scaffold.

        Strategy:
        1. Try to find and replace node HTML in scaffold
        2. If exact replacement fails, try regex-based replacement
        3. If all else fails, build HTML from scratch using expansions

        Args:
            scaffold_html: Original scaffold HTML
            scaffold_nodes: Original scaffold nodes
            node_expansions: Node ID to expansion result mapping

        Returns:
        """
        merged = scaffold_html

        # Try exact replacement first
        for node in scaffold_nodes:
            node_id = node.get("node_id", -1)
            original_node_html = node.get("node", "")

            if node_id in node_expansions:
                result = node_expansions[node_id]
                if result.status == NodeStatus.SUCCESS:
                    expanded_html = result.expanded_node_html

                    # Try exact string replacement
                    if original_node_html and original_node_html in merged:
                        merged = merged.replace(original_node_html, expanded_html, 1)
                        print(f"  Replaced node {node_id} (exact match)")
                    else:
                        # Try regex-based replacement
                        if original_node_html:
                            # Escape special regex characters
                            escaped = re.escape(original_node_html)
                            merged = re.sub(escaped, expanded_html, merged, count=1)
                            print(f"  Replaced node {node_id} (regex match)")
                        else:
                            print(f"  Node {node_id} has no original HTML to replace")

        # Check if any replacements were made
        if merged == scaffold_html:
            print("Warning: No replacements made in merged HTML")
            print("Attempting to build HTML from scratch...")
            merged = self._build_html_from_scratch(
                scaffold_nodes=scaffold_nodes,
                node_expansions=node_expansions,
                scaffold_html=scaffold_html,
            )

        return merged

    def _build_html_from_scratch(
        self,
        scaffold_nodes: List[Dict[str, Any]],
        node_expansions: Dict[int, Stage2NodeResult],
        scaffold_html: str,
    ) -> str:
        """
        Build HTML from scratch when replacement fails.

        Strategy:
        1. Extract any HTML structure (head, body tags) from scaffold
        2. Replace content area with expanded nodes
        3. If no structure found, just concatenate expansions

        Args:
            scaffold_nodes: Original scaffold nodes
            node_expansions: Node ID to expansion result mapping
            scaffold_html: Original scaffold HTML

        Returns:
        """
        # Try to extract HTML skeleton
        html_start = ""
        html_end = ""

        # Look for common HTML patterns
        body_match = re.search(r'<body[^>]*>(.*?)</body>', scaffold_html, re.DOTALL)
        if body_match:
            # Found body tags
            body_content = body_match.group(1)

            # Find everything before first node content
            html_start = scaffold_html[:body_match.start(1)]
            html_end = scaffold_html[body_match.end(1):]

            # Build body content from expanded nodes
            expanded_contents = []
            for node in scaffold_nodes:
                node_id = node.get("node_id", -1)
                if node_id in node_expansions:
                    result = node_expansions[node_id]
                    if result.status == NodeStatus.SUCCESS:
                        expanded_contents.append(result.expanded_node_html)
                    else:
                        expanded_contents.append(result.target_node_html)

            return html_start + '\n'.join(expanded_contents) + html_end

        # If no body tags found, try html tags
        html_match = re.search(r'<html[^>]*>.*</html>', scaffold_html, re.DOTALL)
        if html_match:
            # Found html tags - use expanded content between them
            expanded_contents = []
            for node in scaffold_nodes:
                node_id = node.get("node_id", -1)
                if node_id in node_expansions:
                    result = node_expansions[node_id]
                    if result.status == NodeStatus.SUCCESS:
                        expanded_contents.append(result.expanded_node_html)
                    else:
                        expanded_contents.append(result.target_node_html)

            # Keep original HTML wrapper, replace body content
            if '<body' in scaffold_html and '</body>' in scaffold_html:
                before_body = scaffold_html.split('<body', 1)[0] + '<body' + scaffold_html.split('<body', 1)[1].split('>', 1)[0] + '>'
                after_body = scaffold_html.split('</body>', 1)[1]
                return before_body + '\n'.join(expanded_contents) + after_body

        # Fallback: just concatenate with basic HTML structure
        expanded_contents = []
        for node in scaffold_nodes:
            node_id = node.get("node_id", -1)
            if node_id in node_expansions:
                result = node_expansions[node_id]
                if result.status == NodeStatus.SUCCESS:
                    expanded_contents.append(result.expanded_node_html)
                else:
                    expanded_contents.append(result.target_node_html)

        if not expanded_contents:
            return scaffold_html

        # Check if original has <html> tags
        if '<html' in scaffold_html:
            # Extract any head content
            head_match = re.search(r'<head[^>]*>(.*?)</head>', scaffold_html, re.DOTALL)
            head_content = head_match.group(0) if head_match else ""

            # Build complete HTML
            body_content = '\n'.join(expanded_contents)
            return f'''<!DOCTYPE html>
<html>
{head_content if head_content else '<head><meta charset="UTF-8"><title>Generated Page</title></head>'}
<body>
{body_content}
</body>
</html>'''

        # No HTML structure at all - return expanded content
        return '\n'.join(expanded_contents)


def aggregate_stage2_results(
    scaffold_nodes: List[Dict[str, Any]],
    scaffold_html: str,
    expanded_results: List[Stage2NodeResult],
) -> Stage2MergedResult:
    """
    Convenience function to aggregate Stage2 results.

    Args:
        scaffold_nodes: Original scaffold nodes
        scaffold_html: Original scaffold HTML
        expanded_results: Stage2 expansion results

    Returns:
        Stage2MergedResult
    """
    aggregator = Stage2Aggregator()
    return aggregator.aggregate(
        scaffold_nodes=scaffold_nodes,
        scaffold_html=scaffold_html,
        expanded_results=expanded_results,
    )

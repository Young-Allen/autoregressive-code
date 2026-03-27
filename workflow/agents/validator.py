"""
Validator / Repair module.

This module validates results at each pipeline stage and
applies light repairs when possible.
"""

import re
from typing import List, Optional

from workflow.orchestrator.schemas import (
    ValidationResult,
    Stage1Result,
    Stage2MergedResult,
    RuntimeCompletionResult,
)


class Validator:
    """
    Validator for pipeline stage results.

    Performs basic validity checks and light repairs.
    """

    def __init__(self):
        """Initialize validator."""
        pass

    def validate_stage1(
        self,
        result: Stage1Result,
        do_repair: bool = True,
    ) -> ValidationResult:
        """
        Validate Stage1 result.

        Args:
            result: Stage1 result to validate
            do_repair: Whether to apply light repairs

        Returns:
        ValidationResult
        """
        issues = []
        repairs = []

        print("=" * 50)
        print("Validator: Checking Stage1 result")
        print("=" * 50)

        # Check if scaffold nodes exist
        if not result.scaffold_nodes:
            issues.append("Stage1: No scaffold nodes generated")

        # Check scaffold HTML
        if not result.scaffold_html or not result.scaffold_html.strip():
            issues.append("Stage1: Empty scaffold HTML")

        # Check raw output
        if not result.raw_output or not result.raw_output.strip():
            issues.append("Stage1: Empty raw output")

        # Light repairs if enabled
        if do_repair:
            # Clean extra whitespace
            if result.scaffold_html:
                original = result.scaffold_html
                result.scaffold_html = result.scaffold_html.strip()
                if original != result.scaffold_html:
                    repairs.append("Cleaned scaffold HTML whitespace")

            # Validate node IDs are unique
            node_ids = [n.get("node_id") for n in result.scaffold_nodes]
            if len(node_ids) != len(set(node_ids)):
                issues.append("Stage1: Duplicate node IDs found")
                # Try to fix
                seen = set()
                for node in result.scaffold_nodes:
                    current_id = node.get("node_id")
                    if current_id in seen:
                        node["node_id"] = max(seen) + 1
                    seen.add(node["node_id"])
                repairs.append("Fixed duplicate node IDs")

        # Check for HTML injection patterns
        dangerous_patterns = [
            r'<script[^>]*>.*?window\.location',
            r'<iframe[^>]*>.*?javascript:',
        ]

        html_lower = result.scaffold_html.lower()
        for pattern in dangerous_patterns:
            if re.search(pattern, html_lower, re.DOTALL):
                issues.append(f"Stage1: Potentially dangerous pattern detected: {pattern}")

        print(f"Issues found: {len(issues)}")
        for issue in issues:
            print(f"  - {issue}")

        print(f"Repairs applied: {len(repairs)}")
        for repair in repairs:
            print(f"  - {repair}")

        print("=" * 50)
        print()

        return ValidationResult(
            stage1_valid=len(issues) == 0,
            stage2_valid=True,  # Not checked here
            runtime_valid=True,  # Not checked here
            issues=issues,
            repairs_applied=repairs,
            overall_valid=len(issues) == 0,
        )

    def validate_stage2(
        self,
        result: Stage2MergedResult,
        do_repair: bool = True,
    ) -> ValidationResult:
        """
        Validate Stage2 result.

        Args:
            result: Stage2 result to validate
            do_repair: Whether to apply light repairs

        Returns:
        ValidationResult
        """
        issues = []
        repairs = []

        print("=" * 50)
        print("Validator: Checking Stage2 result")
        print("=" * 50)

        # Check if any successful expansions
        if result.successful_nodes == 0:
            issues.append("Stage2: No successful node expansions")

        # Check merged HTML
        if not result.merged_html or not result.merged_html.strip():
            issues.append("Stage2: Empty merged HTML")

        # Check if all nodes were processed
        if len(result.expanded_nodes) != result.total_nodes:
            issues.append(
                f"Stage2: Not all nodes processed "
                f"({len(result.expanded_nodes)}/{result.total_nodes})"
            )

        # Light repairs if enabled
        if do_repair:
            # Clean merged HTML
            original = result.merged_html
            result.merged_html = result.merged_html.strip()
            if original != result.merged_html:
                repairs.append("Cleaned merged HTML whitespace")

        print(f"Total nodes: {result.total_nodes}")
        print(f"Successful: {result.successful_nodes}")
        print(f"Failed: {result.failed_nodes}")
        print(f"Issues found: {len(issues)}")

        for issue in issues:
            print(f"  - {issue}")

        print(f"Repairs applied: {len(repairs)}")
        for repair in repairs:
            print(f"  - {repair}")

        print("=" * 50)
        print()

        return ValidationResult(
            stage1_valid=True,  # Not checked here
            stage2_valid=len(issues) == 0,
            runtime_valid=True,  # Not checked here
            issues=issues,
            repairs_applied=repairs,
            overall_valid=len(issues) == 0,
        )

    def validate_runtime(
        self,
        result: RuntimeCompletionResult,
        do_repair: bool = True,
    ) -> ValidationResult:
        """
        Validate Runtime Completion result.

        Args:
            result: Runtime completion result to validate
            do_repair: Whether to apply light repairs

        Returns:
        ValidationResult
        """
        issues = []
        repairs = []

        print("=" * 50)
        print("Validator: Checking Runtime Completion result")
        print("=" * 50)

        # Check if final HTML exists
        if not result.final_html or not result.final_html.strip():
            issues.append("Runtime: Empty final HTML")

        # Check for basic HTML structure
        has_doctype = result.final_html.strip().upper().startswith('<!DOCTYPE')
        has_html_tag = '<html' in result.final_html.lower()
        has_head_tag = '<head' in result.final_html.lower()
        has_body_tag = '<body' in result.final_html.lower()

        if not has_doctype:
            issues.append("Runtime: Missing DOCTYPE declaration")

        if not has_html_tag:
            issues.append("Runtime: Missing HTML tag")

        if not has_head_tag:
            issues.append("Runtime: Missing HEAD tag")

        if not has_body_tag:
            issues.append("Runtime: Missing BODY tag")

        # Check tag balance
        issues.extend(self._check_tag_balance(result.final_html))

        # Light repairs if enabled
        if do_repair:
            original = result.final_html

            # Ensure DOCTYPE
            if not has_doctype:
                result.final_html = f'<!DOCTYPE html>\n{result.final_html}'
                repairs.append("Added DOCTYPE declaration")

            # Check for unclosed HTML tag
            open_html = result.final_html.count('<html')
            close_html = result.final_html.count('</html>')
            if open_html > close_html:
                result.final_html += '</html>'
                repairs.append("Added missing </html> tag")

            # Check for unclosed BODY tag
            open_body = result.final_html.count('<body')
            close_body = result.final_html.count('</body>')
            if open_body > close_body:
                # Insert before closing </html>
                result.final_html = result.final_html.replace(
                    '</html>',
                    '</body></html>'
                )
                repairs.append("Added missing </body> tag")

        print(f"Issues found: {len(issues)}")
        for issue in issues:
            print(f"  - {issue}")

        print(f"Repairs applied: {len(repairs)}")
        for repair in repairs:
            print(f"  - {repair}")

        print("=" * 50)
        print()

        return ValidationResult(
            stage1_valid=True,  # Not checked here
            stage2_valid=True,  # Not checked here
            runtime_valid=len(issues) == 0,
            issues=issues,
            repairs_applied=repairs,
            overall_valid=len(issues) == 0,
        )

    def _check_tag_balance(self, html: str) -> List[str]:
        """
        Check for unbalanced tags in HTML.

        Returns:
            List of issues found
        """
        issues = []

        # Common paired tags
        paired_tags = [
            'html', 'head', 'body', 'div', 'span', 'p',
            'ul', 'ol', 'li', 'table', 'tr', 'td', 'th',
            'h1', 'h2', 'h3', 'h4', 'h5', 'h6',
            'style', 'script', 'nav', 'header', 'footer',
            'main', 'section', 'article', 'aside',
        ]

        for tag in paired_tags:
            # Count opening tags (simplified - doesn't handle comments)
            open_pattern = f'<{tag}(?:\\\\s|/|>)'
            close_pattern = f'</{tag}>'

            # Use simple counting - not perfect but works for basic validation
            open_count = len(re.findall(open_pattern, html))
            close_count = html.count(close_pattern)

            if open_count > close_count:
                issues.append(
                    f"Runtime: {open_count - close_count} unclosed <{tag}> tag(s)"
                )
            elif close_count > open_count:
                issues.append(
                    f"Runtime: {close_count - open_count} extra </{tag}> tag(s)"
                )

        return issues

    def validate_full_pipeline(
        self,
        stage1_result: Optional[Stage1Result] = None,
        stage2_result: Optional[Stage2MergedResult] = None,
        runtime_result: Optional[RuntimeCompletionResult] = None,
        do_repair: bool = True,
    ) -> ValidationResult:
        """
        Validate all pipeline stages.

        Args:
            stage1_result: Stage1 result (optional)
            stage2_result: Stage2 result (optional)
            runtime_result: Runtime completion result (optional)
            do_repair: Whether to apply light repairs

        Returns:
        ValidationResult
        """
        all_issues = []
        all_repairs = []

        stage1_valid = True
        stage2_valid = True
        runtime_valid = True

        if stage1_result:
            v = self.validate_stage1(stage1_result, do_repair=do_repair)
            stage1_valid = v.stage1_valid
            all_issues.extend(v.issues)
            all_repairs.extend(v.repairs_applied)

        if stage2_result:
            v = self.validate_stage2(stage2_result, do_repair=do_repair)
            stage2_valid = v.stage2_valid
            all_issues.extend(v.issues)
            all_repairs.extend(v.repairs_applied)

        if runtime_result:
            v = self.validate_runtime(runtime_result, do_repair=do_repair)
            runtime_valid = v.runtime_valid
            all_issues.extend(v.issues)
            all_repairs.extend(v.repairs_applied)

        overall_valid = stage1_valid and stage2_valid and runtime_valid

        return ValidationResult(
            stage1_valid=stage1_valid,
            stage2_valid=stage2_valid,
            runtime_valid=runtime_valid,
            issues=all_issues,
            repairs_applied=all_repairs,
            overall_valid=overall_valid,
        )


def validate_pipeline(
    stage1_result: Optional[Stage1Result] = None,
    stage2_result: Optional[Stage2MergedResult] = None,
    runtime_result: Optional[RuntimeCompletionResult] = None,
    do_repair: bool = True,
) -> ValidationResult:
    """
    Convenience function to validate pipeline results.

    Args:
        stage1_result: Stage1 result
        stage2_result: Stage2 result
        runtime_result: Runtime completion result
        do_repair: Whether to apply light repairs

    Returns:
        ValidationResult
    """
    validator = Validator()
    return validator.validate_full_pipeline(
        stage1_result=stage1_result,
        stage2_result=stage2_result,
        runtime_result=runtime_result,
        do_repair=do_repair,
    )

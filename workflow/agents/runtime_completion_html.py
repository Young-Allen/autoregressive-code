"""
Runtime Completion Agent (HTML).

This agent takes the merged HTML from Stage2 and repairs/completes it
into a fully functional, directly runnable HTML page.

It does NOT change the semantic content or overall layout, only:
- Fixes invalid HTML structure
- Adds missing dependencies (Tailwind CDN)
- Closes unclosed tags
- Adds necessary meta tags
- Fixes small code issues
"""

import re
from typing import Optional, List, Dict, Any

from workflow.orchestrator.schemas import RuntimeCompletionResult


# Runtime completion instruction
REPAIR_INSTRUCTION = (
    "You are a professional frontend code repair expert. "
    "Repair the given HTML so it becomes a complete, valid, directly runnable webpage. "
    "Preserve the original structure, layout, and content as much as possible. "
    "Do not significantly rewrite the page. "
    "Only fix missing dependencies, invalid or incomplete HTML structure, and small code issues. "
    "If Tailwind utility classes are used, make sure the required Tailwind CDN is included. "
    "If you need pictures in the code, you can add some online pictures for both use. "
    "Return only the repaired full HTML code. "
    "Do not output explanations. "
    "Do not output markdown."
)


class RuntimeCompletionAgentHTML:
    """
    Agent for completing HTML to make it directly runnable.

    Uses heuristic repair strategies:
    1. HTML structure validation and repair
    2. Dependency injection (Tailwind CDN)
    3. Tag matching and closing
    4. Meta tag completion
    """

    def __init__(
        self,
        model: Optional[Any] = None,
        tokenizer: Optional[Any] = None,
        use_llm_for_repair: bool = False,
    ):
        """
        Initialize Runtime Completion Agent.

        Args:
            model: Optional LLM model for advanced repair
            tokenizer: Optional tokenizer for LLM repair
            use_llm_for_repair: Whether to use LLM (slower but more robust)
        """
        self.model = model
        self.tokenizer = tokenizer
        self.use_llm_for_repair = use_llm_for_repair

    def complete(
        self,
        merged_html: str,
        description: Optional[str] = None,
    ) -> RuntimeCompletionResult:
        """
        Complete the HTML to make it directly runnable.

        Args:
            merged_html: The merged HTML from Stage2
            description: Original webpage description (for context)

        Returns:
            RuntimeCompletionResult with final HTML
        """
        print("=" * 50)
        print("Runtime Completion: Repairing HTML")
        print("=" * 50)

        notes = []

        # Step 1: Basic HTML structure validation
        html = self._ensure_html_structure(merged_html)
        if html != merged_html:
            notes.append("Added missing HTML structure tags")

        # Step 2: Add Tailwind CDN if needed
        html = self._ensure_tailwind_cdn(html)
        if "tailwind" in html.lower() and "tailwindcdn" not in html.lower():
            notes.append("Added Tailwind CDN")

        # Step 3: Add meta tags
        html = self._ensure_meta_tags(html)

        # Step 4: Fix unclosed tags
        html = self._fix_unclosed_tags(html)

        # Step 5: Add DOCTYPE if missing
        html = self._ensure_doctype(html)

        # Step 6: Fix self-closing tags
        html = self._fix_self_closing_tags(html)

        # Step 7: Remove empty divs
        html = self._clean_empty_elements(html)

        # Step 8: Fix common issues
        html = self._fix_common_issues(html)

        print(f"Original length: {len(merged_html)} chars")
        print(f"Final length: {len(html)} chars")
        print(f"Applied {len(notes)} repairs")
        for note in notes:
            print(f"  - {note}")
        print("=" * 50)
        print()

        return RuntimeCompletionResult(
            merged_html=merged_html,
            final_html=html,
            final_css="",
            final_js="",
            mode="html",
            notes=notes,
        )

    def _ensure_html_structure(self, html: str) -> str:
        """Ensure HTML has basic structure (html, head, body tags)."""
        if not html.strip():
            return self._create_minimal_html()

        # Check for html tag
        has_html = '<html' in html.lower()
        has_head = '<head' in html.lower()
        has_body = '<body' in html.lower()

        if has_html and has_head and has_body:
            return html

        # If missing html tag, wrap in minimal structure
        if not has_html:
            # Extract content for body
            body_content = html
            if has_body:
                body_match = re.search(r'<body[^>]*>(.*?)</body>', html, re.DOTALL)
                if body_match:
                    body_content = body_match.group(1)
                else:
                    body_match = re.search(r'<body[^>]*>(.*)', html, re.DOTALL)
                    if body_match:
                        body_content = body_match.group(1)

            return self._create_minimal_html(body_content=body_content)

        # Has html but missing head or body
        if has_html:
            # Add head if missing
            if not has_head:
                html = re.sub(
                    r'<html([^>]*)>',
                    r'<html\1><head><meta charset="UTF-8"><meta name="viewport" content="width=device-width, initial-scale=1.0"><title>Generated Page</title></head>',
                    html,
                    count=1,
                )

            # Add body if missing
            if not has_body:
                # Extract any content between html tags
                content_match = re.search(r'<html[^>]*>(.*?)</html>', html, re.DOTALL)
                if content_match:
                    content = content_match.group(1)
                    html = re.sub(
                        r'<html([^>]*)>.*?</html>',
                        f'<html\\1><body>{content}</body>',
                        html,
                        count=1,
                        flags=re.DOTALL,
                    )
                else:
                    html = re.sub(
                        r'<html([^>]*)>',
                        r'<html\1><body>',
                        html,
                        count=1,
                    )
                    html += '</body>'

        return html

    def _ensure_tailwind_cdn(self, html: str) -> str:
        """Add Tailwind CDN if classes suggest Tailwind usage."""
        # Check for Tailwind utility classes
        tailwind_indicators = [
            'class="', "bg-", "text-", "flex", "grid", "p-", "m-",
            "w-", "h-", "container", "mx-", "my-", "justify-"
        ]

        uses_tailwind = any(indicator in html for indicator in tailwind_indicators)

        if uses_tailwind and "tailwindcss" not in html.lower():
            # Add CDN in head
            cdn = '<link href="https://cdn.jsdelivr.net/npm/tailwindcss@2.2.19/dist/tailwind.min.css" rel="stylesheet" />'

            if '<head' in html:
                html = re.sub(
                    r'<head([^>]*)>',
                    f'<head\\1>{cdn}',
                    html,
                    count=1,
                )
            else:
                # Add head with CDN
                html = re.sub(
                    r'<html([^>]*)>',
                    f'<html\\1><head>{cdn}<meta charset="UTF-8"><title>Generated Page</title></head>',
                    html,
                    count=1,
                )

        return html

    def _ensure_meta_tags(self, html: str) -> str:
        """Ensure essential meta tags are present."""
        meta_charset = '<meta charset="UTF-8"'
        meta_viewport = '<meta name="viewport"'

        if '<head' in html:
            # Add charset if missing
            if meta_charset not in html:
                html = re.sub(
                    r'<head([^>]*)>',
                    f'<head\\1>{meta_charset}>',
                    html,
                    count=1,
                )

            # Add viewport if missing
            if meta_viewport not in html:
                html = re.sub(
                    r'<head([^>]*)>',
                    f'<head\\1><meta name="viewport" content="width=device-width, initial-scale=1.0">',
                    html,
                    count=1,
                )

        return html

    def _fix_unclosed_tags(self, html: str) -> str:
        """Fix commonly unclosed tags."""
        # Tags that should be closed
        tags_to_close = ['div', 'span', 'p', 'a', 'li', 'td', 'th', 'h1', 'h2', 'h3', 'h4', 'h5', 'h6']

        for tag in tags_to_close:
            open_count = html.count(f'<{tag}')
            close_count = html.count(f'</{tag}>')

            # Need to add closing tags
            if open_count > close_count:
                diff = open_count - close_count
                # Add closing tags at the end
                closing_tags = f'</{tag}>' * diff

                # Try to insert before </body>
                if '</body>' in html:
                    html = html.replace('</body>', closing_tags + '</body>')
                elif '</html>' in html:
                    html = html.replace('</html>', closing_tags + '</html>')
                else:
                    html += closing_tags

        return html

    def _ensure_doctype(self, html: str) -> str:
        """Add DOCTYPE declaration if missing."""
        if not html.strip().upper().startswith('<!DOCTYPE'):
            return f'<!DOCTYPE html>\n{html}'
        return html

    def _fix_self_closing_tags(self, html: str) -> str:
        """Fix self-closing tags that might be missing slash."""
        # Common void elements
        void_elements = ['img', 'input', 'br', 'hr', 'meta', 'link']

        for tag in void_elements:
            # Fix patterns like <img src="..."> to <img src="..." />
            pattern = f'<{tag}([^/>]*?)(?<!/)>'
            replacement = f'<{tag}\\1 />'
            html = re.sub(pattern, replacement, html)

        return html

    def _clean_empty_elements(self, html: str) -> str:
        """Remove or clean up empty elements."""
        # Remove empty style or script tags
        html = re.sub(r'<style>\s*</style>', '', html)
        html = re.sub(r'<script>\s*</script>', '', html)

        return html

    def _fix_common_issues(self, html: str) -> str:
        """Fix common HTML issues."""
        # Fix double slashes in class attributes
        html = re.sub(r'class="([^"]*?)\\+([^"]*?)"', r'class="\1\2"', html)

        # Fix escaped quotes in attributes
        html = html.replace('\"', '"')

        # Remove extra backslashes
        html = html.replace('\\', '')

        # Fix broken CSS class format
        html = re.sub(r'class="(.+?)"', lambda m: f'class="{m.group(1).replace(chr(92), "")}"', html)

        return html

    def _create_minimal_html(self, body_content: str = "") -> str:
        """Create minimal valid HTML structure."""
        return f'''<!DOCTYPE html>
<html>
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Generated Page</title>
    <link href="https://cdn.jsdelivr.net/npm/tailwindcss@2.2.19/dist/tailwind.min.css" rel="stylesheet" />
</head>
<body>
{body_content}
</body>
</html>'''


def complete_html_runtime(
    merged_html: str,
    description: Optional[str] = None,
    model: Optional[Any] = None,
    tokenizer: Optional[Any] = None,
) -> RuntimeCompletionResult:
    """
    Convenience function to complete HTML for runtime.

    Args:
        merged_html: The merged HTML from Stage2
        description: Original webpage description
        model: Optional LLM model
        tokenizer: Optional tokenizer

    Returns:
        RuntimeCompletionResult
    """
    agent = RuntimeCompletionAgentHTML(
        model=model,
        tokenizer=tokenizer,
    )
    return agent.complete(
        merged_html=merged_html,
        description=description,
    )

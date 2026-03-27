"""
Input Rewriter Agent.

This agent rewrites simple user inputs into more detailed, comprehensive
udi web page descriptions that match the training data distribution.

Uses few-shot examples to guide the rewriting process.
"""

import re
from pathlib import Path
from typing import Optional

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM


# Path to few-shot prompt
FEW_SHOT_PROMPT_PATH = Path(__file__).parent.parent / "prompts" / "rewriter_fewshot.txt"


class InputRewriterAgent:
    """
    Agent for rewriting user inputs into detailed web page descriptions.

    Uses few-shot prompting to transform simple inputs into detailed
    descriptions that match the training data distribution.
    """

    def __init__(
        self,
        model_path: Optional[str] = None,
        device: str = "cuda:0",
        model: Optional[AutoModelForCausalLM] = None,
        tokenizer: Optional[AutoTokenizer] = None,
    ):
        """
        Initialize the Input Rewriter Agent.

        Args:
            model_path: Path to base model (or base model + Stage1 LoRA)
            device: Device to run on
            model: Pre-loaded model instance (optional)
            tokenizer: Pre-loaded tokenizer instance (optional)
        """
        self.model_path = model_path or "/path/to/base/model"
        self.device = device
        self.model = model
        self.tokenizer = tokenizer

        self.few_shot_prompt = self._load_few_shot_prompt()

    def _load_few_shot_prompt(self) -> str:
        """Load few-shot prompt from file."""
        if FEW_SHOT_PROMPT_PATH.exists():
            with open(FEW_SHOT_PROMPT_PATH, "r", encoding="utf-8") as f:
                return f.read()
        # Fallback if file doesn't exist
        return (
            "You are a web design description expert. Rewrite the following "
            "simple web page idea into a detailed description that includes layout, "
            "visual style, and functional elements. Maintain the original page type."
        )

    def _should_rewrite(self, user_input: str) -> bool:
        """
        Determine if input needs rewriting.

        Simple heuristic: rewrite if input is short or lacks detail.
        """
        input_text = user_input.strip()

        # Very short input (< 30 chars)
        if len(input_text) < 30:
            return True

        # Contains only common page type keywords
        common_types = [
            "store", "shop", "ecommerce", "e-commerce",
            "portfolio", "blog", "website",
            "agency", "company", "organization",
            "brokerage", "real estate", "restaurant",
            "gaming", "news", "media"
        ]

        # Check if input is just a noun phrase
        words = input_text.split()
        if len(words) <= 3:
            # If all words are short (< 8 chars), likely just type name
            if all(len(w) < 8 for w in words):
                return True

        # Check if lacking layout/style keywords
        layout_keywords = [
            "layout", "design", "header", "footer", "column", "grid",
            "navigation", "menu", "banner", "hero", "section",
            "sidebar", "carousel", "grid", "list", "cards"
        ]

        has_layout = any(kw in input_text.lower() for kw in layout_keywords)
        if not has_layout:
            return True

        return False

    def _load_model_if_needed(self) -> None:
        """Load model and tokenizer if not already loaded."""
        if self.model is None and self.tokenizer is None:
            print(f"InputRewriter: Loading base model from {self.model_path}")
            self.tokenizer = AutoTokenizer.from_pretrained(
                self.model_path,
                use_fast=True,
                trust_remote_code=True,
            )
            self.model = AutoModelForCausalLM.from_pretrained(
                self.model_path,
                torch_dtype=torch.bfloat16,
                trust_remote_code=True,
            ).to(self.device)
            self.model.eval()

    def rewrite(self, user_input: str) -> tuple[str, bool, str]:
        """
        Rewrite user input into detailed description.

        Args:
            user_input: Original user input

        Returns:
            Tuple of (rewritten_text, rewrite_applied, reason)
        """
        if not self._should_rewrite(user_input):
            return user_input, False, "Input already detailed enough"

        self._load_model_if_needed()

        # Build prompt
        prompt = f"{self.few_shot_prompt}\n\nInput: {user_input}\nOutput:"

        # Tokenize
        inputs = self.tokenizer(
            prompt,
            return_tensors="pt",
            add_special_tokens=False,
        ).to(self.device)

        # Generate
        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=256,
                do_sample=False,
                num_beams=1,
                repetition_penalty=1.05,
                pad_token_id=self.tokenizer.pad_token_id,
                eos_token_id=self.tokenizer.eos_token_id,
                use_cache=True,
            )

        # Decode only generated portion
        gen_ids = outputs[0][inputs["input_ids"].shape[1]:]
        rewritten = self.tokenizer.decode(gen_ids, skip_special_tokens=True).strip()

        # Clean output
        rewritten = self._clean_output(rewritten)

        if not rewritten or len(rewritten) < len(user_input):
            # Fallback to original if rewrite failed
            return user_input, False, "Rewrite failed, using original"

        return rewritten, True, "Input rewritten with few-shot prompting"

    def _clean_output(self, text: str) -> str:
        """Clean model output."""
        # Remove any remaining special tokens
        text = re.sub(r'<\|.*?\|>', '', text)

        # Remove code block markers if any
        text = re.sub(r'```[a-z]*\n?', '', text)
        text = text.replace('```', '')

        # Remove common artifacts
        text = re.sub(r'^(Output:)\s*', '', text)
        text = re.sub(r'^(Description:)\s*', '', text)

        return text.strip()


def rewrite_input(
    user_input: str,
    model: Optional[AutoModelForCausalLM] = None,
    tokenizer: Optional[AutoTokenizer] = None,
    model_path: Optional[str] = None,
    device: str = "cuda:0",
) -> tuple[str, bool, str]:
    """
    Convenience function to rewrite user input.

    Args:
        user_input: Original user input
        model: Pre-loaded model instance (optional)
        tokenizer: Pre-loaded tokenizer instance (optional)
        model_path: Path to model (if model not provided)
        device: Device to run on

    Returns:
        Tuple of (rewritten_text, rewrite_applied, reason)
    """
    agent = InputRewriterAgent(
        model=model,
        tokenizer=tokenizer,
        model_path=model_path,
        device=device,
    )
    return agent.rewrite(user_input)

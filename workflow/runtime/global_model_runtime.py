"""
Global Model Runtime for unified model management.

This module provides a singleton model runtime that loads the base model once
and applies both Stage1 and Stage2 LoRA adapters as needed.

CRITICAL: This implementation strictly follows the patterns from:
- infer/inference_stage1.py
- infer/inference_stage2.py

No changes to core loading/inference logic are allowed.
"""

import os
from pathlib import Path
from typing import Optional, Dict, List, Any

import yaml
import torch
from peft import PeftModel
from transformers import AutoTokenizer, AutoModelForCausalLM


# Default paths (can be overridden via constructor)
DEFAULT_CONFIG_PATH_STAGE1 = (
    "/mnt/d/code/Autoregressive-Design-to-Code/output"
    "/Qwen2.5-Coder-Scaffold-Stage1-v5/used_config.yaml"
)
DEFAULT_CONFIG_PATH_STAGE2 = (
    "/mnt/d/code/Autoregressive-Design-to-Code/output"
    "/Qwen2.5-Coder-NodeExpansion-Stage2-v1/used_config.yaml"
)
DEFAULT_STAGE1_LORA_PATH = (
    "/mnt/d/code/Autoregressive-Design-to-Code/output"
    "/Qwen2.5-Coder-Scaffold-Stage1-v5/checkpoint-3000"
)
DEFAULT_STAGE2_LORA_PATH = (
    "/mnt/d/code/Autoregressive-Design-to-Code/output"
    "/Qwen2.5-Coder-NodeExpansion-Stage2-v1/checkpoint-500"
)


def load_yaml(path: str) -> dict:
    """
    Load YAML config file.

    Copied from inference scripts verbatim.
    """
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def resolve_path(base_dir: Path, path_str: str) -> str:
    """
    Resolve path relative to base_dir or cwd.

    Copied from inference scripts verbatim.
    """
    path = Path(path_str)
    if path.is_absolute():
        return str(path.resolve())

    candidates = [
        base_dir / path,
        base_dir.parent / path,
        Path.cwd() / path,
    ]
    for cand in candidates:
        if cand.exists():
            return str(cand.resolve())

    return str((base_dir / path).resolve())


def clean_output(text: str) -> str:
    """
    Clean model output by removing special tokens and code block markers.

    Copied from inference scripts verbatim.
    """
    text = text.replace("<|im_end|>", "").strip()

    if text.startswith("```html"):
        text = text[len("```html"):].strip()
    elif text.startswith("```"):
        text = text[len("```"):].strip()

    if text.endswith("```"):
        text = text[:-3].strip()

    return text.strip()


class GlobalModelRuntime:
    """
    Global model runtime for unified inference.

    This follows the exact pattern from inference_stage2.py:
    1. Load base model
    2. Merge Stage1 LoRA into base model
    3. Load Stage2 LoRA on top
    4. Use single model instance for both stages
    """

    _instance: Optional["GlobalModelRuntime"] = None

    def __new__(
        cls,
        *args,
        **kwargs
    ) -> "GlobalModelRuntime":
        """Singleton pattern to ensure only one model instance."""
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def __init__(
        self,
        config_path_stage1: Optional[str] = None,
        config_path_stage2: Optional[str] = None,
        stage1_lora_path: Optional[str] = None,
        stage2_lora_path: Optional[str] = None,
        device: str = "cuda:0",
        use_stage1_lora: bool = True,
        use_stage2_lora: bool = True,
        force_reload: bool = False,
    ):
        """
        Initialize the global model runtime.

        Args:
            config_path_stage1: Path to Stage1 config YAML
            config_path_stage2: Path to Stage2 config YAML
            stage1_lora_path: Path to Stage1 LoRA checkpoint
            stage2_lora_path: Path to Stage2 LoRA checkpoint
            device: Device to load model on
            use_stage1_lora: Whether to load Stage1 LoRA
            use_stage2_lora: Whether to load Stage2 LoRA
            force_reload: Force reload even if already initialized
        """
        # Skip if already initialized and not forcing reload
        if hasattr(self, '_initialized') and not force_reload:
            return

        self.config_path_stage1 = config_path_stage1 or DEFAULT_CONFIG_PATH_STAGE1
        self.config_path_stage2 = config_path_stage2 or DEFAULT_CONFIG_PATH_STAGE2
        self.stage1_lora_path = stage1_lora_path or DEFAULT_STAGE1_LORA_PATH
        self.stage2_lora_path = stage2_lora_path or DEFAULT_STAGE2_LORA_PATH
        self.device = device
        self.use_stage1_lora = use_stage1_lora
        self.use_stage2_lora = use_stage2_lora

        self.model: Optional[AutoModelForCausalLM] = None
        self.tokenizer: Optional[AutoTokenizer] = None
        self.cfg_stage1: Dict[str, Any] = {}
        self.cfg_stage2: Dict[str, Any] = {}

        self._initialized = True

    def load(self) -> None:
        """
        Load the model following the exact pattern from inference_stage2.py.

        Pattern:
        1. Load tokenizer from model_id
        2. Load base model
        3. If use_stage1_lora: load Stage1 LoRA and merge_and_unload
        4. If use_stage2_lora: load Stage2 LoRA (do not merge)
        5. Move model to device and set to eval mode
        """
        print("===== Global Model Runtime: Loading =====")

        # Load Stage1 config for base model path
        config_path = Path(self.config_path_stage1).resolve()
        config_dir = config_path.parent
        self.cfg_stage1 = load_yaml(str(config_path))

        # Load Stage2 config if provided
        if self.use_stage2_lora:
            self.cfg_stage2 = load_yaml(self.config_path_stage2)

        # Resolve base model path
        model_id = resolve_path(config_dir, self.cfg_stage1["paths"]["model_id"])

        # Determine dtype
        dtype_map = {
            "bfloat16": torch.bfloat16,
            "float16": torch.float16,
            "float32": torch.float32,
        }
        model_dtype = dtype_map[self.cfg_stage1["model"]["dtype"]]

        print(f"Config paths:")
        print(f"  Stage1: {config_path}")
        print(f"  Stage2: {self.config_path_stage2}")
        print(f"Model ID: {model_id}")
        print(f"Stage1 LoRA: {Path(self.stage1_lora_path).resolve()}")
        print(f"Stage2 LoRA: {Path(self.stage2_lora_path).resolve()}")
        print(f"Device: {self.device}")
        print(f"Dtype: {model_dtype}")

        # Load tokenizer (following inference scripts exactly)
        print("\nLoading tokenizer...")
        self.tokenizer = AutoTokenizer.from_pretrained(
            model_id,
            use_fast=self.cfg_stage1["tokenizer"]["use_fast"],
            trust_remote_code=self.cfg_stage1["tokenizer"]["trust_remote_code"],
        )

        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.tokenizer.padding_side = self.cfg_stage1["tokenizer"]["padding_side"]

        # Load base model
        print("Loading base model...")
        self.model = AutoModelForCausalLM.from_pretrained(
            model_id,
            torch_dtype=model_dtype,
            trust_remote_code=self.cfg_stage1["model"]["trust_remote_code"],
        )

        # Load and merge Stage1 LoRA (following inference_stage2.py pattern)
        if self.use_stage1_lora:
            print(f"\nMerging Stage1 LoRA: {self.stage1_lora_path}")
            self.model = PeftModel.from_pretrained(self.model, self.stage1_lora_path)
            self.model = self.model.merge_and_unload()
            print("Stage1 LoRA merged.")
        else:
            print("\nNot using Stage1 LoRA.")

        # Load Stage2 LoRA (following inference_stage2.py pattern)
        if self.use_stage2_lora:
            print(f"\nLoading Stage2 LoRA: {self.stage2_lora_path}")
            self.model = PeftModel.from_pretrained(self.model, self.stage2_lora_path)
            print("Stage2 LoRA loaded.")
        else:
            print("\nNot using Stage2 LoRA, using merged model only.")

        # Move to device and set to eval mode
        print(f"\nMoving model to {self.device} and setting to eval mode...")
        self.model.to(self.device)
        self.model.eval()

        print("===== Global Model Runtime: Ready =====\n")

    def build_messages(
        self,
        example: Dict[str, Any],
        cfg: Dict[str, Any],
    ) -> List[Dict[str, str]]:
        """
        Build chat messages from example dict.

        Copied from inference scripts verbatim.
        """
        system_prompt = cfg["prompt"]["system_prompt"].strip()
        use_dataset_instruction = cfg["prompt"].get("use_dataset_instruction", False)

        sample_instruction = str(example.get("instruction", "")).strip()
        if use_dataset_instruction and sample_instruction:
            final_system_prompt = sample_instruction
        else:
            final_system_prompt = system_prompt

        user_content = str(example["input"]).strip()

        return [
            {"role": "system", "content": final_system_prompt},
            {"role": "user", "content": user_content},
        ]

    def generate(
        self,
        messages: List[Dict[str, str]],
        max_new_tokens: int = 512,
        do_sample: bool = False,
        temperature: float = 0.4,
        num_beams: int = 1,
        repetition_penalty: float = 1.05,
        use_cache: bool = True,
        return_full_text: bool = False,
    ) -> str:
        """
        Generate text using the model.

        Args:
            messages: Chat messages for the model
            max_new_tokens: Maximum new tokens to generate
            do_sample: Whether to use sampling
            temperature: Sampling temperature
            num_beams: Number of beams for beam search
            repetition_penalty: Repetition penalty
            use_cache: Whether to use KV cache
            return_full_text: If True, return full text including prompt

        Returns:
            Generated text (or full text if return_full_text=True)
        """
        if self.model is None or self.tokenizer is None:
            raise RuntimeError(
                "Model not loaded. Call load() first."
            )

        # Build prompt from messages (following inference scripts)
        prompt_text = self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )

        # Tokenize
        inputs = self.tokenizer(
            prompt_text,
            return_tensors="pt",
            add_special_tokens=False,
        ).to(self.device)

        # Generate
        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=do_sample,
                temperature=temperature if do_sample else 1.0,
                num_beams=num_beams,
                repetition_penalty=repetition_penalty,
                pad_token_id=self.tokenizer.pad_token_id,
                eos_token_id=self.tokenizer.eos_token_id,
                use_cache=use_cache,
            )

        # Decode
        if return_full_text:
            return self.tokenizer.decode(outputs[0], skip_special_tokens=False)

        # Return only generated portion
        gen_ids = outputs[0][inputs["input_ids"].shape[1]:]
        return self.tokenizer.decode(gen_ids, skip_special_tokens=False)

    def get_stage1_config(self) -> Dict[str, Any]:
        """Get Stage1 config."""
        return self.cfg_stage1

    def get_stage2_config(self) -> Dict[str, Any]:
        """Get Stage2 config."""
        return self.cfg_stage2

    @classmethod
    def reset(cls) -> None:
        """Reset the singleton instance."""
        cls._instance = None


def get_global_runtime(
    config_path_stage1: Optional[str] = None,
    config_path_stage2: Optional[str] = None,
    stage1_lora_path: Optional[str] = None,
    stage2_lora_path: Optional[str] = None,
    device: str = "cuda:0",
    use_stage1_lora: bool = True,
    use_stage2_lora: bool = True,
    force_reload: bool = False,
) -> GlobalModelRuntime:
    """
    Get or create the global model runtime instance.

    Args:
        config_path_stage1: Path to Stage1 config YAML
        config_path_stage2: Path to Stage2 config YAML
        stage1_lora_path: Path to Stage1ra checkpoint
        stage2_lora_path: Path to Stage2ra checkpoint
        device: Device to load model on
        use_stage1_lora: Whether to load Stage1 LoRA
        use_stage2_lora: Whether to load Stage2 LoRA
        force_reload: Force reload even if already initialized

    Returns:
        GlobalModelRuntime instance
    """
    runtime = GlobalModelRuntime(
        config_path_stage1=config_path_stage1,
        config_path_stage2=config_path_stage2,
        stage1_lora_path=stage1_lora_path,
        stage2_lora_path=stage2_lora_path,
        device=device,
        use_stage1_lora=use_stage1_lora,
        use_stage2_lora=use_stage2_lora,
        force_reload=force_reload,
    )

    # Load if not already loaded
    if runtime.model is None:
        runtime.load()

    return runtime

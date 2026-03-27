# Multi-Agent Frontend Code Generation System

A system that generates complete, runnable HTML web pages from user descriptions using a two-stage autoregressive approach with Qwen models.

## Architecture

The system consists of the following components:

### 1. Input Rewriter Agent
- Enhances simple user inputs into detailed descriptions matching training distribution
- Uses few-shot prompting for style consistency
- Optional but recommended for best results

### 2. Global Model Runtime
- Singleton model instance for Stage1 and Stage2 inference
- Loads base model, merges Stage1 LoRA, loads Stage2 LoRA on top
- Ensures both stages use the same model weights

### 3. Stage1 Scaffold Agent
- Generates webpage scaffold structure (nodes + scaffold HTML)
- **Strictly follows** `inference_stage1.py` patterns
- Uses Stage1 config and LoRA weights

### 4. Stage2 Node Expansion Agent
- Expands each scaffold node with detailed content
- **Strictly follows** `inference_stage2.py` patterns
- Processes nodes sequentially with Stage2 config and LoRA

### 5. Stage2 Aggregator
- Merges expanded nodes into complete HTML
- Handles node replacement and fallback strategies

### 6. Runtime Completion Agent (HTML)
- Repairs and completes HTML for direct execution
- Adds missing tags, Tailwind CDN, meta tags
- Fixes common HTML issues

### 7. Validator / Repair Module
- Validates all pipeline stages
- Applies light repairs when possible
- Reports issues for debugging

### 8. Artifact Writer
- Saves intermediate results and final output
- Creates structured run directories

### 9. Pipeline Orchestrator
- Coordinates entire pipeline flow
- Handles error recovery and retries
- Manages logging and state

## Usage

### Command Line Interface

```bash
# Basic usage
python workflow/scripts/run_pipeline.py \
    --input "E-commerce Store"

# With custom output directory
python workflow/scripts/run_pipeline.py \
    --input "Portfolio Website" \
    --output_dir ./runs/demo_001

# Disable rewriter or validation
python workflow/scripts/run_pipeline.py \
    --input "Blog" \
    --disable_rewriter \
    --disable_validation

# Use different GPU
python workflow/scripts/run_pipeline.py \
    --input "Travel Agency" \
    --device cuda:1
```

### Python API

```python
from workflow.orchestrator import run_pipeline

result = run_pipeline(
    task_id="test_001",
    raw_user_input="E-commerce Store",
    output_dir="./runs",
    target_mode="html",  # or "react"
    enable_rewriter=True,
    enable_validation=True,
    device="cuda:0",
)

if result.success:
    print(f"HTML saved to: {result.final_html_path}")
else:
    print(f"Error: {result.error}")
```

## Configuration

Default configuration is in `workflow/configs/default.yaml`:

```yaml
model:
  stage1_lora_path: "/path/to/stage1/checkpoint"
  stage2_lora_path: "/path/to/stage2/checkpoint"
  config_path_stage1: "/path/to/stage1/config.yaml"
  config_path_stage2: "/path/to/stage2/config.yaml"
  device: "cuda:0"

pipeline:
  output_dir: "./runs"
  target_mode: "html"
  enable_rewriter: true
  enable_validation: true
```

## Output Structure

Each run creates a timestamped directory:

```
runs/20260326_114230_E-commerce_Store/
  input.json
  rewritten.json
  stage1_result.json
  stage1_scaffold.html
  stage2_nodes/
    node_0.json
    node_1.json
    ...
  stage2_merged.html
  stage2_metadata.json
  final/
    index.html
    styles.css (optional)
    script.js (optional)
  validation_report.json
  summary.json
```

## Important Constraints

1. **Stage1 and Stage2 must strictly follow original inference scripts**
   - No changes to prompt construction logic
   - No changes to output cleaning logic
   - No changes to model loading pattern
   - Preserve generation parameters

2. **Model loading follows exact pattern from inference_stage2.py**
   - Load base model
   - Merge Stage1 LoRA with `merge_and_unload()`
   - Load Stage2 LoRA on top (do not merge)
   - Single model instance serves both stages

3. **Default output is native HTML, not React**
   - Runtime completion targets directly runnable HTML
   - React mode is optional, not default

4. **Input rewriter uses few-shot examples**
   - Built-in examples for common page types
   - Helps model understand expected format

## Troubleshooting

### Common Issues

1. **Stage1 fails: No scaffold nodes generated**
   - Check Stage1 LoRA path is correct
   - Verify Stage1 config is valid
   - Try with different input

2. **Stage2 fails: No merged HTML generated**
   - Check Stage2 LoRA path is correct
   - Verify Stage2 config is valid
   - Check if scaffold nodes were generated properly

3. **CUDA out of memory**
   - Reduce batch size or max_new_tokens
   - Use a smaller model or different GPU
   - Clear: GlobalModelRuntime.reset() between runs

4. **HTML output is malformed**
   - Enable validation to see specific issues
   - Check Runtime Completion notes
   - Manually repair final HTML if needed

## Dependencies

- Python 3.8+
- PyTorch
- Transformers
- PEFT (for LoRA)
- PyYAML
- Dataclasses (Python 3.7+)

## Development

### Running Tests

```bash
# Basic pipeline test
python workflow/scripts/run_pipeline.py --input "Test Page"
```

### Extending the System

To add new agents or stages:

1. Create agent class in `workflow/agents/`
2. Add schema in `workflow/orchestrator/schemas.py`
3. Add to orchestrator flow in `workflow/orchestrator/pipeline.py`
4. Update this README

## License

MIT

# Qwen3.5-9B Structured Reasoning Fine-Tune

Building a cutting-edge coding model via distillation + architectural innovation on Apple Silicon.

## Base Model
- **Qwen3.5-9B** — Gated DeltaNet hybrid attention, 262K context, multimodal
- **Hardware:** M1 Max 64GB unified memory
- **Framework:** MLX (primary) + PyTorch (architecture experiments)

## Innovation Stack
1. **Structured multi-stage CoT** — `<think>` → `<plan>` → code → `<verify>` with selective depth
2. **GRPO + Process Rewards** — Multi-dimensional training signal (correctness + reasoning + efficiency)
3. **DeltaNet-aware LoRA** — Architecture-informed adapter placement
4. **Grammar-constrained decoding** — Zero syntax errors at inference time
5. **Token budget controller** — Learned compute allocation per problem difficulty
6. **MCP agent training** — Tool use + self-correction loop

## Project Structure
```
src/
├── data_generation/   # Dataset creation from frontier model APIs
├── training/          # Training configs and scripts
├── evaluation/        # Eval harnesses and custom benchmarks
└── inference/         # Inference code with CoT parsing
configs/               # Training YAML configs
results/               # Training curves, eval tables, ablations
```

## Quick Start
```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python src/inference/test_inference.py
```

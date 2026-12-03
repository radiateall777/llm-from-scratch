# llm-from-scratch

Build a large language model from scratch with PyTorch.

## Requirements

- Python `>=3.12` (pinned in `.python-version`)
- [`uv`](https://docs.astral.sh/uv/)

## Setup

```bash
uv sync
```

## Common Commands

```bash
# Run CLI entrypoint
uv run llm-from-scratch

# Run tests
uv run pytest

# Lint and format
uv run ruff check .
uv run ruff format .
```

## Project Layout

```text
src/llm_from_scratch/
├── data/        # Data loading & preprocessing
├── eval/        # Evaluation routines
├── infer/       # Inference & generation
├── model/       # Model architectures
├── tokenizer/   # Tokenization
└── train/       # Training loops
configs/         # Training & model configs
scripts/         # Standalone CLI/helper scripts
tests/           # Test suite
data/            # Local raw & processed datasets (gitignored)
checkpoints/     # Model checkpoints (gitignored)
logs/            # Training logs (gitignored)
```

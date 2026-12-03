# llm-from-scratch

Build a large language model from scratch with PyTorch, following [Stanford CS336: Language Modeling from Scratch](https://cs336.stanford.edu/).

## Requirements

- Python `>=3.12` (pinned in `.python-version`)
- [`uv`](https://docs.astral.sh/uv/)
- Hardware target: Apple Silicon (`mps`) / CPU for local dev & low-resource runs, CUDA GPUs for full-scale runs

## Setup

```bash
uv sync
```

## Datasets (CS336 Assignment 1)

Raw datasets live in `data/raw/` (gitignored):

- `TinyStoriesV2-GPT4-train.txt` (~2.23 GB)
- `TinyStoriesV2-GPT4-valid.txt` (~22.5 MB)

Optional OpenWebText subsample (for later CS336 A1 Section 7.4 experiments):

```bash
curl -fL -o data/raw/owt_train.txt.gz https://huggingface.co/datasets/stanford-cs336/owt-sample/resolve/main/owt_train.txt.gz
gunzip data/raw/owt_train.txt.gz
curl -fL -o data/raw/owt_valid.txt.gz https://huggingface.co/datasets/stanford-cs336/owt-sample/resolve/main/owt_valid.txt.gz
gunzip data/raw/owt_valid.txt.gz
```

## Common Commands

```bash
# Run CLI entrypoint
uv run llm-from-scratch

# Run tests
uv run pytest

# Lint, format, and type-check
uv run ruff check .
uv run ruff format .
uv run ty check
```

## Project Layout

```text
src/llm_from_scratch/
├── tokenizer/   # Byte-level BPE tokenizer
├── model/       # Transformer LM (RMSNorm, RoPE, SwiGLU, MHA)
├── data/        # Tokenized dataset memmap & batch loader
├── train/       # Cross-entropy, AdamW, cosine LR, grad clip, training loop
├── eval/        # Validation loss / perplexity evaluation
└── infer/       # Autoregressive decoding (temperature, top-p)
configs/         # YAML configs (tokenizer_tinystories.yaml, tinystories_17m.yaml)
scripts/         # Standalone CLI/helper scripts
tests/           # Unit tests
docs/            # Local reference handouts (PDFs gitignored)
data/            # Local raw & processed datasets (gitignored)
checkpoints/     # Model checkpoints (gitignored)
logs/            # Training logs (gitignored)
```

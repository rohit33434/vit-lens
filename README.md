# ViT Lens

A compact, untrained Vision Transformer with patch embedding, positional embeddings, and a PyTorch transformer encoder.

## Quick start
```bash
uv sync --extra train
uv run python -m vitlens.model
```

## Design
Images become a token sequence of fixed-size patches. A class token pools global context for the classifier.

The implementation is intentionally concise and research-oriented, rather than a replacement for a trained foundation model.

Training, dataset evaluation, and attention visualization remain future work.

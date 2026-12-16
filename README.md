# ViT Lens

Vision Transformer building blocks written for inspection: patchification, positional embeddings, self-attention, and attention-rollout maps.

## Quick start
```bash
uv sync --extra train
uv run python -m vitlens.model
```

## Design
Images become a token sequence of fixed-size patches. A class token pools global context; attention rollout projects its reasoning back onto the image grid.

The implementation is intentionally concise and research-oriented, rather than a replacement for a trained foundation model.

MIT License.

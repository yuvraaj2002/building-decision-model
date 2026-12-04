# qwen-finetuning

MLX LoRA fine-tuning experiments for `Qwen/Qwen3-0.6B` (Apple Silicon).

**Start here:** [LORA.md](LORA.md) — ordered steps (data → train → test → generate → fuse).

Uses the parent repo workspace / shared `.venv` (`mlx-lm[train]` already added).

```bash
uv run python prepare_mlx_data.py          # → data/{train,valid,test}.jsonl
uv run python prepare_mlx_data.py --limit 500

uv run python run_lora.py --smoke          # Trackio project: qwen-finetuning
uv run trackio show --project qwen-finetuning
```

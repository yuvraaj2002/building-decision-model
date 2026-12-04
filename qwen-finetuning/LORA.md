# LoRA fine-tuning with `mlx-lm` (ordered guide)

Apple Silicon LoRA for **`Qwen/Qwen3-0.6B`** using MLX. This folder shares the repo workspace venv — no second `.venv` needed.

Official reference: [mlx-lm `LORA.md`](https://github.com/ml-explore/mlx-lm/blob/main/mlx_lm/LORA.md)

## Important: what this experiment is

| Track | What it trains | Output |
| --- | --- | --- |
| **This folder (`mlx-lm`)** | Generative next-token LoRA | Model that *writes* answers / labels as text |
| **Main DecisionModel path** | Frozen encoder + bi-encoder heads (System One) | Scores options in one forward pass |

So this LoRA run teaches **task-specific generation**, not the same thing as PEFT-LoRA on the embedding encoder for `/decide`. Useful comparison, different metric (text match / loss vs exam top-1).

**LoRA vs QLoRA here:** pass a normal BF16/FP16 model → LoRA. Pass a **quantized** MLX model → QLoRA. You do not run both in sequence.

---

## Order of work

### 0) Prereqs (done)

From repo root (workspace already set up):

```bash
cd qwen-finetuning
uv run mlx_lm.lora --help
```

Deps live in `pyproject.toml` as `mlx-lm[train]`. Use the **shared** DecisionModel `.venv`.

### 1) Pick the base model

Start with the same backbone as the decision project:

```text
Qwen/Qwen3-0.6B
```

First run will download/convert into the HF / MLX cache. On a 24 GB Mac this size is fine for LoRA.

### 2) Prepare data under `data/`

Build the splits (completions format mlx-lm expects):

```bash
cd qwen-finetuning
uv run python prepare_mlx_data.py
# smoke-sized:
uv run python prepare_mlx_data.py --limit 500
```

This writes `data/train.jsonl`, `data/valid.jsonl` (mlx-lm name; not `val.jsonl`), and `data/test.jsonl` from Support and intent routing — exam rows stay only in `test.jsonl`.

`mlx_lm.lora --data <dir>` expects:

| File | Required? | Role |
| --- | --- | --- |
| `train.jsonl` | **yes** for `--train` | Training |
| `valid.jsonl` | optional | Val loss during training |
| `test.jsonl` | only if `--test` | Held-out eval |

**One JSON object per line. One format per file** (format is inferred from line 0).

Preferred shapes:

**completions** (good for intent → label):

```json
{"prompt": "User: can you check how much pto i have already used\nPick the best intent label.", "completion": "pto used"}
```

**chat**:

```json
{"messages": [{"role": "user", "content": "..."}, {"role": "assistant", "content": "pto used"}]}
```

Also supported: `text`, `tools` (see upstream docs).

**Prompt masking:** use `--mask-prompt` so loss is only on the completion / last assistant turn (recommended for instruction-style data).

Suggested layout:

```text
qwen-finetuning/
  data/
    train.jsonl
    valid.jsonl
    test.jsonl      # e.g. derived from ../data/eval_support_intent.jsonl
  adapters/         # created by training
  LORA.md
```

Convert support-intent choice rows into prompt→gold-label completions (lettered options in the prompt is fine). Keep the exam split out of `train.jsonl`.

### 3) Smoke train (short run) + Trackio

`mlx_lm.lora` does **not** speak Trackio directly (only `wandb` / `swanlab`). Use `run_lora.py`, which shims Trackio as wandb and logs to a **separate** project: `qwen-finetuning` (not `decision-model`).

**How you know it’s a smoke test:** there is no mlx “smoke” mode. We mark it ourselves with:
- `--smoke` → default **100 iters** (vs hundreds/thousands for a real run)
- Trackio / adapter run name **`smoke-100`**
- adapters under `adapters/smoke-100/`

```bash
cd qwen-finetuning
uv run python run_lora.py --smoke

# dashboard (separate from decision-model)
uv run trackio show --project qwen-finetuning
```

Longer train later:

```bash
uv run python run_lora.py --iters 600 --run-name full-600
```

Raw `mlx_lm.lora …` still works, but won’t hit Trackio unless you use this wrapper.

### 4) Real train

After the smoke run looks sane (loss dropping, no OOM):

- raise `--iters` (e.g. 600–2000 depending on data size)
- try `--batch-size 4` if memory allows
- `--num-layers -1` for all layers, or keep 8–16
- keep `--mask-prompt`

Resume:

```bash
uv run mlx_lm.lora \
  --model Qwen/Qwen3-0.6B \
  --train \
  --data ./data \
  --resume-adapter-file ./adapters/adapters.safetensors \
  --adapter-path ./adapters \
  --iters 600
```

### 5) Evaluate on `test.jsonl`

```bash
uv run mlx_lm.lora \
  --model Qwen/Qwen3-0.6B \
  --adapter-path ./adapters \
  --data ./data \
  --test
```

This reports test loss / perplexity-style metrics from mlx-lm — **not** DecisionModel exam top-1. For fair comparison with soft-neg heads, write a small script that generates a label per exam row and scores exact/normalized match.

### 6) Try generation

```bash
uv run mlx_lm.generate \
  --model Qwen/Qwen3-0.6B \
  --adapter-path ./adapters \
  --prompt "User: can you check how much pto i have already used
Options: todo list | insurance | pto balance | pto used
Best intent:"
```

### 7) Optional: fuse adapters into a standalone model

```bash
uv run mlx_lm.fuse \
  --model Qwen/Qwen3-0.6B \
  --adapter-path ./adapters \
  --save-path ./fused_model
```

Fusing is for shipping/sharing a single checkpoint. For experiments, loading `--adapter-path` is enough.

---

## Memory knobs (if unified memory gets tight)

1. `--batch-size 1` or `2`
2. `--grad-accumulation-steps N` for a larger effective batch
3. `--num-layers 4` or `8` (default is 16)
4. shorter `--max-seq-length` / shorter prompts
5. `--grad-checkpoint`
6. QLoRA only if needed: convert a quantized MLX model, then point `--model` at that path

On 24 GB with **0.6B**, LoRA should be comfortable; start small on batch/layers anyway.

---

## Checklist

- [ ] `uv run mlx_lm.lora --help` works from this folder
- [ ] `data/train.jsonl` (+ optional `valid.jsonl` / `test.jsonl`) in one format
- [ ] Smoke train (`--iters 100`) completes
- [ ] Full train; adapters under `./adapters`
- [ ] `--test` + a few `mlx_lm.generate` prompts
- [ ] (Optional) map generative accuracy onto the 200-row support-intent exam for comparison with soft-neg **0.960**

---

## Resources (go deeper than the 2-line intuition)

Canonical list lives in the global [`RESOURCES.md` § LoRA / QLoRA](../RESOURCES.md#lora--qlora). Watch order:

1. ⭐ [What is LoRA — explained by the inventor](https://www.youtube.com/watch?v=DhRoTONcyZE) (Edward Hu) — frozen base, low-rank adapters, rank as a dial  
2. ⭐ [LoRA & QLoRA](https://www.youtube.com/watch?v=CMyL8XUr-Ho) — visual ΔW ≈ BA, then quantized base  
3. [Fine-tune DeepSeek R1 with LoRA](https://www.youtube.com/watch?v=qcNmOItRw4U) (DataCamp) — practical PEFT run (ideas transfer here)  
4. [mlx-lm LoRA docs](https://github.com/ml-explore/mlx-lm/blob/main/mlx_lm/LORA.md) — CLI / data format for this folder  

---

## Handy commands

```bash
cd qwen-finetuning
uv run mlx_lm.lora --help
uv run mlx_lm.generate --help
uv run mlx_lm.fuse --help
```

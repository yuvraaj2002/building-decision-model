<p align="center"><img src="assets/banner.svg" alt="Building Decision Model" width="100%"></p>

# Building Decision Model

I'm learning System One decision models by building one. These are models that take a situation and a list of options and score every option in one forward pass, with no text generation. The plan is to fine-tune a small pretrained model (Qwen3 0.6B / 1.7B) into a working decider, and to write the code myself instead of just watching videos about it.

- [RESOURCES.md](RESOURCES.md): everything I'm learning from, with what to take from each
- [ROADMAP.md](ROADMAP.md): the hands-on build plan, step by step
- [scripts/README.md](scripts/README.md): cache / train / eval commands

## Current focus: Support & intent routing

Frozen Qwen3-0.6B embeddings + trainable bi-encoder heads on the **Support and intent routing** domain.

| Item | Value |
| --- | --- |
| Train cache | 14,599 rows · 310 unique options (`cache/`) |
| Eval exam | 200 held-out choice rows (`cache/eval.pt`) — **report card** |
| Val split | ~10% cache holdout (1459 rows) — used to pick `best.pt` |
| Encoder | labeled prompts · mean pool · fp16 · max_len 256 |
| Soft-neg champ | `results/support_intent/best.pt` (epoch 16) |

**Exam vs val:** val guides checkpoint selection during training; exam is the fixed held-out set never used for train/val. Trust exam when they disagree.

### Scoreboard

| Run | Exam top-1 | Val acc | Notes |
| --- | --- | --- | --- |
| Random chance | 0.247 | — | exam chance only |
| Frozen baseline | 0.370 | 0.383 | no heads |
| Soft negs | **0.960** | 0.953 | **current champ** · `results/support_intent/best.pt` |
| Hardneg k=1 | 0.950 | 0.947 | −1.0pp vs soft · `results/experiments/hardneg_k/k1/best.pt` |
| Hardneg k=3 | 0.955 | 0.937 | −0.5pp · best hardneg **exam** · also `results/support_intent_hardneg_k3/best.pt` |
| Hardneg k=5 | 0.950 | 0.945 | −1.0pp · `results/experiments/hardneg_k/k5/best.pt` |
| Hardneg k=7 | 0.950 | 0.955 | −1.0pp exam · best hardneg **val** (do not promote on val alone) |

<p align="center">
  <img src="assets/eval/exam_top1.png" alt="Exam top-1 scoreboard" width="100%">
</p>

```bash
uv run python scripts/run/validation/eval_heads.py --ckpt results/support_intent/best.pt
uv run python scripts/run/validation/eval_heads.py --ckpt results/experiments/hardneg_k/k3/best.pt
```

**Takeaway:** no hardneg `k ∈ {1,3,5,7}` beat soft-neg on exam. Soft-neg stays default. Among hardnegs, prefer k=3 on exam; k=7’s strong val did not transfer.

### Hard-neg k ablation (isolated experiment)

Separate from soft-neg training/HPO. Mines → trains → exam-evals each `k`, writes a scoreboard, and logs to Trackio (`group=hardneg-k-ablation`: per-k train curves + `k-ablation-summary`).

<p align="center">
  <img src="assets/eval/hardneg_k_ablation.png" alt="Hard-neg k ablation: exam vs val and delta vs soft-neg" width="100%">
</p>

```bash
uv run python experiments/hardneg_k/run.py                  # k ∈ {1,3,5,7}
uv run python experiments/hardneg_k/run.py --k 1 --k 7
uv run python experiments/hardneg_k/run.py --skip-existing
uv run trackio show --project decision-model
```

Outputs: `results/experiments/hardneg_k/` (`k1/`…`k7/`, `scoreboard.md`, `results.jsonl`). Ablation above already run.

### What to optimize next

1. **Error analysis** — dump the ~8 soft-neg exam misses and bucket them (near-duplicates, label noise, long state, phrasing).
2. **Shuffle / order-invariance** — max Δ across 5 permutations should be ~0.
3. Later: calibration, cross-domain stress, LoRA only if frozen embeddings are the bottleneck.

Skip for now: soft-neg Optuna on the same cache; more hardneg k / Optuna on k=7 (exam already lost).

<p align="center">
  <img src="assets/eval/error_margins.png" alt="Soft-neg exam miss margins" width="100%">
</p>

### External baselines (same exam)

One config-driven script compares our heads to other System One / choice models on `data/eval_support_intent.jsonl`:

<p align="center">
  <img src="assets/eval/baselines_compare.png" alt="External baseline comparison on the same exam" width="100%">
</p>

```bash
uv sync --extra baselines
uv run python scripts/run/validation/eval_baselines.py
uv run python scripts/run/validation/eval_baselines.py --only soft-neg,bev-decider-0.4B,opendecider-nano
uv run python scripts/run/validation/eval_baselines.py --limit 20
```

Models live in [`configs/eval_baselines.yaml`](configs/eval_baselines.yaml) (`enabled: true/false`). Default on: soft-neg, hardneg-k3/k7, frozen, bev-decider-0.4B, opendecider-nano. Off (heavy / needs server): CLM-8B HTTP, jackyk02 8B head. Writes `results/baselines/scoreboard.md` + Trackio group `exam-baselines`.

Regenerate README charts (reads `results/`, writes `assets/eval/`):

```bash
uv sync --extra charts
uv run python scripts/run/validation/plot_scoreboard.py
```

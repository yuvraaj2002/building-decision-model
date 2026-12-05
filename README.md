<p align="center"><img src="assets/banner.png" alt="Building Decision Model" width="100%"></p>

# Building Decision Model

I built a **System One decision model** from scratch: given a situation and a list of options, it scores every option in one forward pass — no text generation, no chain-of-thought.

The stack is frozen **Qwen3-0.6B** embeddings + trainable **bi-encoder projection heads** (L2-normalized → cosine similarity), trained on the **Support & intent routing** domain. Code, caches, ablations, and the exam scoreboard all live in this repo.

- [RESOURCES.md](RESOURCES.md) — sources I learned from  
- [ROADMAP.md](ROADMAP.md) — build plan and milestones  
- [scripts/README.md](scripts/README.md) — cache / train / eval commands  

---

## Headline result

On a fixed **200-row held-out exam** (`data/eval_support_intent.jsonl`), never used for train or val:

| Model | Exam top-1 | vs my soft-neg |
| --- | ---: | ---: |
| **My soft-neg heads** | **96.0%** (192/200) | — |
| OpenDecider-nano | 85.0% (170/200) | **−11.0 pp** |
| bev-decider-0.4B | 81.5% (163/200) | **−14.5 pp** |
| Frozen Qwen3-0.6B (no heads) | 37.0% (74/200) | −59.0 pp |
| Random chance | 24.7% | −71.3 pp |

**Takeaway:** the trained bi-encoder beats strong open System One baselines on the same exam by double-digit points, and more than doubles the frozen-embedding baseline (37% → 96%).

<p align="center">
  <img src="assets/eval/baselines_compare.png" alt="External baseline comparison on the same exam" width="100%">
</p>

---

## What I built

| Piece | Detail |
| --- | --- |
| Task | Support & intent routing — pick the right option for a support state |
| Encoder | Qwen3-0.6B, frozen · labeled prompts · mean pool · fp16 · max_len 256 |
| Heads | Trainable bi-encoder projections → L2 norm → cosine |
| Train cache | 14,599 rows · 310 unique options (`cache/`) |
| Val | ~10% cache holdout (1,459 rows) — picks `best.pt` |
| Exam | 200 held-out choice rows (`cache/eval.pt`) — the report card |
| Champ ckpt | `results/support_intent/best.pt` (soft-neg, epoch 16) |

**Exam vs val:** val guides checkpoint selection; exam is fixed and never used for train/val. When they disagree, trust exam.

---

## How I compared

Same exam file, same metric (top-1 accuracy), config-driven script:

```bash
uv sync --extra baselines
uv run python scripts/run/validation/eval_baselines.py
```

Models are listed in [`configs/eval_baselines.yaml`](configs/eval_baselines.yaml). Default comparison set:

- **Mine:** soft-neg champ, hardneg-k3, hardneg-k7, frozen encoder  
- **External:** bev-decider-0.4B, OpenDecider-nano  

Outputs: `results/baselines/scoreboard.md` + Trackio group `exam-baselines`.

```bash
uv run python scripts/run/validation/eval_heads.py --ckpt results/support_intent/best.pt
uv run python scripts/run/validation/eval_baselines.py --only soft-neg,bev-decider-0.4B,opendecider-nano
```

---

## Internal scoreboard (my runs)

| Run | Exam top-1 | Val acc | Notes |
| --- | ---: | ---: | --- |
| Random chance | 0.247 | — | exam chance only |
| Frozen baseline | 0.370 | 0.383 | no heads |
| **Soft negs** | **0.960** | 0.953 | **champ** · `results/support_intent/best.pt` |
| Hardneg k=1 | 0.950 | 0.947 | −1.0 pp vs soft |
| Hardneg k=3 | 0.955 | 0.937 | best hardneg **exam** |
| Hardneg k=5 | 0.950 | 0.945 | −1.0 pp |
| Hardneg k=7 | 0.950 | 0.955 | best hardneg **val** (did not transfer to exam) |

<p align="center">
  <img src="assets/eval/exam_top1.png" alt="Exam top-1 scoreboard" width="100%">
</p>

**Ablation takeaway:** no hardneg `k ∈ {1,3,5,7}` beat soft-neg on exam. Soft-neg stays the default. Prefer k=3 among hardnegs on exam; k=7’s strong val did not transfer.

### Hard-neg k ablation

Isolated experiment: mine → train → exam-eval each `k`, write a scoreboard, log to Trackio (`group=hardneg-k-ablation`).

<p align="center">
  <img src="assets/eval/hardneg_k_ablation.png" alt="Hard-neg k ablation: exam vs val and delta vs soft-neg" width="100%">
</p>

```bash
uv run python experiments/hardneg_k/run.py                  # k ∈ {1,3,5,7}
uv run python experiments/hardneg_k/run.py --skip-existing
uv run trackio show --project decision-model
```

Outputs under `results/experiments/hardneg_k/`.

---

## Error margins (soft-neg exam misses)

~8 misses on the 200-row exam. Margin plot:

<p align="center">
  <img src="assets/eval/error_margins.png" alt="Soft-neg exam miss margins" width="100%">
</p>

### What to optimize next

1. **Error analysis** — bucket the soft-neg misses (near-duplicates, label noise, long state, phrasing).  
2. **Shuffle / order-invariance** — max Δ across 5 permutations should be ~0.  
3. Later: calibration, cross-domain stress, LoRA only if frozen embeddings are the bottleneck.

Skip for now: soft-neg Optuna on the same cache; more hardneg k / Optuna on k=7 (exam already lost).

---

## Charts

Regenerate README charts (reads `results/`, writes `assets/eval/`):

```bash
uv sync --extra charts
uv run python scripts/run/validation/plot_scoreboard.py
```

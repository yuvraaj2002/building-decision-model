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
| Eval exam | 200 held-out choice rows (`cache/eval.pt`) |
| Encoder | labeled prompts · mean pool · fp16 · max_len 256 |
| Soft-neg champ | `results/support_intent/best.pt` (epoch 16) |

### Scoreboard (200-row domain exam)

| Run | Exam top-1 | Val acc | Notes |
| --- | --- | --- | --- |
| Random chance | 0.247 | — | exam chance only |
| Frozen baseline | 0.370 | 0.383 | no heads · val = cache holdout (1459 rows) |
| Soft negs | **0.960** | 0.953 | **current champ** |
| Hard negs k=3 | 0.955 | 0.937 | −0.5pp vs soft · `results/support_intent_hardneg_k3/best.pt` |

```bash
uv run python scripts/run/validation/eval_heads.py --ckpt results/support_intent/best.pt
uv run python scripts/run/validation/eval_heads.py --ckpt results/support_intent_hardneg_k3/best.pt
```

### Hard-neg k ablation (isolated experiment)

Separate from soft-neg training/HPO. Mines → trains → exam-evals each `k`, writes a scoreboard, and logs to Trackio (`group=hardneg-k-ablation`: per-k train curves + `k-ablation-summary`).

```bash
uv run python experiments/hardneg_k/run.py                  # k ∈ {1,3,5,7}
uv run python experiments/hardneg_k/run.py --k 1 --k 7
uv run python experiments/hardneg_k/run.py --skip-existing
uv run trackio show --project decision-model
```

Outputs under `results/experiments/hardneg_k/` (`k1/`, `scoreboard.md`, `results.jsonl`).

### What to optimize next

Hard-neg k=3 did not beat soft-negs. Keep soft-neg as default until the k ablation says otherwise.

1. **Error analysis** — dump the ~8 soft-neg misses and bucket them.
2. **Hard-neg k ablation** — run `experiments/hardneg_k/run.py`; stop if no k beats 0.960.
3. **Shuffle / order-invariance** — max Δ across 5 permutations should be ~0.
4. Later: calibration, cross-domain stress, LoRA only if frozen embeddings are the bottleneck.

Skip for now: soft-neg Optuna on the same cache.

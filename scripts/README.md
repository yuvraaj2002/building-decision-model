# Scripts

```text
scripts/
  run/
    cache.py                 # build frozen embedding cache
    training/                # train heads / hard-negatives
    validation/              # val loss+acc / 200-row exam eval
  test/                      # smoke checks only
experiments/
  hardneg_k/                 # isolated k ablation (mine→train→eval+Trackio)
```

## `run/` — real pipelines

### Prep
| Script | Purpose |
| --- | --- |
| `run/cache.py` | Build frozen embedding cache (`cache/`), default domain = Support and intent routing |

```bash
# all Support and intent routing train examples + domain eval.pt (~15k choice rows)
uv run python scripts/run/cache.py
uv run python scripts/run/cache.py --limit 20   # smoke
```

### `run/training/`
| Script | Purpose |
| --- | --- |
| `training/train_soft_negatives.py` | Train bi-encoder heads (CLI args) |
| `training/hpo_soft_negatives.py` | Optuna TPE HPO over soft-negative heads (+ Trackio) |
| `training/mine_hard_negatives.py` | Mine hard negatives with a miner ckpt (writes JSON) |
| `training/train_hard_negatives.py` | Train heads on a pre-mined hard-neg artifact |

Preferred config-driven trainer (logs to [Trackio](https://github.com/gradio-app/trackio)):

```bash
uv run python src/train.py --config configs/train.yaml
uv run python src/train.py --config configs/train.yaml --run-name bs64_lr3e4
uv run trackio show --project decision-model
```

Optuna HPO for soft negatives only (TPE; resumes via SQLite):

```bash
uv run python scripts/run/training/hpo_soft_negatives.py
uv run python scripts/run/training/hpo_soft_negatives.py --n-trials 5
# after HPO: retrain winner
uv run python src/train.py --config results/hpo/soft_negatives/best_train.yaml
```

Hard negatives (mine → spot-check → train):

```bash
uv run python scripts/run/training/mine_hard_negatives.py \
  --miner-ckpt results/support_intent/best.pt \
  --k-hard 3 \
  --out results/support_intent/hardneg_k3.json

uv run python scripts/run/training/train_hard_negatives.py \
  --mined results/support_intent/hardneg_k3.json \
  --out-dir results/support_intent_hardneg_k3
```

Hard-neg **k ablation** (isolated experiment; Trackio group `hardneg-k-ablation`):

```bash
uv run python experiments/hardneg_k/run.py
uv run python experiments/hardneg_k/run.py --k 1 --k 7
uv run python experiments/hardneg_k/run.py --skip-existing
```

### `run/validation/`
| Script | Purpose |
| --- | --- |
| `validation/validate_heads.py` | Checkpoint → val loss + accuracy on cache holdout |
| `validation/eval_heads.py` | Checkpoint → fixed 200-row domain exam (`cache/eval.pt`) |
| `validation/eval_baselines.py` | Config-driven System One baseline compare on exam JSONL |
| `validation/plot_scoreboard.py` | Plotly charts → `assets/eval/` for the README scoreboard |

```bash
uv run python scripts/run/validation/validate_heads.py --config configs/train.yaml
uv run python scripts/run/validation/eval_heads.py --ckpt results/support_intent/best.pt

# External baselines (bev-decider, OpenDecider, …) — see configs/eval_baselines.yaml
uv sync --extra baselines
uv run python scripts/run/validation/eval_baselines.py
uv run python scripts/run/validation/eval_baselines.py --only soft-neg,bev-decider-0.4B

# README scoreboard charts → assets/eval/
uv sync --extra charts
uv run python scripts/run/validation/plot_scoreboard.py
```

Baseline numbers + next optimizations: [`README.md`](../README.md)

## `test/` — smoke / sanity checks

```bash
uv run python scripts/test/test_heads.py
uv run python scripts/test/test_loss.py
```

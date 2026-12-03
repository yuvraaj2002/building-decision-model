# Scripts

```text
scripts/
  run/
    cache.py                 # build frozen embedding cache
    training/                # train heads / hard-negatives
    validation/              # val loss+acc / 200-row exam eval
  test/                      # smoke checks only
```

## `run/` — real pipelines

### Prep
| Script | Purpose |
| --- | --- |
| `run/cache.py` | Build frozen embedding cache (`cache/`) |

### `run/training/`
| Script | Purpose |
| --- | --- |
| `training/train_soft_negatives.py` | Train bi-encoder heads (CLI args) |
| `training/sweep_soft_negatives.py` | Optuna HPO over soft-negative heads (+ Trackio) |
| `training/train_hard_negatives.py` | Mine hard negatives + retrain (Milestone 3) |

Preferred config-driven trainer (logs to [Trackio](https://github.com/gradio-app/trackio)):

```bash
uv run python src/train.py --config configs/train.yaml
uv run python src/train.py --config configs/train.yaml --run-name bs64_lr3e4
uv run trackio show --project decision-model
```

Optuna hyperparam sweep (TPE; resumes via SQLite):

```bash
uv run python scripts/run/training/sweep_soft_negatives.py
uv run python scripts/run/training/sweep_soft_negatives.py --n-trials 5
# after sweep: retrain winner
uv run python src/train.py --config results/hpo/soft_negatives/best_train.yaml
```

### `run/validation/`
| Script | Purpose |
| --- | --- |
| `validation/validate_heads.py` | Checkpoint → val loss + accuracy on cache holdout |
| `validation/eval_heads.py` | Checkpoint → fixed 200-row `eval_bev` exam |

```bash
uv run python scripts/run/validation/validate_heads.py --config configs/train.yaml
uv run python scripts/run/validation/eval_heads.py --ckpt results/heads_yaml_run/best.pt
```

## `test/` — smoke / sanity checks

```bash
uv run python scripts/test/test_heads.py
uv run python scripts/test/test_loss.py
```

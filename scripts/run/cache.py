"""Cache frozen Qwen embeddings for bi-encoder head training.

Default focus: Support and intent routing (all available flattened examples).
Encodes with the M1-winning setup: labeled prompts, mean pooling, fp16, max_length 256.

Writes under cache/ (or --out):
  states.pt / options.pt / rows.jsonl / option_texts.json / meta.json
  eval.pt                 — domain-matched exam embeddings
  (and data/eval_support_intent.jsonl when using the default domain)

Usage:
  uv run python scripts/run/cache.py --limit 20
  uv run python scripts/run/cache.py
  uv run python scripts/run/cache.py --domain "Support and intent routing"
  uv run python scripts/run/cache.py --n 5000   # subsample within domain
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from config import EmbedConfig  # noqa: E402
from data import (  # noqa: E402
    DOMAIN_SUPPORT_INTENT,
    EVAL_SIZE,
    EVAL_SUPPORT_INTENT_PATH,
    iter_bev_examples,
    load_jsonl,
    make_eval_split,
    save_jsonl,
)
from embed import TextEmbedder  # noqa: E402
from option_batch import OptionBatch  # noqa: E402

CACHE_DIR = ROOT / "cache"
DEFAULT_SEED = 42
DEFAULT_EMBED_BATCH_SIZE = 8
DEFAULT_MAX_LENGTH = 256
PROMPT_FORMAT = "labeled"


def example_key(ex: dict) -> tuple:
    return (ex["state"], ex["question"], tuple(ex["choices"]), ex["correct_idx"])


def collect_domain_examples(
    *,
    domain: str,
    n: int | None,
    seed: int,
    eval_path: Path,
    eval_size: int,
) -> tuple[list[dict], list[dict]]:
    """Collect all (or n) domain train examples + a held-out domain eval split."""
    all_ex = list(iter_bev_examples(split="train", domain=domain))
    if not all_ex:
        raise RuntimeError(f"no examples found for domain={domain!r}")

    # Prefer an existing domain eval file; otherwise create one from this pool.
    if eval_path.exists():
        eval_rows = load_jsonl(eval_path)
    else:
        eval_n = min(eval_size, max(1, len(all_ex) // 10))
        eval_rows = make_eval_split(all_ex, n=eval_n, seed=seed)
        save_jsonl(eval_path, eval_rows)
        print(f"Wrote {len(eval_rows)} domain eval rows → {eval_path}")

    eval_keys = {example_key(e) for e in eval_rows}
    train_pool = [ex for ex in all_ex if example_key(ex) not in eval_keys]
    if not train_pool:
        raise RuntimeError("train pool empty after excluding eval keys")

    if n is None or n >= len(train_pool):
        examples = train_pool
    else:
        if n < 1:
            raise ValueError("n must be >= 1")
        rng = random.Random(seed)
        examples = rng.sample(train_pool, n)
    return examples, eval_rows


def embed_unique(
    embedder: TextEmbedder,
    texts: list[str],
    *,
    embed_batch_size: int,
    label: str,
) -> torch.Tensor:
    if not texts:
        raise ValueError(f"{label}: empty text list")
    parts: list[torch.Tensor] = []
    total = len(texts)
    for i in range(0, total, embed_batch_size):
        chunk = texts[i : i + embed_batch_size]
        vecs = embedder.embed(chunk)
        parts.append(vecs.detach().to(device="cpu", dtype=torch.float16))
        done = min(i + embed_batch_size, total)
        if done == total or done % (embed_batch_size * 10) < embed_batch_size:
            print(f"  {label}: {done}/{total}", flush=True)
    embedder.sync()
    return torch.cat(parts, dim=0)


def dir_size_bytes(path: Path) -> int:
    return sum(p.stat().st_size for p in path.rglob("*") if p.is_file())


def format_bytes(n: int) -> str:
    for unit, div in (("GB", 1 << 30), ("MB", 1 << 20), ("KB", 1 << 10)):
        if n >= div:
            return f"{n / div:.2f} {unit}"
    return f"{n} B"


def _rows_and_unique_options(examples: list[dict]) -> tuple[list[dict], list[str]]:
    option_to_id: dict[str, int] = {}
    unique_options: list[str] = []
    rows_out: list[dict] = []
    for i, ex in enumerate(examples):
        choice_ids: list[int] = []
        for c in ex["choices"]:
            labeled = OptionBatch._format_option(c)
            if labeled not in option_to_id:
                option_to_id[labeled] = len(unique_options)
                unique_options.append(labeled)
            choice_ids.append(option_to_id[labeled])
        rows_out.append(
            {
                "row_id": i,
                "qtype": ex["qtype"],
                "domain": ex.get("domain", ""),
                "correct_idx": ex["correct_idx"],
                "choice_option_ids": choice_ids,
                "positive_option_id": choice_ids[ex["correct_idx"]],
                "n_choices": len(ex["choices"]),
            }
        )
    return rows_out, unique_options


def build_eval_pt(
    examples: list[dict],
    *,
    embedder: TextEmbedder,
    embed_batch_size: int,
    out_path: Path,
) -> dict:
    """Build eval_heads.py-compatible tensor pack (own option bank per eval set)."""
    query_texts = [OptionBatch._format_state(ex) for ex in examples]
    rows_out, unique_options = _rows_and_unique_options(examples)
    states = embed_unique(
        embedder, query_texts, embed_batch_size=embed_batch_size, label="eval_states"
    )
    options = embed_unique(
        embedder,
        unique_options,
        embed_batch_size=embed_batch_size,
        label="eval_options",
    )
    payload = {
        "states": states,
        "options": options,
        "choice_option_ids": [r["choice_option_ids"] for r in rows_out],
        "correct_idx": [r["correct_idx"] for r in rows_out],
        "qtypes": [r["qtype"] for r in rows_out],
        "prompt_format": PROMPT_FORMAT,
        "pool": embedder.pool_mode if hasattr(embedder, "pool_mode") else "mean",
        "domain": examples[0].get("domain", "") if examples else "",
    }
    torch.save(payload, out_path)
    return {"n_eval": len(examples), "n_eval_options": len(unique_options)}


def build_cache(
    examples: list[dict],
    *,
    out_dir: Path,
    embed_batch_size: int,
    max_length: int,
    domain: str,
    eval_examples: list[dict] | None = None,
) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)

    query_texts = [OptionBatch._format_state(ex) for ex in examples]
    rows_out, unique_options = _rows_and_unique_options(examples)

    embed_cfg = EmbedConfig(dtype=torch.float16, max_length=max_length)
    embedder = TextEmbedder(embed_cfg)

    print(
        f"Encoding {len(query_texts)} queries + {len(unique_options)} unique options "
        f"(domain={domain!r}, model={embed_cfg.model_name}, pool={embed_cfg.pool_mode}, "
        f"format={PROMPT_FORMAT}, fp16, max_length={max_length})"
    )
    embedder.sync()
    t0 = time.monotonic()

    states = embed_unique(
        embedder,
        query_texts,
        embed_batch_size=embed_batch_size,
        label="states",
    )
    options = embed_unique(
        embedder,
        unique_options,
        embed_batch_size=embed_batch_size,
        label="options",
    )

    eval_meta = {}
    if eval_examples:
        eval_meta = build_eval_pt(
            eval_examples,
            embedder=embedder,
            embed_batch_size=embed_batch_size,
            out_path=out_dir / "eval.pt",
        )

    embedder.sync()
    encode_s = time.monotonic() - t0

    states_path = out_dir / "states.pt"
    options_path = out_dir / "options.pt"
    rows_path = out_dir / "rows.jsonl"
    meta_path = out_dir / "meta.json"
    options_txt_path = out_dir / "option_texts.json"

    torch.save(states, states_path)
    torch.save(options, options_path)
    save_jsonl(rows_path, rows_out)
    options_txt_path.write_text(
        json.dumps(unique_options, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    disk_bytes = dir_size_bytes(out_dir)
    meta = {
        "domain": domain,
        "n_rows": len(examples),
        "n_unique_options": len(unique_options),
        "hidden_size": int(states.shape[1]),
        "states_shape": list(states.shape),
        "options_shape": list(options.shape),
        "pool": embed_cfg.pool_mode,
        "prompt_format": PROMPT_FORMAT,
        "dtype": "float16",
        "max_length": max_length,
        "embed_batch_size": embed_batch_size,
        "encode_seconds": round(encode_s, 2),
        "disk_bytes": disk_bytes,
        "disk_human": format_bytes(disk_bytes),
        "eval_jsonl": str(EVAL_SUPPORT_INTENT_PATH.relative_to(ROOT))
        if domain == DOMAIN_SUPPORT_INTENT
        else None,
        "eval_pt": "eval.pt" if eval_examples else None,
        **eval_meta,
        "files": {
            "states": states_path.name,
            "options": options_path.name,
            "rows": rows_path.name,
            "option_texts": options_txt_path.name,
        },
    }
    meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    return meta


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--domain",
        type=str,
        default=DOMAIN_SUPPORT_INTENT,
        help=f'domain filter (default: "{DOMAIN_SUPPORT_INTENT}")',
    )
    p.add_argument(
        "--n",
        type=int,
        default=None,
        help="subsample this many train rows (default: use all available in domain)",
    )
    p.add_argument(
        "--limit",
        type=int,
        default=None,
        help="smoke-test alias: cache only this many rows (overrides --n)",
    )
    p.add_argument("--seed", type=int, default=DEFAULT_SEED)
    p.add_argument("--embed-batch-size", type=int, default=DEFAULT_EMBED_BATCH_SIZE)
    p.add_argument("--max-length", type=int, default=DEFAULT_MAX_LENGTH)
    p.add_argument("--eval-size", type=int, default=EVAL_SIZE)
    p.add_argument(
        "--out",
        type=Path,
        default=CACHE_DIR,
        help="output directory (default: cache/)",
    )
    return p.parse_args()


def main() -> None:
    args = parse_args()
    n = args.limit if args.limit is not None else args.n
    if n is not None and n < 1:
        raise SystemExit("--n / --limit must be >= 1")
    if args.embed_batch_size < 1:
        raise SystemExit("--embed-batch-size must be >= 1")

    eval_path = (
        EVAL_SUPPORT_INTENT_PATH
        if args.domain == DOMAIN_SUPPORT_INTENT
        else ROOT / "data" / f"eval_{args.domain.lower().replace(' ', '_').replace(',', '')}.jsonl"
    )

    print(
        f"Collecting domain={args.domain!r} "
        f"(n={'all' if n is None else n}, seed={args.seed})…"
    )
    examples, eval_rows = collect_domain_examples(
        domain=args.domain,
        n=n,
        seed=args.seed,
        eval_path=eval_path,
        eval_size=args.eval_size,
    )
    n_choice = sum(1 for e in examples if e["qtype"] == "choice")
    n_noul = sum(1 for e in examples if e["qtype"] == "noul")
    print(
        f"  train={len(examples)} (choice={n_choice}, noul={n_noul}) | "
        f"eval={len(eval_rows)}"
    )

    meta = build_cache(
        examples,
        out_dir=args.out,
        embed_batch_size=args.embed_batch_size,
        max_length=args.max_length,
        domain=args.domain,
        eval_examples=eval_rows,
    )

    print("\n--- cache done ---")
    print(f"  domain:   {meta['domain']}")
    print(f"  states:   {meta['states_shape']}")
    print(f"  options:  {meta['options_shape']}  (unique)")
    if meta.get("n_eval"):
        print(f"  eval.pt:  {meta['n_eval']} rows / {meta['n_eval_options']} options")
    print(f"  encode:   {meta['encode_seconds']} s")
    print(f"  disk:     {meta['disk_human']}  ({meta['disk_bytes']} bytes)")
    print(f"  wrote:    {args.out}/")


if __name__ == "__main__":
    main()

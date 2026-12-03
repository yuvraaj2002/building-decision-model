---
name: decision-model-blog
description: >-
  Orchestrates a 4-agent blog pipeline (Structure → Concept writer → Reviewer →
  Visuals) for DecisionModel milestone posts. Use when writing or drafting a
  Decision Model blog post, series article, milestone write-up for engineers, or
  when the user asks for Blog Post N / Milestone N foundations content under
  assets/blog/.
disable-model-invocation: true
---

# Decision Model Blog Pipeline

Reusable Cursor skill for writing the DecisionModel technical blog series.
Audience: engineers building a System One decision model from scratch.
Author voice: Yuvraj — first-person journey OK; clear, concise, educational; no corporate fluff.

## Series (4 posts)

| # | Milestone focus | Suggested path |
|---|---|---|
| 1 | M0 foundations (state/question/options, embeddings, cache) | `assets/blog/01-milestone-0-foundations.md` |
| 2 | M1 frozen cosine baseline | `assets/blog/02-milestone-1-baseline.md` |
| 3 | M2–M3 heads / InfoNCE / hard negatives (as scoped) | `assets/blog/03-…` |
| 4 | M3/M4 scale, LoRA, or ship (as scoped) | `assets/blog/04-…` |

Each run produces **one** polished `.md` file. Later posts are separate invocations of this skill.

## Inputs

Require these before starting (ask if missing):

| Input | Example |
|---|---|
| **Milestone number** | `0` (or topic like "M1 baseline") |
| **Topic bullets** | User outline of must-cover points |
| **Output path** | `assets/blog/01-milestone-0-foundations.md` |

Optional: series framing notes, prior post paths to avoid duplication.

## Fact sources (read before drafting)

Pull **current** repo truth — do not invent APIs or shapes:

1. `ROADMAP.md` — milestones, measured numbers, session goals
2. `notes/` — milestone write-ups / log (if present)
3. `scripts/run/cache.py` — cache algorithm (train sample, global option dedupe, artifacts)
4. `src/data.py` — bev flattening, eval split
5. `src/embed.py`, `src/pool.py`, `src/config.py`, `src/option_batch.py` — model, pooling, labeled prompts
6. `cache/meta.json` (if present) — authoritative shapes/disk/timing for the last cache build
7. `diagrams/` or `assets/` existing visuals — reuse or reference
8. Notion via `.cursor/skills/decision-model-notion/SKILL.md` when session notes live there

**Accuracy rules:** Prefer concrete measured numbers from ROADMAP/notes/`meta.json`. Document CURRENT cache layout (e.g. correct option in `rows.jsonl` only; no `positive_idx.pt`). No secrets.

## Pipeline (4 agents)

Orchestrator spawns **local Task subagents** for the four roles when practical.

```
Task Progress:
- [ ] Structure agent — outline + series framing
- [ ] Concept writer — draft from outline + repo facts
- [ ] Reviewer — fact-check, voice, gaps/duplication
- [ ] Visuals agent — IMAGE_PROMPT / diagram placeholders
- [ ] Synthesize — one final .md at output path
```

### Order

**Default:** Structure → Writer → Reviewer → Visuals → synthesize.

**Alternate (faster):** Structure → (Writer ∥ Visuals on outline) → Reviewer → synthesize.

Do **not** write the final file until Reviewer (and Visuals if sequential) have run, unless the user asks for a draft-only pass.

### Role briefs

**1. Structure agent**

- Propose H1 / H2 / H3 outline only (no full prose).
- Frame this post in the 4-post series (what came before / what comes next).
- Map each user topic bullet to a section.
- Flag where a diagram would help (for Visuals later).
- Return: markdown outline + 3–6 sentence series framing note.

**2. Concept writer**

- Draft accurate technical narrative from repo truth + Structure outline.
- Tone: first-person OK (Yuvraj), engineer-to-engineer, concise.
- Cite shapes/numbers only if verified in code/docs/meta.
- End with a clean bridge to the next milestone when this is an early series post.
- Return: full draft markdown (no IMAGE_PROMPT yet unless Visuals already ran in parallel).

**3. Reviewer**

- Diff claims against `scripts/run/cache.py`, `src/data.py`, embed/pool/config, ROADMAP/`meta.json`.
- Catch wrong stories (e.g. "per-batch unique options" vs **global** dedupe in `cache.py`).
- Tighten voice; remove fluff/duplication; fix gaps.
- Return: revised markdown + short list of factual corrections made.

**4. Visuals agent**

- Insert placeholders where diagrams or AI images help understanding.
- Format (ready to paste into an image model):

```markdown
<!-- IMAGE_PROMPT: Short title
One paragraph prompt: style, content, labels, what to avoid.
-->
```

- Prefer architecture/flow diagrams over decorative art.
- Do not invent numbers in prompts that contradict the post.
- Return: markdown with placeholders inserted; keep prose intact.

## Orchestrator checklist

1. Confirm inputs (milestone, bullets, path).
2. Read fact sources listed above.
3. Spawn Structure → collect outline.
4. Spawn Writer with outline + fact pack (or Writer∥Visuals).
5. Spawn Reviewer with draft + paths to verify.
6. Spawn Visuals if not done in parallel; merge if needed.
7. Write **one** final file to the output path; create parent dirs as needed.
8. Optionally refresh `assets/blog/README.md` series index.
9. Summarize for the user: skill used, path, section outline, caveats for later posts.
10. **Do not commit** unless the user asks.

## Usage blurb (future posts)

Invoke this skill with milestone + bullets + path, e.g.:

- *“Using decision-model-blog: write Blog Post 2 (Milestone 1 baseline) covering labeled vs plain prompts, mean pooling win, 52.5% top-1, latency; output `assets/blog/02-milestone-1-baseline.md`.”*
- *“decision-model-blog for M2: InfoNCE + heads on cached vectors → `assets/blog/03-milestone-2-infonce.md`.”*

The orchestrator re-reads CURRENT code/`meta.json` each run so posts stay aligned with the repo.

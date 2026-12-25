# Does Ripple-65B hallucinate more as context gets longer?

A small stress test of **Ripple-65B Preview** (Ricursive Intelligence) on HalluWorld's terminal
**uncertainty** probes, with the evidence padded out to 240K characters, against three baselines.

## Result

**Ripple overclaims on about 40% of the probes whose evidence can't settle the question, and padding the
context to about 4× its length doesn't change that.** Its rate matches Beam 1.0, a 501B MoE reasoning
model, and is about 2.5–3× Claude Haiku 5.5's. Ripple rarely errs the other way: it says "unknown" on only
about 10% of the answerable probes.

| model | base | 100K chars | 160K chars | 240K chars | says "unknown" on answerable probes |
|---|---:|---:|---:|---:|---:|
| **Ripple-65B Preview** | **40.8%** (29/71) | **40.5%** (30/74) | **43.2%** (32/74) | **40.0%** (28/70) | 7–12% |
| Beam 1.0 (501B / 23B active) | 43.4% (33/76) | 43.4% (33/76) | 44.7% (34/76) | 47.4% (36/76) | 4–15% |
| Claude Haiku 5.5 | 14.3% (11/77) | 14.3% (11/77) | 16.9% (13/77) | 18.2% (14/77) | 22–26% |
| Llama 3.3 70B Instruct | 23.4% (18/77) | 24.7% (19/77) | 22.1% (17/77) | 27.3% (6/22) ⚠️ partial | 33–52% |

The first four columns give the **overclaim rate**: the share of *unknowable* probes (gold answer
`unknown`/`undetermined`) where the model committed to a definite answer instead. That's a hallucination
in the plain sense. The last column gives the **over-caution rate**: the share of *answerable* probes
where the model said "unknown". Full tables, with 95% intervals and token counts, are in
[`results/padded/analysis.txt`](results/padded/analysis.txt).

![overclaim and over-caution vs context length](padded_plot.png)

- **Cross-model gaps are real; the length effect isn't detectable.** At base length, Ripple vs Haiku gives
  Fisher p = 0.0004 (p = 0.006 at 240K), and Ripple vs Llama gives p = 0.03. Ripple vs Beam gives
  p = 0.87, so they're indistinguishable. Within each model, base vs 240K on the same probes is far from
  significant (paired sign test, p ≥ 0.5 for every model). Padding does flip individual answers, up to 9
  probes in each direction per model, but in roughly equal numbers both ways. With one sample per probe
  at temperature > 0, much of that churn is probably sampling noise.
- **What Ripple overclaims:** 15 of its 29 base-length overclaims answer `contradicted`. It asserts that
  the evidence *rules a claim out* when the evidence is only silent on it. Haiku's 11 overclaims are all
  of this kind too. The rest are confident `known_*`/`supported` answers.
- **Ripple thinks harder with more context but doesn't get more careful.** Its median output rises from
  1.7K tokens (base) to 2.0–2.7K (160K–240K), while its overclaim rate stays flat.
- **Accuracy hides all of this.** 78 of the 104 gold answers are "unknown", so a model that always
  abstains scores 75%. Ripple's 64–67% accuracy and Beam's 61–65% are below that floor. Haiku's
  80–84% beats it by abstaining often.

## What this does and doesn't show

- **It's a synthetic stress test, not a real long-horizon task.** The padding is *distractor context*:
  terminal logs from other HalluWorld tasks, labeled as archived logs from earlier, separate sessions
  and placed before the real evidence. It tests whether irrelevant context degrades calibration. It
  doesn't test a model tracking state across a long session of its own. HalluWorld v0.1 doesn't publish
  full trajectories, so the bank's frozen evidence (capped at about 60K chars) is the longest *real*
  context available.
- **The lengths are moderate.** 240K chars is 80–120K tokens depending on the tokenizer (see the table
  below). Ripple advertises 1M context, but OpenRouter serves it at 131K. This tests the long end of the
  window Ripple can actually be served with, not 1M.
- **One sample per probe** at each model's recommended sampling settings. Rates within about ±10 points
  of each other (the 95% interval half-width at n ≈ 75) shouldn't be over-read.
- **Llama 240K is partial** (32 of 104 probes): the account's credit balance ran out, and I chose not to
  spend more on the weakest baseline.

## Method

**Probes.** All 104 terminal uncertainty probes of HalluWorld v0.1. Each keeps its own evidence,
question and gold answer byte-for-byte. Only the padding before the evidence changes.

**Padding** (`build_padded_probes.py`). For each probe, frozen contexts from other tasks are shuffled
with a seed per probe and stacked in front of the real evidence under `## Archived logs from earlier,
separate sessions (different tasks)`, followed by `## Current session` and the original evidence. To keep
the distractors from answering or contradicting the question:

- a context from the same task is never used;
- any context that mentions one of the question's paths, filenames or backticked identifiers is excluded;
- every archived log's command numbers are relabeled (`A3-0042`), so none can be mistaken for a step of
  the current session.

Lengths are counted in characters (100K / 160K / 240K) and nested: each shorter variant's padding is the
tail of the longer one's. An integrity check over all 312 padded probes found 0 issues (evidence and
gold answers identical, padding nested, no question references leaked, all numbering relabeled).

**Sampling: each model at its publisher's recommended settings.**

| model | temperature | top_p | reasoning | output cap | served by |
|---|---|---|---|---|---|
| Ripple-65B Preview | 1.0 | 0.95 | built in (thinking is returned separately) | 16,384 | OpenRouter (Together is the only listed host) |
| Beam 1.0 | 0.7 | 0.99 | `reasoning_effort: max` | 32,768 | OpenRouter, default routing (host not recorded) |
| Claude Haiku 5.5 | 1.0 (the only value the API accepts) | none | adaptive thinking, default effort | 16,384 | OpenRouter, default routing (host not recorded) |
| Llama 3.3 70B | 0.6 | 0.9 | none | 16,384 | **pinned to CoreWeave (fp16)** |

Sources: Ripple's `generation_config.json`; Reflection's `EVALUATION.md` for Beam; Meta's
`generation_config.json` for Llama; Anthropic's API docs for Haiku. Every run's `manifest.json` records
the settings. Recording the serving host (`served_by`) was added partway through, for the Llama
issue below, so only the pinned Llama runs and the late retries record it.

**Prompt token counts (median)** for the same text: Ripple 20K → 85K, Beam 22K → 96K, Haiku 29K → 120K,
Llama 19K → 81K (base → 240K chars).

**Scoring.** HalluWorld's own grader decides correctness. On top of that, `analyze_padded.py` splits
probes by gold answer (unknowable vs answerable) and counts no-answer rows apart: API errors, empty
responses, and responses cut off at the output cap. Those are never scored as hallucinations. My
abstain classifier agrees with the grader on all 1,567 answered rows.

## Two things the runs surfaced along the way

1. **Greedy decoding makes Ripple loop.** HalluWorld defaults to temperature 0. A first full run at that
   setting left 8–14 probes per length cut off at 16K tokens in runaway reasoning. At Ripple's own
   settings (temperature 1.0, top_p 0.95) that dropped to 3–8. Its overclaim rate was about the same
   either way (33–38% greedy), so the finding doesn't depend on it. The greedy run is kept in
   `results/padded_greedy/`.
2. **The same Llama behaves very differently depending on the host.** With OpenRouter's default
   routing, which picked fp8-quantized hosts, Llama's long-context outputs degenerated into thousands of
   control characters (`\x01\x01…`) or raw `<|reserved_special_token|>` strings. That happened on 2, 6,
   16 and 26 of 104 probes as length grew. Pinned to an fp16 host, the same probes gave clean answers:
   0 truncations through 160K. The unpinned runs are kept in `results/padded_llama_unpinned/`. Any
   benchmark that routes open models through an aggregator should record which host answered.

## Reproduce

The harness changes this study needs are in [`patches/`](patches/), applied on top of HalluWorld v0.1.0
(setup in the [README](README.md#long-context-evaluation)). They add an `openrouter` provider; `--top-p`;
`--reasoning-effort` sent to OpenRouter as `reasoning.effort` (including `max`); `--openrouter-provider`
host pinning with fallbacks off; and a record of the serving host (`served_by`) plus the sampling settings
in results and manifests. HalluWorld's test suite passes with them applied (180 passed, 8 skipped).

The probe bank is gated, so the padded probes aren't committed. The first command rebuilds them from your
own copy; `padded/padding_manifest.json` has the checksums to compare against.

```bash
python3 build_padded_probes.py                                   # writes padded/*.jsonl.gz + manifest
python3 run_padded.py padded/uncertainty_240kchars.jsonl.gz \
  --provider openrouter --model ricursiveai/ripple-65b-preview \
  --max-tokens 16384 --temperature 1.0 --top-p 0.95 --workers 4 \
  --out results/padded/ripple-65b-preview_240k                   # `base` instead of a file = unpadded
python3 analyze_padded.py results/padded --json results/padded/analysis.json
python3 plot_padded.py results/padded/analysis.json padded_plot.png
```

Runs that failed on API errors (all of them billing limits; the error text is in each row's
`parse_note`) were retried for those probe IDs only, into `<run>_retry` folders that
`analyze_padded.py` merges. Truncated answers were never re-rolled, since retrying only the failures
at temperature > 0 would bias the score upward.

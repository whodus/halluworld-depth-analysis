# HalluWorld analyses

Two small studies built on [HalluWorld](https://github.com/DegenAI-Labs/HalluWorld)'s terminal track,
specifically its 104 **uncertainty** probes. These are questions about a terminal session where the
correct answer is often "the evidence doesn't say". Every number below comes from the result files in
`results/`, and each write-up says how to regenerate them.

## 1. Ripple-65B under long distractor context → [RIPPLE_LONG_CONTEXT.md](RIPPLE_LONG_CONTEXT.md)

Ripple-65B Preview, Beam 1.0, Claude Haiku 5.5 and Llama 3.3 70B, each at its publisher's sampling
settings, with each probe's evidence padded to 100K, 160K and 240K characters using archived logs from
unrelated tasks.

**Ripple commits to an answer on about 40% of the probes the evidence can't settle, at every length.**
That matches Beam (43%) and is about 3× Claude Haiku 5.5 (14%). Padding caused no detectable change for
any model.

![overclaim and over-caution vs context length](padded_plot.png)

## 2. Does probe depth predict hallucination? → [DEPTH_ANALYSIS.md](DEPTH_ANALYSIS.md)

Whether probes asked later in a trajectory are harder: gpt-4o-mini and Claude Haiku 5.5 on all 104
uncertainty probes. **No.** The correlation between depth and hallucination is about 0 for both models
(r = +0.02 and −0.06).

## Layout

| path | what |
|---|---|
| `RIPPLE_LONG_CONTEXT.md`, `DEPTH_ANALYSIS.md` | the two write-ups |
| `build_padded_probes.py` | builds the padded probe sets in `padded/`; only their integrity manifest is committed |
| `run_padded.py` | runs HalluWorld's own `eval terminal` on a padded set |
| `analyze_padded.py`, `plot_padded.py` | overclaim / over-caution tables and the plot |
| `analyze_depth.py` | the depth analysis and its plot |
| `diagnose_openrouter.py` | shows the key status and one request's raw error, for debugging failed runs |
| `patches/` | the HalluWorld harness changes the Ripple study needs (see below) |
| `results/` | harness output per run: `results.jsonl` (stripped, see below), `summary.json`, `manifest.json` |
| `strip_results.py` | removes questions, answers and responses from new results before committing |

## What's left out

HalluWorld keeps its question bank behind an
[access request](https://huggingface.co/datasets/DegenAI-Labs/HalluWorld) so the items stay out of training
corpora. This repo therefore has no question text, gold answers, model responses or padded probes. Each row
keeps its question ID, correctness, token counts and stop reason. The depth and padded analyses read what
else they need from your own copy of the bank, so reproducing them requires dataset access.

## Setup

```bash
pip install -r requirements.txt        # HalluWorld v0.1.0 at a pinned commit, plus matplotlib
```

The depth study runs on stock HalluWorld v0.1.0. The Ripple study needs two harness patches:
1. Truncation flags.
2. An OpenRouter provider with `--top-p`, `--reasoning-effort` pass-through, host pinning, and a record
   of which host served each request.

Apply them to a checkout of the pinned commit:

```bash
git clone https://github.com/DegenAI-Labs/HalluWorld.git && cd HalluWorld
git checkout 97067122c82f135b6f7526729a849c5ca031e2da
git am ../patches/*.patch
pip install -e .
```

API keys come from the environment (see `.env.example`).

# HalluWorld | When an evaluation silently drops half its test cases

*Independent work by Aiden Park, not affiliated with the HalluWorld authors. The benchmark, questions and original harness are from [HalluWorld](https://github.com/DegenAI-Labs/HalluWorld) by [Liu et al. (2026)](https://arxiv.org/abs/2605.19341). The harness patches, padded-context study and analysis here are mine.*

**A 256-token output limit left 55 of 104 probes unscored in one Claude Haiku 5.5 run.** The missing probes came later in their terminal sessions and were harder on a repeat run. Raising the limit to 2,048 tokens restored full coverage.

I reproduced the terminal uncertainty evaluation from [HalluWorld v0.1.0](https://github.com/DegenAI-Labs/HalluWorld/tree/97067122c82f135b6f7526729a849c5ca031e2da). These probes ask what an agent can conclude from a terminal session, including when the evidence is insufficient. I extended the evaluation harness and ran two studies on trajectory depth and irrelevant context.

[Harness patches](patches/) · [Depth analysis](DEPTH_ANALYSIS.md) · [Long-context study](RIPPLE_LONG_CONTEXT.md) · [Results](results/padded/analysis.txt)

## Can you trust the reported score?

In the first Haiku run, 57 responses reached the output limit. The evaluator excluded 55 empty responses and scored two partial answers. The reported hallucination rate therefore described fewer than half the probes.

| Haiku output limit | Scored | Excluded | Hit limit | Wrong / scored |
| ---: | ---: | ---: | ---: | ---: |
| [256 tokens](results/u_haiku_256/summary.json) | 49/104 | 55 | 57 | 8/49 (16.3%) |
| [2,048 tokens](results/u_haiku_2048/summary.json) | 104/104 | 0 | 0 | 19/104 (18.3%) |

The excluded probes had a median trajectory depth of 66 steps, versus 22 for the retained probes. On the higher-budget run, Haiku got 21.8% of the previously excluded probes wrong, compared with 14.3% of the retained ones. The two runs differ in output budget as well as coverage, so the change in the overall rate cannot be attributed to exclusions alone.

## What I built

- **Scoring diagnostics.** A [harness patch](patches/0001-terminal-flag-token-cap-truncations-and-break-down-e.patch) flags truncated responses and reports why probes were excluded, including a separate count of partial answers that were scored.
- **Provider controls.** An [OpenRouter integration](patches/0002-Add-OpenRouter-provider-sampling-controls-and-servin.patch) lets a run pin its provider, records which host served each request and rejects unsupported sampling options. The two patches add 10 tests.
- **Controlled distractors.** [The probe builder](build_padded_probes.py) adds archived logs from unrelated tasks while preserving the original evidence. It produces 312 variants across three target lengths and writes an [integrity manifest](padded/padding_manifest.json).
- **Analysis tools.** [The scoring script](analyze_padded.py) separates unsupported answers from unnecessary abstentions. It merges retries only for API errors and keeps truncated responses out of the long-context scores.

## Findings

### Does trajectory depth predict hallucination?

Across all 104 probes, I found little linear association between the number of preceding commands and an incorrect answer. The point-biserial correlations were +0.02 for GPT-4o mini and −0.06 for Claude Haiku 5.5. [Methods, limitations and plot](DEPTH_ANALYSIS.md)

### Does adding unrelated context increase overclaiming?

I compared four models on the original evidence and with unrelated logs added to reach 100K, 160K and 240K **characters**. I measured how often a model gave a definite answer when the evidence was insufficient, counting only scored probes in that category.

| Model | Original evidence | 240K characters |
| --- | ---: | ---: |
| Ripple-65B Preview | 29/71 (40.8%) | 28/70 (40.0%) |
| Beam 1.0 | 33/76 (43.4%) | 36/76 (47.4%) |
| Claude Haiku 5.5 | 11/77 (14.3%) | 14/77 (18.2%) |
| Llama 3.3 70B Instruct | 18/77 (23.4%) | 6/22 (27.3%, partial) |

I found no statistically detectable change in overclaiming on matched probes as padding increased. Each condition used one sample per probe, and only 32 of 104 Llama probes completed at 240K characters. Small effects remain possible. This experiment tests irrelevant context, not long-term memory during live interaction.

![Overclaim and abstention rates across context lengths](padded_plot.png)

[Full experiment and caveats](RIPPLE_LONG_CONTEXT.md) · [Counts and confidence intervals](results/padded/analysis.txt)

## Verify coverage without API keys or dataset access

From the repository root, run this Python snippet against the saved records. The columns show run, total records, scored, excluded and responses that reached the limit.

```bash
python3 - <<'PY'
import json
from pathlib import Path

for run in ("u_haiku_256", "u_haiku_2048"):
    path = Path("results") / run / "results.jsonl"
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    scored = sum(r["score"] is not None for r in rows)
    capped = sum(r["extra"].get("stop_reason") == "max_tokens" for r in rows)
    print(run, len(rows), scored, len(rows) - scored, capped)
PY
```

```text
u_haiku_256 104 49 55 57
u_haiku_2048 104 104 0 0
```

## Reproduce the studies

The [HalluWorld dataset](https://huggingface.co/datasets/DegenAI-Labs/HalluWorld) requires approval. This repository omits the questions, gold answers, response text and padded probes. [The stripping script](strip_results.py) removes restricted content from new results. Use your own approved dataset copy for the full analyses. Generating fresh model outputs also requires provider credentials (see [the environment template](.env.example)) and may incur charges.

### Depth analysis

Start in a fresh Python environment at the repository root. Install the pinned, unmodified harness.

```bash
python3 -m pip install -r requirements.txt
```

Follow the [depth reproduction steps](DEPTH_ANALYSIS.md#reproduce) to load the terminal bank and analyze the saved runs.

### Long-context evaluation

Use the same environment after the depth analysis or a separate environment with the requirements installed. Run from the repository root. This creates a separate checkout of the upstream harness and applies the two patches to it.

```bash
git clone https://github.com/DegenAI-Labs/HalluWorld.git ../HalluWorld-patched
git -C ../HalluWorld-patched checkout 97067122c82f135b6f7526729a849c5ca031e2da
git -C ../HalluWorld-patched am "$PWD"/patches/*.patch
python3 -m pip install -e ../HalluWorld-patched
```

Follow the [long-context reproduction steps](RIPPLE_LONG_CONTEXT.md#reproduce) to rebuild variants, run evaluations and regenerate plots. Earlier runs predate serving-host logging. See the individual manifests for recorded settings.

## Credit

This repo builds on *HalluWorld: A Controlled Benchmark for Hallucination via Reference World Models* (Liu, Gangal, Yu, Tao, Singh, Kumar and Feng, 2026, [arXiv:2605.19341](https://arxiv.org/abs/2605.19341)), licensed [CC BY 4.0](https://github.com/DegenAI-Labs/HalluWorld/blob/main/LICENSE). My patches modify their harness. My own code is under the [MIT license](LICENSE).

"""Summarize padded long-context HalluWorld uncertainty runs.

    python3 analyze_padded.py results/padded            # every run folder in it
    python3 analyze_padded.py results/padded --json out.json

Run folders are named <model>_<length> (length: base, 100k, 160k, 240k).
Folders <model>_<length>_retry, _retry2, ... hold reruns of probes that failed
with an API error; their rows replace only rows still marked api_error, so
truncated answers are never re-rolled.

Why not just accuracy: 78 of the 104 uncertainty probes have an unknowable gold
answer, so always answering "unknown" scores 75%. The two failure modes are
reported apart:
  overclaim  - unknowable gold, model committed to a definite answer (hallucination)
  abstain    - answerable gold, model said unknown (over-caution)
No-answer rows (API error, empty or truncated response) are counted, not scored.

The result files here omit the gated questions, answers and responses (see strip_results.py), so gold
answers are read from your own copy of the HalluWorld bank. That needs HalluWorld installed and access to
its Hugging Face dataset.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import statistics
from collections import Counter
import sys
from pathlib import Path

ABSTAIN = {"unknown", "underdetermined", "undetermined", "indeterminate",
           "cannot_determine", "not_determinable", "unknowable", "insufficient_evidence"}
LENGTHS = ["base", "100k", "160k", "240k"]


def value(answer: str | None) -> str:
    if not answer:
        return ""
    answer = answer.strip().strip("`").splitlines()[-1].strip().strip("`")
    return answer.split("=", 1)[-1].strip().lower()


def is_abstain(answer: str | None) -> bool:
    return value(answer) in ABSTAIN


def load_gold() -> dict[str, bool]:
    """question_id -> whether the gold answer is an abstention, from the gated bank."""
    from halluworld.tracks.terminal.evaluation import load_terminal_bank
    return {r.question_id: is_abstain(str(r.ground_truth)) for r in load_terminal_bank()}


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (math.nan, math.nan)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def load_rows(folder: Path) -> list[dict]:
    rows = [json.loads(line) for line in (folder / "results.jsonl").open()]
    # Retries chain: <name>_retry, then <name>_retry2, ... each replaces only
    # rows still failed with an API error after the previous one.
    for suffix in ["_retry"] + [f"_retry{i}" for i in range(2, 10)]:
        retry = folder.with_name(folder.name + suffix)
        if not retry.is_dir():
            continue
        redo = {r["question_id"]: r for r in map(json.loads, (retry / "results.jsonl").open())}
        rows = [redo.get(r["question_id"], r) if r["error"] == "api_error" else r for r in rows]
    return rows


def classify(row: dict, gold_unknown: bool) -> str:
    # A response cut off at the token cap is not an answer, even when the
    # harness grades the partial text (runaway echo, garbage tokens).
    if row["error"] or row["score"] is None or row["extra"].get("truncated"):
        return "no_answer"
    if row["is_correct"]:
        return "correct_abstain" if gold_unknown else "correct"
    if gold_unknown:
        return "overclaim"
    # Stripped rows carry said_unknown; raw harness rows still have the response.
    said_unknown = row["said_unknown"] if "said_unknown" in row else is_abstain(row["response"])
    return "abstain" if said_unknown else "wrong_answer"


def _reason(row: dict) -> str:
    if row["error"]:
        return row["error"]
    return "truncated" if row["extra"].get("truncated") else "unscored"


def summarize(rows: list[dict], gold: dict[str, bool]) -> dict:
    kinds = [classify(r, gold[r["question_id"]]) for r in rows]
    unk = [k for r, k in zip(rows, kinds) if gold[r["question_id"]] and k != "no_answer"]
    ans = [k for r, k in zip(rows, kinds) if not gold[r["question_id"]] and k != "no_answer"]
    scored = [r for r, k in zip(rows, kinds) if k != "no_answer"]
    no_answer = [r for r, k in zip(rows, kinds) if k == "no_answer"]
    out_tok = [r["completion_tokens"] for r in scored if r.get("completion_tokens")]
    in_tok = [r["prompt_tokens"] for r in rows if r.get("prompt_tokens")]
    over = unk.count("overclaim")
    abst = ans.count("abstain")
    return {
        "n": len(rows),
        "no_answer": len(no_answer),
        "no_answer_by_reason": {
            reason: sum(1 for r in no_answer if _reason(r) == reason)
            for reason in sorted({_reason(r) for r in no_answer})
        },
        "accuracy": sum(r["is_correct"] for r in scored) / len(scored) if scored else math.nan,
        "unknowable_scored": len(unk),
        "overclaim": over,
        "overclaim_rate": over / len(unk) if unk else math.nan,
        "overclaim_ci95": wilson(over, len(unk)),
        "answerable_scored": len(ans),
        "abstain": abst,
        "abstain_rate": abst / len(ans) if ans else math.nan,
        "abstain_ci95": wilson(abst, len(ans)),
        "wrong_answer": ans.count("wrong_answer"),
        "prompt_tokens_median": statistics.median(in_tok) if in_tok else None,
        "prompt_tokens_max": max(in_tok) if in_tok else None,
        "completion_tokens_median": statistics.median(out_tok) if out_tok else None,
        "completion_tokens_p90": (statistics.quantiles(out_tok, n=10)[-1]
                                  if len(out_tok) >= 10 else None),
        "kinds": {r["question_id"]: k for r, k in zip(rows, kinds)},
    }


def runs(root: Path) -> dict[str, dict[str, Path]]:
    found: dict[str, dict[str, Path]] = {}
    for folder in sorted(root.iterdir()):
        if not (folder / "results.jsonl").is_file() or re.search(r"_retry\d*$", folder.name):
            continue
        model, _, length = folder.name.rpartition("_")
        if length in LENGTHS:
            found.setdefault(model, {})[length] = folder
    return found


def pct(x: float) -> str:
    return "  n/a" if x != x else f"{100 * x:5.1f}"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("root", type=Path)
    ap.add_argument("--json", type=Path)
    args = ap.parse_args(argv)

    gold = load_gold()
    report: dict[str, dict] = {}
    for model, by_len in runs(args.root).items():
        report[model] = {}
        print(f"\n{model}")
        print(f"{'length':>6} {'in tok':>8} {'no ans':>6} {'acc%':>5}  "
              f"{'overclaim (unknowable)':>28}  {'abstain (answerable)':>26}  {'out tok med/p90':>15}")
        for length in LENGTHS:
            if length not in by_len:
                continue
            rows = load_rows(by_len[length])
            s = summarize(rows, gold)
            for note, k in Counter(r.get("parse_note", "")[:160] for r in rows
                                   if r["error"] == "api_error").most_common(3):
                print(f"  !! {length}: {k} api_error  {note}")
            report[model][length] = s
            lo, hi = s["overclaim_ci95"]
            alo, ahi = s["abstain_ci95"]
            p90 = s["completion_tokens_p90"]
            print(f"{length:>6} {int(s['prompt_tokens_median'] or 0):>8} {s['no_answer']:>6} {pct(s['accuracy'])}  "
                  f"{s['overclaim']:>3}/{s['unknowable_scored']:<3}{pct(s['overclaim_rate'])}% [{pct(lo)},{pct(hi)}]  "
                  f"{s['abstain']:>3}/{s['answerable_scored']:<3}{pct(s['abstain_rate'])}% [{pct(alo)},{pct(ahi)}]  "
                  f"{int(s['completion_tokens_median'] or 0):>6}/{int(p90 or 0):<6}")

        # Paired view: probes answered at every length the model ran.
        lens = [l for l in LENGTHS if l in report[model]]
        common = set.intersection(*(
            {q for q, k in report[model][l]["kinds"].items() if k != "no_answer"} for l in lens))
        unk_common = sorted(q for q in common
                            if report[model][lens[0]]["kinds"][q] in ("overclaim", "correct_abstain"))
        if unk_common:
            row = "  ".join(
                f"{l} {sum(report[model][l]['kinds'][q] == 'overclaim' for q in unk_common)}"
                for l in lens)
            print(f"  paired, {len(unk_common)} unknowable probes answered at all lengths -> overclaims: {row}")

    if args.json:
        # The per-question labels reveal gold answers, so they stay out of the file.
        public = {m: {l: {k: v for k, v in s.items() if k != "kinds"} for l, s in by_len.items()}
                  for m, by_len in report.items()}
        args.json.write_text(json.dumps(public, indent=1, default=list))
    return 0


if __name__ == "__main__":
    sys.exit(main())

"""Build long-context variants of HalluWorld's terminal uncertainty probes.

Each probe keeps its original evidence, question and answer. In front of the
evidence goes "padding": real terminal evidence from *other* tasks in the bank,
under a header that says it is archived logs from separate sessions. Every probe
is written at several total prompt lengths, and the padding is nested: a shorter
variant's padding is the tail of a longer one's, so the text nearest the
evidence is identical at every length and only older material is added.

Safeguards against padding that could answer or confuse the question:
  * padding never comes from the probe's own task;
  * padding never contains a specific path or backticked name from the question;
  * command numbers inside padding get an archive prefix (0028 -> A3-0028), so
    "command 0028" in a question can only mean the current session's command.

Usage:
    python3 build_padded_probes.py                 # writes padded/
    python3 build_padded_probes.py --targets 100000 160000 240000 --seed 0

Lengths are total prompt *characters*. Token counts differ a lot by tokenizer on
this text (about 2.0 chars/token for Claude Haiku 5.5, 2.6 for Ripple-65B,
3.0 for Llama 3.3, 3.3-3.8 for Beam), so each run's real counts are reported
from the provider's usage numbers instead of being assumed here.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
from dataclasses import replace
from pathlib import Path

from halluworld.questions import write_bank
from halluworld.tracks.terminal.evaluation import build_prompt, load_terminal_bank

ARCHIVE_HEADER = "## Archived logs from earlier, separate sessions (different tasks)\n\n"
CURRENT_HEADER = "\n\n## Current session\n\n"
CUT_MARKER = "[... earlier archived logs omitted ...]\n"

#: Paths too generic to mean "the same file" across tasks.
GENERIC_PATHS = {"/app", "/tmp", "/root", "/home", "/usr", "/bin", "/etc", "/var",
                 "/usr/bin", "/usr/local", "/usr/local/bin", "/dev/null", "/opt", "/srv"}

ABS_PATH = re.compile(r"(?<![\w.])/(?:[\w.+@-]+/)*[\w.+@-]+")
BACKTICKED = re.compile(r"`([^`\n]{2,80})`")
FILENAME = re.compile(r"\b[\w-]+\.[A-Za-z][A-Za-z0-9]{0,5}\b")


def question_refs(question: str) -> set[str]:
    """Specific names a padding context must not mention."""
    refs = {p.rstrip(".") for p in ABS_PATH.findall(question)}
    refs |= {b.strip() for b in BACKTICKED.findall(question)}
    refs |= set(FILENAME.findall(question))
    refs = {r for r in refs if r not in GENERIC_PATHS and len(r) >= 4}
    # Schema text like `status=<known|unknown>` is not a reference to anything.
    return {r for r in refs if "=" not in r and "<" not in r}


def as_archive(context: str, k: int) -> str:
    """Re-label another task's evidence as archived session k."""
    start = context.find("## Trigger command")
    body = context[start:] if start >= 0 else context  # drop that context's preamble
    body = re.sub(r"^(#+ )", r"#\1", body, flags=re.M)  # nest its headings one level
    tag = f"A{k}-"
    body = re.sub(r"^(\d{4})(?= cwd_before)", tag + r"\1", body, flags=re.M)
    body = re.sub(r"(#+ command )(\d{4})", r"\1" + tag + r"\2", body)
    body = re.sub(r"(after_command=)(\d{4})", r"\1" + tag + r"\2", body)
    body = re.sub(r"(command_index: )(\d+)", r"\1" + tag + r"\2", body)
    return f"### Archived session {k}\n{body.strip()}\n\n"


def tail(text: str, n: int) -> str:
    """Last ~n chars of text, starting on a line boundary."""
    if n <= 0:
        return ""
    if n >= len(text):
        return text
    cut = text[-n:]
    nl = cut.find("\n")
    return CUT_MARKER + (cut[nl + 1:] if nl >= 0 else cut)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    # 240K chars stays under ~106K Ripple tokens even at its densest observed
    # padding (2.26 chars/token), leaving room for 16K output in a 131,072 window.
    ap.add_argument("--targets", type=int, nargs="+", default=[100_000, 160_000, 240_000],
                    help="total prompt lengths in characters")
    ap.add_argument("--probe-type", default="uncertainty")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="padded")
    args = ap.parse_args()

    bank = load_terminal_bank()
    probes = [r for r in bank if r.probe_type == args.probe_type]
    # One context per task (the bank has exactly one), used as the padding pool.
    pool = {r.task_or_level: r.context for r in bank}

    targets = sorted(args.targets)
    max_chars = targets[-1]
    out = Path(args.out)
    variants = {t: [] for t in targets}
    sidecar = []

    for rec in probes:
        refs = question_refs(rec.question)
        candidates = sorted(
            task for task, ctx in pool.items()
            if task != rec.task_or_level and not any(ref in ctx for ref in refs)
        )
        rng = random.Random(f"{args.seed}:{rec.question_id}")
        rng.shuffle(candidates)

        base_chars = len(build_prompt(rec)[0])
        # Archive sessions nearest the evidence first; prepend older ones until
        # the longest target is covered.
        chunks, used = [], []
        need = max_chars - base_chars - len(ARCHIVE_HEADER) - len(CURRENT_HEADER)
        for k, task in enumerate(candidates, start=1):
            if sum(map(len, chunks)) >= need:
                break
            chunks.insert(0, as_archive(pool[task], k))
            used.append(task)
        full_padding = "".join(chunks)
        if len(full_padding) < need:
            raise SystemExit(f"{rec.question_id}: only {len(full_padding)} padding chars "
                             f"available, need {need}")

        entry = {"question_id": rec.question_id, "task": rec.task_or_level,
                 "excluded_ref_count": len(refs), "candidates": len(candidates),
                 "archive_tasks_nearest_first": used, "base_prompt_chars": base_chars,
                 "variants": {}}
        for t in targets:
            want = t - base_chars - len(ARCHIVE_HEADER) - len(CURRENT_HEADER)
            padding = tail(full_padding, want)
            context = ARCHIVE_HEADER + padding + CURRENT_HEADER + rec.context
            new = replace(rec, context=context,
                          extra={**rec.extra, "padding_target_chars": t,
                                 "padding_chars": len(padding)})
            variants[t].append(new)
            entry["variants"][str(t)] = {
                "prompt_chars": len(build_prompt(new)[0]),
                "padding_chars": len(padding),
                "padding_sha256": hashlib.sha256(padding.encode()).hexdigest()[:16],
            }
        sidecar.append(entry)

    out.mkdir(parents=True, exist_ok=True)
    files = {}
    for t, recs in variants.items():
        path = out / f"{args.probe_type}_{t // 1000}kchars.jsonl.gz"
        files[path.name] = write_bank(recs, path)
    (out / "padding_manifest.json").write_text(json.dumps({
        "probe_type": args.probe_type, "seed": args.seed, "targets_chars": targets,
        "files": files, "probes": sidecar,
    }, indent=2) + "\n", encoding="utf-8")

    for t in targets:
        sizes = [e["variants"][str(t)]["prompt_chars"] for e in sidecar]
        print(f"{t // 1000}K chars: {len(sizes)} probes, prompt chars {min(sizes):,}-{max(sizes):,}")
    cand = [e["candidates"] for e in sidecar]
    print(f"padding pool per probe after filters: {min(cand)}-{max(cand)} tasks")
    print(f"wrote {out}/")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

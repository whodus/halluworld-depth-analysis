"""Remove HalluWorld's gated questions and answers from result files, in place.

HalluWorld distributes its question bank behind an access request so the items don't end up in
training corpora. Raw harness output repeats every question, gold answer and model response, so run
this on new results before committing them (keep your own copy of the raw files elsewhere):

    python3 strip_results.py results padded

  results.jsonl          keeps only the fields listed below. Wrong answers also get `said_unknown`,
                         which analyze_padded.py needs to tell over-caution from a wrong answer.
  analysis.json          drops the per-question outcome labels, which reveal the gold answers.
  padding_manifest.json  drops the names taken from each question, keeping their count.

Safe to run twice. Padded probe sets (padded/*.jsonl.gz) contain full probes: never commit them.
"""
import json
import sys
from pathlib import Path

from analyze_padded import is_abstain

# An allowlist, so a field added by a future harness version is dropped by default.
KEEP = ["schema_version", "run_id", "track", "suite", "level", "question_id", "probe_type", "trial",
        "provider", "model", "model_requested", "is_correct", "score", "error", "parse_note",
        "prompt_tokens", "completion_tokens", "latency_s", "said_unknown"]
KEEP_EXTRA = ["stop_reason", "truncated", "attempts", "context_chars_omitted", "served_by"]


def strip_row(row):
    out = {k: row[k] for k in KEEP if k in row}
    if row.get("is_correct") is False and "response" in row:
        out["said_unknown"] = is_abstain(row["response"])
    extra = row.get("extra") or {}
    out["extra"] = {k: extra[k] for k in KEEP_EXTRA if k in extra}
    return out


def strip_file(path):
    old = path.read_text(encoding="utf-8")
    if path.name == "results.jsonl":
        rows = [strip_row(json.loads(line)) for line in old.splitlines() if line.strip()]
        new = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
    elif path.name == "analysis.json":
        data = json.loads(old)
        for lengths in data.values():
            for summary in lengths.values():
                summary.pop("kinds", None)
        new = json.dumps(data, indent=1)
    else:
        data = json.loads(old)
        for probe in data["probes"]:
            if "excluded_refs" in probe:
                probe["excluded_ref_count"] = len(probe.pop("excluded_refs"))
        new = json.dumps(data, indent=2) + "\n"
    if new != old:
        path.write_text(new, encoding="utf-8")
    return new != old


def main(roots):
    if not roots:
        raise SystemExit(__doc__)
    for root in roots:
        for name in ("results.jsonl", "analysis.json", "padding_manifest.json"):
            for path in sorted(Path(root).rglob(name)):
                print("stripped" if strip_file(path) else "already clean", path)


if __name__ == "__main__":
    main(sys.argv[1:])

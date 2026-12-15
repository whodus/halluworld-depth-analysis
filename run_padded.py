"""Run `halluworld eval terminal` on a padded probe set instead of the packaged bank.

Everything after the bank file is passed to the harness unchanged, so prompts,
grading, exclusions, truncation flags and output files are exactly HalluWorld's.
The only difference is where the probes come from; that file, its sha256 and
its padding settings are recorded in <out>/padding.json.

    python3 run_padded.py padded/uncertainty_160kchars.jsonl.gz \
        --provider openrouter --model ricursiveai/ripple-65b-preview \
        --max-tokens 16384 --out results/padded/ripple_160k

Pass `base` instead of a file to run the unpadded packaged bank (same harness).
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import halluworld.tracks.terminal.evaluation as termeval
from halluworld import cli
from halluworld.questions import read_bank


def _out_dir(argv: list[str]) -> Path:
    for flag in ("--out",):
        if flag in argv:
            return Path(argv[argv.index(flag) + 1]).expanduser()
    raise SystemExit("--out is required")


def main(argv: list[str]) -> int:
    if not argv or argv[0] in ("-h", "--help"):
        print(__doc__)
        return 0
    bank, rest = argv[0], argv[1:]
    if "--probe-types" not in rest:
        rest += ["--probe-types", "uncertainty"]

    info: dict = {"bank": bank}
    if bank != "base":
        path = Path(bank)
        records = list(read_bank(path))
        termeval.load_terminal_bank = lambda version="v0.1": records
        info["bank_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
        info["probes"] = len(records)
        manifest = path.parent / "padding_manifest.json"
        if manifest.is_file():
            m = json.loads(manifest.read_text())
            info.update({k: m[k] for k in ("seed", "targets_chars")})

    out = _out_dir(rest)
    rc = cli.main(["eval", "terminal", *rest])
    out.mkdir(parents=True, exist_ok=True)
    (out / "padding.json").write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
    return rc


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))

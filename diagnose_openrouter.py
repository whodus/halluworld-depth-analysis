"""Print OpenRouter key status, then send one failing probe and print the raw error.

    python3 diagnose_openrouter.py                      # Ripple, first ID in the Ripple retry list
    python3 diagnose_openrouter.py MODEL BANK QID [PROVIDER]

Reads OPENROUTER_API_KEY from the environment and never prints it. Costs at most
one probe (about $0.02) if the request goes through.
"""
import json
import os
import urllib.request

from openai import OpenAI

from halluworld.questions import read_bank
from halluworld.tracks.terminal.evaluation import SYSTEM_PROMPT, build_prompt

key = os.environ["OPENROUTER_API_KEY"]

req = urllib.request.Request("https://openrouter.ai/api/v1/key",
                             headers={"Authorization": f"Bearer {key}"})
info = json.load(urllib.request.urlopen(req))["data"]
print("key status:", json.dumps({k: info.get(k) for k in
      ("limit", "limit_remaining", "usage", "is_free_tier", "rate_limit")}))

import sys

if len(sys.argv) >= 4:
    model, bank, qid = sys.argv[1:4]
    pin = sys.argv[4] if len(sys.argv) > 4 else None
else:
    model, bank, pin = "ricursiveai/ripple-65b-preview", "padded/uncertainty_240kchars.jsonl.gz", None
    qid = open("results/padded/ripple_240k_retry_ids.txt").readline().strip()
record = next(r for r in read_bank(bank) if r.question_id == qid)
prompt, _ = build_prompt(record)
print(f"sending {qid} ({len(prompt):,} chars)")
try:
    resp = OpenAI(base_url="https://openrouter.ai/api/v1", api_key=key).chat.completions.create(
        model=model,
        messages=[{"role": "system", "content": SYSTEM_PROMPT},
                  {"role": "user", "content": prompt}],
        max_tokens=16384, temperature=1.0, top_p=0.95,
        extra_body={"provider": {"order": [pin], "allow_fallbacks": False}} if pin else None)
    print("OK:", getattr(resp, "provider", None), resp.choices[0].message.content, resp.usage)
except Exception as exc:  # show exactly what the harness swallowed
    print(type(exc).__name__, getattr(exc, "status_code", ""))
    print(getattr(exc, "body", None) or exc)

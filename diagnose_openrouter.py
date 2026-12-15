"""Print OpenRouter key status, then send one probe and print the raw result or error.

    python3 diagnose_openrouter.py MODEL BANK QUESTION_ID [PINNED_HOST]
    python3 diagnose_openrouter.py meta-llama/llama-3.3-70b-instruct \
        padded/uncertainty_160kchars.jsonl.gz terminal/000090 coreweave

Useful when a run fails with API errors: shows the key's limit and usage, and
the provider's own error message for one request. Reads OPENROUTER_API_KEY from
the environment and never prints it. Costs one probe if the request succeeds.
"""
import json
import os
import sys
import urllib.request

from openai import OpenAI

from halluworld.questions import read_bank
from halluworld.tracks.terminal.evaluation import SYSTEM_PROMPT, build_prompt

if len(sys.argv) not in (4, 5):
    sys.exit(__doc__)
model, bank, qid = sys.argv[1:4]
pin = sys.argv[4] if len(sys.argv) == 5 else None

key = os.environ["OPENROUTER_API_KEY"]

req = urllib.request.Request("https://openrouter.ai/api/v1/key",
                             headers={"Authorization": f"Bearer {key}"})
info = json.load(urllib.request.urlopen(req))["data"]
print("key status:", json.dumps({k: info.get(k) for k in
      ("limit", "limit_remaining", "usage", "is_free_tier", "rate_limit")}))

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

"""
P1 SECOND BACKBONE — gpt-oss-120b  (v1.1-gptoss, 7 Nov 2026)

v1.1 change (after gptoss run1): 35/250 problems had no blind-solve majority because many solve
replies were not parsed (gpt-oss writes e.g. "**Final answer:** 18" or "\\boxed{18}"). v1.1 only cleans the
FINAL ANSWER line of blind-solve replies so the frozen regex can read it; prompts and stages are unchanged.
Replies that still cannot be read are saved to blind_unparsed.jsonl for checking.

Runs the FROZEN pipeline p1_pipeline_v1_0.py unchanged (same prompts, stages, sample, scoring),
with only the model changed: Llama 3.3 70B -> openai/gpt-oss-120b (OpenRouter, Zero Data Retention).
Every role (tutor draft, extraction, blind solve, checking, repair) uses gpt-oss-120b, as in decision D1
("same model throughout, self-reflective").

Differences from v1.0 (all in this file, none in the frozen file):
  1. MODEL = "openai/gpt-oss-120b"; reasoning effort set by --effort (default "low"), recorded in config.
  2. Stops at once on 401 / 402 / 403 / 404 (bad key, no credit, key limit, no ZDR endpoint)
     instead of saving failures as ABSTAIN (fixes the 403 problem seen in the A1 run).
  3. Results go to their own folder: gptoss_v1.0_<run_label>_<condition>.

Run (Mac Terminal, inside the code folder; key exported as usual):
  python3 p1_gptoss_v1_1.py --mock --run_label test --items 102,321          # free plumbing test
  python3 p1_gptoss_v1_1.py --run_label smoke --items 102,321,673,681,845     # SMOKE: 5 problems x 2 (~cents)
  caffeinate -i python3 p1_gptoss_v1_1.py --run_label run1                   # FULL: same 250 problems (seed 2028)
Resume after a stop: repeat the same command (finished cases are skipped).
"""
import sys, os, time, json, re
import p1_pipeline_v1_0 as P

GPTOSS_VERSION = "v1.1-gptoss"
P.MODEL = "openai/gpt-oss-120b"

# ---- own option: --effort (removed from argv before the frozen main() parses the rest)
EFFORT = "low"
if "--effort" in sys.argv:
    i = sys.argv.index("--effort")
    EFFORT = sys.argv[i + 1]
    del sys.argv[i:i + 2]
assert EFFORT in ("low", "medium", "high"), "--effort must be low, medium or high"

STOP_CODES = {401: "invalid or deleted API key", 402: "no credit left on OpenRouter",
              403: "key limit reached (raise it in OpenRouter > Keys)",
              404: "no ZDR endpoint for this model (check provider list)"}

def llm(messages, mock=False, temperature=P.TEMPERATURE, retries=4):
    if mock:
        return P.mock_reply(messages)
    import requests
    key = os.environ.get("OPENROUTER_API_KEY")
    if not key:
        raise SystemExit("Set OPENROUTER_API_KEY first (export OPENROUTER_API_KEY=...).")
    body = {"model": P.MODEL, "messages": messages, "temperature": temperature,
            "reasoning": {"effort": EFFORT, "exclude": True},
            "usage": {"include": True}, "provider": {"zdr": True}}
    for a in range(retries):
        try:
            r = requests.post(P.API_URL, headers={"Authorization": f"Bearer {key}"}, json=body, timeout=180)
        except Exception as e:
            print(f"   network error ({str(e)[:120]}); retry {a+1}/{retries}")
            time.sleep(5 * (a + 1)); continue
        if r.status_code in STOP_CODES:
            raise SystemExit(f"\nSTOPPED: HTTP {r.status_code} = {STOP_CODES[r.status_code]}.\n"
                             f"Details: {r.text[:300]}\nFix it, then repeat the same command to resume.")
        if r.status_code != 200:
            print(f"   API error HTTP {r.status_code} ({r.text[:120]}); retry {a+1}/{retries}")
            time.sleep(10 * (a + 1)); continue
        j = r.json()
        u = j.get("usage", {}) or {}
        P.COST["calls"] += 1
        P.COST["prompt_tokens"] += u.get("prompt_tokens", 0) or 0
        P.COST["completion_tokens"] += u.get("completion_tokens", 0) or 0
        P.COST["usd"] += float(u.get("cost", 0) or 0)
        content = (j.get("choices") or [{}])[0].get("message", {}).get("content")
        if content:                                   # reasoning models can return empty content
            return content
        print(f"   empty answer from model; retry {a+1}/{retries}")
        time.sleep(3)
    return "ERROR"

SOLVE_START = "Solve this maths word problem"
UNPARSED = []

def clean_solve(t):
    """Normalise only the final-answer line of a blind-solve reply (format fix, not content)."""
    t = re.sub(r"\\boxed\{([^{}]*)\}", r"\1", t)
    t = t.replace("**", "").replace("\\(", "").replace("\\)", "").replace("\\[", "").replace("\\]", "")
    t = re.sub(r"(?im)^[#>\s-]*final\s+answer\s*[:：=]?\s*", "FINAL ANSWER: ", t)
    t = re.sub(r"FINAL ANSWER:\s*\$+\s*", "FINAL ANSWER: ", t)
    return t

def llm_wrapped(messages, mock=False, temperature=P.TEMPERATURE, retries=4):
    out = llm(messages, mock, temperature, retries)
    if messages and messages[0]["content"].startswith(SOLVE_START) and out != "ERROR":
        out = clean_solve(out)
        if not re.search(r"FINAL ANSWER:\s*\$?(-?[\d,]*\.?\d+)", out):
            UNPARSED.append(out[-400:])
    return out

P.llm = llm_wrapped                                           # every stage of the frozen pipeline now uses this

if __name__ == "__main__":
    if "--run_id" not in sys.argv:
        label = sys.argv[sys.argv.index("--run_label") + 1] if "--run_label" in sys.argv else "missing"
        cond = sys.argv[sys.argv.index("--condition") + 1] if "--condition" in sys.argv else "neutral"
        rid = f"gptoss_v1.1_{label}_{cond}" + ("_mock" if "--mock" in sys.argv else "")
        sys.argv += ["--run_id", rid]
    print(f"Model {P.MODEL} | reasoning effort {EFFORT} | frozen pipeline {P.CODE_VERSION} | {GPTOSS_VERSION}")
    P.main()
    # add backbone details to the config written by the frozen main()
    rid = sys.argv[sys.argv.index("--run_id") + 1]
    cfg_path = P.HERE.parent / rid / "config.json"
    cfg = json.load(open(cfg_path)); cfg.update({"wrapper": GPTOSS_VERSION, "reasoning_effort": EFFORT})
    json.dump(cfg, open(cfg_path, "w"), indent=1)
    with open(P.HERE.parent / rid / "blind_unparsed.jsonl", "a", encoding="utf-8") as f:
        for u in UNPARSED:
            f.write(json.dumps({"tail": u}, ensure_ascii=False) + "\n")
    print(f"blind-solve replies still unreadable in this session: {len(UNPARSED)} (see blind_unparsed.jsonl)")

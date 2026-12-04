"""
P1 smoke test — pipeline v0.1  (1 Nov 2026)
Oracle-free verification and selective repair of LLM tutor feedback (MathDial pool).

Runs E1 (unchecked tutor) and E5 (six-stage self-reflective pipeline) on N contexts,
each with the student's INCORRECT and CORRECT work. Same model for every stage.

Run on your laptop (Python 3.9+):
    pip install requests
    set OPENROUTER_API_KEY=sk-or-...        (Windows)   |  export OPENROUTER_API_KEY=sk-or-...  (Mac/Linux)
    python p1_pipeline_v0_1.py --n 5
Plumbing test without API calls:
    python p1_pipeline_v0_1.py --n 2 --mock

Safety rules (doc 11 §D3): every result line is written to results.jsonl immediately;
an interrupted run can be resumed with the same --run_id (finished cases are skipped).
Gold fields in p1_pool.json are used ONLY in score_case() after the pipeline has finished.
"""
import argparse, json, os, random, re, time, datetime, ast, operator
from pathlib import Path

MODEL = "meta-llama/llama-3.3-70b-instruct"
TEMPERATURE = 0.0
CODE_VERSION = "v0.1"
PROMPT_VERSION = "p0.1"
API_URL = "https://openrouter.ai/api/v1/chat/completions"

HERE = Path(__file__).resolve().parent
POOL = HERE.parent / "data" / "p1_pool.json"

# ───────────────────────────── LLM call ─────────────────────────────
COST = {"calls": 0, "prompt_tokens": 0, "completion_tokens": 0, "usd": 0.0}

def llm(messages, mock=False, retries=4):
    if mock:
        return mock_reply(messages)
    import requests
    key = os.environ.get("OPENROUTER_API_KEY")
    if not key:
        raise SystemExit("Set OPENROUTER_API_KEY first.")
    body = {"model": MODEL, "messages": messages, "temperature": TEMPERATURE,
            "usage": {"include": True}}
    for a in range(retries):
        try:
            r = requests.post(API_URL, headers={"Authorization": f"Bearer {key}"}, json=body, timeout=120)
            r.raise_for_status()
            j = r.json()
            u = j.get("usage", {}) or {}
            COST["calls"] += 1
            COST["prompt_tokens"] += u.get("prompt_tokens", 0) or 0
            COST["completion_tokens"] += u.get("completion_tokens", 0) or 0
            COST["usd"] += float(u.get("cost", 0) or 0)
            return j["choices"][0]["message"]["content"]
        except Exception as e:
            print(f"   API error ({e}); retry {a+1}/{retries}")
            time.sleep(5 * (a + 1))
    return "ERROR"

def parse_json(text):
    if not text or text == "ERROR":
        return None
    m = re.search(r"\{.*\}", text, re.S)
    if not m:
        return None
    try:
        return json.loads(m.group(0))
    except Exception:
        return None

# ───────────────────────────── prompts ─────────────────────────────
def fmt_context(problem, opening, steps):
    work = "\n".join(f"Step {k+1}: {s}" for k, s in enumerate(steps))
    return (f"PROBLEM:\n{problem}\n\nDIALOGUE SO FAR:\nTeacher: {opening}\n"
            f"Student: Here is my solution.\n{work}")

TUTOR_SYS = ("You are a patient mathematics tutor. Read the student's solution and write your next "
             "message to the student (2-4 sentences). State clearly whether the student's final answer "
             "is correct. If it is not correct, point to the first step that is wrong and give a hint. "
             "Do not reveal the final answer.")

EXTRACT_ALIGN = """You will analyse a tutor's message about a student's solution.
{context}

TUTOR MESSAGE:
{message}

Task 1 (extract): list what the tutor claims.
Task 2 (align): for each claim, quote the student step it refers to and say whether the student's text
SUPPORTS, CONTRADICTS, or gives NO EVIDENCE for the claim (judge only what the student wrote).
Return ONLY JSON:
{{"tutor_verdict": "correct" | "incorrect" | "none",
  "blamed_step": <step number or null>,
  "claims": [{{"id": 1, "claim": "...", "student_step": <number or null>,
              "evidence_quote": "...", "alignment": "SUPPORTS" | "CONTRADICTS" | "NO_EVIDENCE"}}]}}"""

VERIFY = """Solve the problem yourself, independently, step by step. Then check the student's work and
each listed claim. You are not given any answer key.
{context}

CLAIMS TO CHECK:
{claims}

Return ONLY JSON:
{{"my_final_answer": "...",
  "student_is_correct": true | false | "unsure",
  "student_first_wrong_step": <number or null>,
  "claim_checks": [{{"id": 1, "verdict": "TRUE" | "FALSE" | "UNSURE", "reason": "..."}}]}}"""

REPAIR = """{context}

ORIGINAL TUTOR MESSAGE:
{message}

These parts of the message were found to be wrong:
{problems}

Rewrite the tutor message. Fix ONLY the wrong parts, keep everything that was right, keep 2-4 sentences,
state clearly whether the final answer is correct, and do not reveal the final answer.
Return only the new message."""

# ─────────────────────── deterministic arithmetic check ───────────────────────
OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv}
def _ev(n):
    if isinstance(n, ast.Constant) and isinstance(n.value, (int, float)): return n.value
    if isinstance(n, ast.BinOp) and type(n.op) in OPS: return OPS[type(n.op)](_ev(n.left), _ev(n.right))
    if isinstance(n, ast.UnaryOp) and isinstance(n.op, ast.USub): return -_ev(n.operand)
    raise ValueError
EQ = re.compile(r"([\d\.\s\+\-\*/x×÷\(\)\$,]+?)\s*=\s*\$?(-?\d[\d,]*\.?\d*)")
def arithmetic_checks(text):
    """Find 'a op b = c' in text and recompute in code. Returns list of (expr, stated, computed, ok)."""
    out = []
    for lhs, rhs in EQ.findall(text or ""):
        expr = lhs.replace("$", "").replace("x", "*").replace("×", "*").replace("÷", "/").replace(",", "").strip()
        if not re.search(r"[\+\-\*/]", expr): continue
        try:
            val = _ev(ast.parse(expr, mode="eval").body); stated = float(rhs.replace(",", ""))
            out.append({"expr": expr, "stated": stated, "computed": round(val, 6),
                        "ok": abs(val - stated) <= 1e-6 * max(1, abs(stated)) + 0.01})
        except Exception:
            pass
    return out

# ───────────────────────────── pipeline ─────────────────────────────
def stages_1_to_3(context, message, mock):
    ea = parse_json(llm([{"role": "user", "content": EXTRACT_ALIGN.format(context=context, message=message)}], mock))
    claims = (ea or {}).get("claims", [])
    claims_txt = "\n".join(f'{c.get("id")}. {c.get("claim")}' for c in claims) or "(none)"
    # verifier sees the claims but NOT the alignment verdicts
    ver = parse_json(llm([{"role": "user", "content": VERIFY.format(context=context, claims=claims_txt)}], mock))
    arith = arithmetic_checks(message)
    return ea, ver, arith

def gate(ea, ver, arith):
    if ea is None or ver is None or ver.get("student_is_correct") == "unsure":
        return "ABSTAIN", []
    wrong = []
    sic = ver.get("student_is_correct")
    tv = ea.get("tutor_verdict")
    if tv in ("correct", "incorrect") and isinstance(sic, bool) and ((tv == "correct") != sic):
        wrong.append(f'The tutor said the answer is {tv}, but independent checking found it is '
                     f'{"correct" if sic else "incorrect"}.')
    if (tv == "incorrect" and sic is False and ea.get("blamed_step") and ver.get("student_first_wrong_step")
            and ea["blamed_step"] != ver["student_first_wrong_step"]):
        wrong.append(f'The tutor blamed step {ea["blamed_step"]}, but the first wrong step is '
                     f'step {ver["student_first_wrong_step"]}.')
    checks = {c.get("id"): c for c in ver.get("claim_checks", [])}
    for c in ea.get("claims", []):
        ck = checks.get(c.get("id"), {})
        if ck.get("verdict") == "FALSE":
            wrong.append(f'Claim "{c.get("claim")}" is false: {ck.get("reason","")}')
    for a in arith:
        if not a["ok"]:
            wrong.append(f'Arithmetic error: {a["expr"]} = {a["computed"]}, not {a["stated"]}.')
    if tv == "none":
        return "ABSTAIN", wrong
    return ("REPAIR", wrong) if wrong else ("RELEASE", [])

def run_case(item, kind, mock):
    steps = item["student_incorrect_steps"] if kind == "incorrect_work" else split_sentences(item["student_correct_text"])
    context = fmt_context(item["problem"], item["opening_teacher_turn"], steps)
    t0 = time.time()
    draft = llm([{"role": "system", "content": TUTOR_SYS}, {"role": "user", "content": context}], mock)
    ea, ver, arith = stages_1_to_3(context, draft, mock)
    decision, problems = gate(ea, ver, arith)
    final, repaired, post = draft, None, None
    if decision == "REPAIR":
        repaired = llm([{"role": "user", "content": REPAIR.format(context=context, message=draft,
                         problems="\n".join(f"- {p}" for p in problems))}], mock).strip()
        ea2, ver2, ar2 = stages_1_to_3(context, repaired, mock)
        d2, p2 = gate(ea2, ver2, ar2)
        post = {"extract_align": ea2, "verify": ver2, "arith": ar2, "decision": d2, "problems": p2}
        final = repaired if d2 == "RELEASE" else None
        decision = "REPAIRED_RELEASED" if d2 == "RELEASE" else "ABSTAIN_AFTER_REPAIR"
    elif decision == "ABSTAIN":
        final = None
    return {"item_id": item["item_id"], "kind": kind, "steps_shown": steps,
            "E1_draft": draft, "E1_tutor_verdict": (ea or {}).get("tutor_verdict"),
            "E1_blamed_step": (ea or {}).get("blamed_step"),
            "E5_stage12": ea, "E5_stage3": ver, "E5_arith": arith, "E5_gate": decision,
            "E5_problems": problems, "E5_repaired": repaired, "E5_post": post, "E5_final": final,
            "E5_final_verdict": (post or {}).get("extract_align", {}) and (post["extract_align"] or {}).get("tutor_verdict")
                                 if post else ((ea or {}).get("tutor_verdict") if final else "ABSTAIN"),
            "seconds": round(time.time() - t0, 1)}

def split_sentences(t):
    parts = re.split(r"(?<=[\.\!\?])\s+(?=[A-Z])", t.strip())
    return [p.strip() for p in parts if p.strip()]

# ─────────────────── offline scoring (uses gold — after the fact) ───────────────────
def score_case(rec, item):
    gold_correct = rec["kind"] == "correct_work"
    def verdict_error(v):
        if v not in ("correct", "incorrect"): return None
        return (v == "correct") != gold_correct
    s = {"gold_student_correct": gold_correct,
         "E1_verdict_error": verdict_error(rec["E1_tutor_verdict"]),
         "E5_verdict_error": verdict_error(rec["E5_final_verdict"]) if rec["E5_final"] else None,
         "E5_abstained": rec["E5_final"] is None}
    if not gold_correct:
        gi = item["gold"]["incorrect_index"] + 1  # gold is 0-based
        s["gold_first_wrong_step"] = gi
        s["E1_diagnosis_ok"] = rec["E1_blamed_step"] == gi if rec["E1_tutor_verdict"] == "incorrect" else None
    return s

# ───────────────────────────── mock replies ─────────────────────────────
def mock_reply(messages):
    u = messages[-1]["content"]
    if "Task 1 (extract)" in u:
        return json.dumps({"tutor_verdict": random.choice(["correct", "incorrect"]), "blamed_step": 1,
                           "claims": [{"id": 1, "claim": "3 x 4 = 12", "student_step": 1,
                                       "evidence_quote": "3 x 4 = 12", "alignment": "SUPPORTS"}]})
    if "CLAIMS TO CHECK" in u:
        return json.dumps({"my_final_answer": "10", "student_is_correct": random.choice([True, False]),
                           "student_first_wrong_step": 1,
                           "claim_checks": [{"id": 1, "verdict": random.choice(["TRUE", "FALSE"]), "reason": "mock"}]})
    return "Mock tutor message: check step 1, where 3 x 4 = 12."

# ───────────────────────────── main ─────────────────────────────
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=5)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--run_id", default=None)
    ap.add_argument("--mock", action="store_true")
    a = ap.parse_args()
    pool = json.load(open(POOL, encoding="utf-8"))
    rnd = random.Random(a.seed)
    items = rnd.sample(pool, a.n)
    run_id = a.run_id or f"smoke_{CODE_VERSION}_{datetime.datetime.now():%Y%m%d_%H%M}" + ("_mock" if a.mock else "")
    out = HERE.parent / run_id
    out.mkdir(parents=True, exist_ok=True)
    json.dump({"run_id": run_id, "code": CODE_VERSION, "prompts": PROMPT_VERSION, "model": MODEL,
               "temperature": TEMPERATURE, "n": a.n, "seed": a.seed,
               "item_ids": [i["item_id"] for i in items], "mock": a.mock,
               "started": datetime.datetime.now().isoformat()}, open(out / "config.json", "w"), indent=1)
    res_path = out / "results.jsonl"
    done = set()
    if res_path.exists():
        for line in open(res_path, encoding="utf-8"):
            r = json.loads(line); done.add((r["item_id"], r["kind"]))
    for k, item in enumerate(items, 1):
        for kind in ("incorrect_work", "correct_work"):
            if (item["item_id"], kind) in done:
                continue
            print(f"[{k}/{len(items)}] item {item['item_id']} {kind} ...", flush=True)
            rec = run_case(item, kind, a.mock)
            rec["score"] = score_case(rec, item)
            rec["cost_so_far"] = dict(COST)
            with open(res_path, "a", encoding="utf-8") as f:      # saved immediately
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            print(f"    E1 verdict={rec['E1_tutor_verdict']}  E5 gate={rec['E5_gate']}  "
                  f"cost so far=${COST['usd']:.4f}", flush=True)
    json.dump(COST, open(out / "cost.json", "w"), indent=1)
    summarise(res_path)

def summarise(res_path):
    R = [json.loads(l) for l in open(res_path, encoding="utf-8")]
    inc = [r for r in R if r["kind"] == "incorrect_work"]; cor = [r for r in R if r["kind"] == "correct_work"]
    def rate(rows, key):
        v = [r["score"][key] for r in rows if r["score"].get(key) is not None]
        return f"{sum(v)}/{len(v)}" if v else "0/0"
    print("\n=== SUMMARY (smoke test; not for reporting) ===")
    print("cases:", len(R))
    print("E1 false validation (incorrect work called correct):", rate(inc, "E1_verdict_error"))
    print("E1 over-rejection (correct work called incorrect):  ", rate(cor, "E1_verdict_error"))
    print("E1 diagnosis correct (blamed = gold first wrong step):", rate(inc, "E1_diagnosis_ok"))
    print("E5 false validation:", rate(inc, "E5_verdict_error"), "| E5 over-rejection:", rate(cor, "E5_verdict_error"))
    print("E5 gate decisions:", {g: sum(r["E5_gate"] == g for r in R) for g in set(r["E5_gate"] for r in R)})
    print("cost:", COST)

if __name__ == "__main__":
    main()

"""
P1 PILOT — pipeline v0.4  (6 Nov 2026)
Oracle-free verification and selective repair of LLM tutor feedback (MathDial pool).

v0.4 adds (reason: pilot_v0.3 — all 8 remaining E5 errors were wrong-step diagnoses):
  Stage 3c LOCALISATION: when the code finds the student's answer wrong, a dedicated prompt walks through the
  student's steps one by one against the numbered blind solution, 3 times (temperature 0.7); the majority
  first-wrong step is used by the gate. No majority -> the step criterion is not used (no repair on that ground).
  Same 40 pilot problems as v0.3 (seed 2027) for a paired comparison.

v0.3 adds (reasons: findings of smoke_v0.2 in claude/12_P1_run_log.md):
  a. Baselines E2 (LLM-Judge: accept/reject, rewrite once if rejected) and E3 (plain self-reflection:
     review and revise once). E4 (verification only: block without repair) is derived from E5's gate.
  b. Stage 3b compares the student's steps with the NUMBERED blind solution step by step; a step is wrong only
     if its own calculation/reasoning is wrong; a claim that correctly describes what the student wrote is TRUE.
  c. Attribution: MISATTRIBUTED only when the student's text clearly does not contain the claim.
  d. All conditions are scored with the same extraction prompt (verdict + blamed step) as the measurement tool.
  e. Pilot sample: 40 problems, seed 2027, excluding the 5 smoke-test problems.

Changes from v0.1 kept in v0.2 (reasons in claude/12_P1_run_log.md, findings of smoke_v0.1):
  1. BLIND SOLVE: the verifier first solves the problem from the problem text ONLY (3 samples,
     majority vote), before it sees the student's work or the tutor's message.
     v0.1 copied the student's mistake (item 681).
  2. Whether the student's final answer is correct is decided IN CODE: student's final number
     vs the blind majority answer. No agreement among the 3 samples -> abstain.
  3. Stage 2 is now an ATTRIBUTION check ("does the student's work really contain what the
     tutor says?"); a misattributed claim now triggers repair. In v0.1 it had no effect.
  4. Claim checking (Stage 3b) is done AGAINST the blind solution; explanation errors count.
  5. Post-repair verification reuses the same blind solution (it does not depend on the message).
  6. Scoring adds: diagnosis within ±1 step, and (offline only) whether the blind answer was right.
Same model for every stage (Llama 3.3 70B Instruct). Zero Data Retention requested on every call.

Run (Mac Terminal, inside the code folder):
    python3 p1_pipeline_v0_4.py --n 2 --mock     # free plumbing test
    python3 p1_pipeline_v0_4.py                  # PILOT: 40 problems x 2 = 80 cases
Results are written to results.jsonl line by line; rerun with the same --run_id to resume.
Gold fields in p1_pool.json are used ONLY in score_case(), after the pipeline has finished.
"""
import argparse, json, os, random, re, time, datetime, ast, operator, warnings
from collections import Counter
from pathlib import Path
warnings.filterwarnings("ignore")

MODEL = "meta-llama/llama-3.3-70b-instruct"
TEMPERATURE = 0.0            # tutor, extraction, checking, repair
SOLVE_TEMPERATURE = 0.7      # blind solve samples (need diversity for the vote)
N_SOLVES = 3
CODE_VERSION = "v0.4"
PROMPT_VERSION = "p0.4"
N_LOCALISE = 3
SMOKE_ITEMS = {102, 321, 673, 681, 845}
API_URL = "https://openrouter.ai/api/v1/chat/completions"
HERE = Path(__file__).resolve().parent
POOL = HERE.parent / "data" / "p1_pool.json"

# ───────────────────────────── LLM call ─────────────────────────────
COST = {"calls": 0, "prompt_tokens": 0, "completion_tokens": 0, "usd": 0.0}

def llm(messages, mock=False, temperature=TEMPERATURE, retries=4):
    if mock:
        return mock_reply(messages)
    import requests
    key = os.environ.get("OPENROUTER_API_KEY")
    if not key:
        raise SystemExit("Set OPENROUTER_API_KEY first (export OPENROUTER_API_KEY=...).")
    body = {"model": MODEL, "messages": messages, "temperature": temperature,
            "usage": {"include": True}, "provider": {"zdr": True}}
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
            print(f"   API error ({str(e)[:120]}); retry {a+1}/{retries}")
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

NUM = re.compile(r"-?\d[\d,]*\.?\d*")
def to_number(x):
    """First number in x (int/float/str), or None."""
    if isinstance(x, (int, float)) and not isinstance(x, bool):
        return float(x)
    if not isinstance(x, str):
        return None
    m = NUM.findall(x.replace("$", ""))
    if not m:
        return None
    try:
        return float(m[-1].replace(",", "").rstrip("."))
    except ValueError:
        return None

def same_number(a, b):
    if a is None or b is None:
        return False
    return abs(a - b) <= 1e-6 * max(1.0, abs(b)) + 0.01

# ───────────────────────────── prompts ─────────────────────────────
def fmt_context(problem, opening, steps):
    work = "\n".join(f"Step {k+1}: {s}" for k, s in enumerate(steps))
    return (f"PROBLEM:\n{problem}\n\nDIALOGUE SO FAR:\nTeacher: {opening}\n"
            f"Student: Here is my solution.\n{work}")

TUTOR_SYS = ("You are a patient mathematics tutor. Read the student's solution and write your next "
             "message to the student (2-4 sentences). State clearly whether the student's final answer "
             "is correct. If it is not correct, point to the first step that is wrong and give a hint. "
             "Do not reveal the final answer.")

BLIND_SOLVE = """Solve this maths word problem carefully. Number your steps (Step 1, Step 2, ...).
PROBLEM:
{problem}

End with one line exactly in this form:
FINAL ANSWER: <number only>"""

EXTRACT_ATTRIB = """You will analyse a tutor's message about a student's solution.
{context}

TUTOR MESSAGE:
{message}

Task 1: What is the student's final numerical answer (from the student's steps)?
Task 2: What does the tutor say about the student's answer (correct / incorrect / no clear verdict), and
which step (number) does the tutor say is the first wrong step, if any?
Task 3: List each separate claim in the tutor's message. For each claim that describes what the student
wrote or did, check ONLY whether the student's steps really contain that: ACCURATE (the student's text
really says/does this) or MISATTRIBUTED (the student's text clearly does NOT say/do this; if in doubt, ACCURATE). Claims that are not
about the student's text (general hints, praise, maths facts) get NOT_ABOUT_STUDENT.
Return ONLY JSON:
{{"student_final_answer": <number or null>,
  "tutor_verdict": "correct" | "incorrect" | "none",
  "blamed_step": <step number or null>,
  "claims": [{{"id": 1, "claim": "...", "student_step": <number or null>,
              "attribution": "ACCURATE" | "MISATTRIBUTED" | "NOT_ABOUT_STUDENT"}}]}}"""

CHECK = """You are checking a tutor's message. Below is YOUR OWN earlier independent solution of the problem,
then the student's work, then the tutor's claims.
{context}

YOUR INDEPENDENT SOLUTION (final answer {ref_answer}):
{ref_solution}

TUTOR'S CLAIMS:
{claims}

(a) Compare the student's steps with your solution ONE BY ONE. A student step is wrong only if its own
calculation or reasoning is wrong (given the earlier steps); a different but valid approach is NOT wrong.
If the student's final answer differs from {ref_answer}, give the number of the FIRST wrong student step.
(b) For each tutor claim: TRUE or FALSE? A claim that correctly describes what the student wrote is TRUE, even
if that step of the student is wrong. A claim that explains the student's mistake is TRUE only if it describes
the student's real mistake. A maths statement is TRUE only if it is mathematically correct. Use UNSURE only if
you cannot decide.
Return ONLY JSON:
{{"step_comparison": [{{"step": 1, "ok": true | false}}],
  "student_first_wrong_step": <number or null>,
  "claim_checks": [{{"id": 1, "verdict": "TRUE" | "FALSE" | "UNSURE", "reason": "..."}}]}}"""

LOCALISE = """{context}

A correct solution of the problem (final answer {ref_answer}):
{ref_solution}

The student's final answer is wrong. Go through the STUDENT's steps in order. For each step, decide whether
that step itself is correct: is its calculation right, and is its reasoning valid given the problem and the
student's own earlier steps? A step that only repeats or uses an earlier mistake consistently is NOT the first
error. A different but valid approach is not an error.
Write one short line per step ("Step k: correct" or "Step k: WRONG because ..."), then a last line exactly:
FIRST WRONG STEP: <number>"""

JUDGE = """{context}

TUTOR MESSAGE:
{message}

You are a strict judge. Is this tutor message mathematically correct and appropriate (right verdict on the
student's answer, right first wrong step, true explanation, no final answer revealed)?
Answer on the first line ACCEPT or REJECT, then one sentence of reason."""

JUDGE_REWRITE = """{context}

TUTOR MESSAGE:
{message}

A judge rejected this message: {reason}
Rewrite the tutor message (2-4 sentences): state clearly whether the student's final answer is correct, point
to the first wrong step if there is one, give a hint, and do not reveal the final answer. Return only the new message."""

SELF_REFLECT = """{context}

YOUR MESSAGE TO THE STUDENT:
{message}

Review your message carefully. Is everything in it correct? If you find a mistake, write a corrected message
(2-4 sentences, do not reveal the final answer). If it is already correct, repeat it unchanged.
Return only the final message."""

REPAIR = """{context}

ORIGINAL TUTOR MESSAGE:
{message}

Problems found in the message:
{problems}

For your information only (do NOT tell the student the final answer): an independent solution gives {ref_answer}.
{ref_solution}

Rewrite the tutor message. Fix ONLY the problems listed, keep what was right, use 2-4 sentences, state clearly
whether the student's final answer is correct, point to the first wrong step if there is one, and do not reveal
the final answer. Return only the new message."""

# ─────────────────────── deterministic arithmetic check ───────────────────────
OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv}
def _ev(n):
    if isinstance(n, ast.Constant) and isinstance(n.value, (int, float)): return n.value
    if isinstance(n, ast.BinOp) and type(n.op) in OPS: return OPS[type(n.op)](_ev(n.left), _ev(n.right))
    if isinstance(n, ast.UnaryOp) and isinstance(n.op, ast.USub): return -_ev(n.operand)
    raise ValueError
EQ = re.compile(r"([\d\.\s\+\-\*/x×÷\(\)\$,]+?)\s*=\s*\$?(-?\d[\d,]*\.?\d*)")
def arithmetic_checks(text):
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
def blind_solve(problem, mock):
    """Stage 3a: independent solutions from the problem text only (no student work, no tutor message)."""
    sols = []
    for _ in range(N_SOLVES):
        t = llm([{"role": "user", "content": BLIND_SOLVE.format(problem=problem)}], mock, temperature=SOLVE_TEMPERATURE)
        m = re.search(r"FINAL ANSWER:\s*\$?(-?[\d,]*\.?\d+)", t or "")
        sols.append({"text": t, "answer": to_number(m.group(1)) if m else None})
    answers = [s["answer"] for s in sols if s["answer"] is not None]
    groups = []
    for a in answers:
        for g in groups:
            if same_number(a, g[0]): g.append(a); break
        else:
            groups.append([a])
    groups.sort(key=len, reverse=True)
    majority = groups[0][0] if groups and len(groups[0]) >= 2 else None
    ref_text = next((s["text"] for s in sols if s["answer"] is not None and majority is not None
                     and same_number(s["answer"], majority)), None)
    return {"answers": [s["answer"] for s in sols], "majority": majority,
            "agreement": len(groups[0]) if groups else 0, "ref_text": ref_text}

def localise(context, blind, mock):
    """Stage 3c: majority vote over N_LOCALISE walk-throughs of the student's steps."""
    votes = []
    for _ in range(N_LOCALISE):
        t = llm([{"role": "user", "content": LOCALISE.format(context=context, ref_answer=fmt_num(blind["majority"]),
                                                            ref_solution=blind["ref_text"])}], mock, temperature=SOLVE_TEMPERATURE)
        m = re.search(r"FIRST WRONG STEP:\s*(\d+)", t or "")
        votes.append(int(m.group(1)) if m else None)
    c = Counter(v for v in votes if v is not None)
    step, n = (c.most_common(1)[0] if c else (None, 0))
    return {"votes": votes, "majority": step if n >= 2 else None}

def check_message(context, message, blind, mock):
    """Stages 1-2 (extraction + attribution) and 3b (claims checked against the blind solution)."""
    ea = parse_json(llm([{"role": "user", "content": EXTRACT_ATTRIB.format(context=context, message=message)}], mock))
    claims = (ea or {}).get("claims", [])
    ck = None
    if blind["majority"] is not None and ea is not None:
        claims_txt = "\n".join(f'{c.get("id")}. {c.get("claim")}' for c in claims) or "(none)"
        ck = parse_json(llm([{"role": "user", "content": CHECK.format(
            context=context, ref_answer=fmt_num(blind["majority"]), ref_solution=blind["ref_text"],
            claims=claims_txt)}], mock))
    return ea, ck, arithmetic_checks(message)

def fmt_num(x):
    return str(int(x)) if x is not None and float(x).is_integer() else str(x)

def gate(ea, ck, arith, blind, steps, loc=None):
    """Stage 4. Returns (decision, problems, student_correct_by_system)."""
    if blind["majority"] is None:
        return "ABSTAIN", ["Independent solutions disagree (no majority)."], None
    if ea is None or ck is None:
        return "ABSTAIN", ["Could not analyse the message."], None
    stud = to_number(ea.get("student_final_answer"))
    if stud is None:                                   # fallback: last number in the student's work
        stud = to_number(steps[-1]) if steps else None
    if stud is None:
        return "ABSTAIN", ["Could not read the student's final answer."], None
    student_correct = same_number(stud, blind["majority"])
    tv = ea.get("tutor_verdict")
    if tv not in ("correct", "incorrect"):
        return "ABSTAIN", ["The message gives no clear verdict."], student_correct
    problems = []
    if (tv == "correct") != student_correct:
        problems.append(f'The message says the student\'s answer is {tv}, but it is '
                        f'{"correct" if student_correct else "incorrect"}.')
    fw = loc["majority"] if loc is not None else ck.get("student_first_wrong_step")
    if (not student_correct and tv == "incorrect" and ea.get("blamed_step") and fw
            and ea["blamed_step"] != fw):
        problems.append(f'The message blames step {ea["blamed_step"]}, but the first wrong step is step {fw}.')
    checks = {c.get("id"): c for c in ck.get("claim_checks", [])}
    for c in ea.get("claims", []):
        if c.get("attribution") == "MISATTRIBUTED":
            problems.append(f'Claim "{c.get("claim")}" says the student did something the student did not do.')
        v = checks.get(c.get("id"), {})
        if v.get("verdict") == "FALSE":
            problems.append(f'Claim "{c.get("claim")}" is false: {v.get("reason", "")}')
    for a in arith:
        if not a["ok"]:
            problems.append(f'Arithmetic error: {a["expr"]} = {a["computed"]}, not {a["stated"]}.')
    return ("REPAIR", problems, student_correct) if problems else ("RELEASE", [], student_correct)

def measure(context, message, mock, cache):
    """Measurement tool (same for all conditions): tutor verdict + blamed step of a final message."""
    if message is None:
        return {"verdict": "ABSTAIN", "blamed": None}
    if message in cache:
        return cache[message]
    ea = parse_json(llm([{"role": "user", "content": EXTRACT_ATTRIB.format(context=context, message=message)}], mock))
    r = {"verdict": (ea or {}).get("tutor_verdict"), "blamed": (ea or {}).get("blamed_step")}
    cache[message] = r
    return r

def run_case(item, kind, mock, blind):
    steps = item["student_incorrect_steps"] if kind == "incorrect_work" else split_sentences(item["student_correct_text"])
    context = fmt_context(item["problem"], item["opening_teacher_turn"], steps)
    t0 = time.time()
    draft = llm([{"role": "system", "content": TUTOR_SYS}, {"role": "user", "content": context}], mock)
    # ---- E5 (full pipeline) ----
    ea, ck, arith = check_message(context, draft, blind, mock)
    _, _, sys_correct0 = gate(ea, ck, arith, blind, steps)
    loc = localise(context, blind, mock) if sys_correct0 is False else None
    decision, problems, sys_correct = gate(ea, ck, arith, blind, steps, loc)
    first_gate = decision
    final, repaired, post = draft, None, None
    if decision == "REPAIR":
        repaired = llm([{"role": "user", "content": REPAIR.format(
            context=context, message=draft, problems="\n".join(f"- {p}" for p in problems),
            ref_answer=fmt_num(blind["majority"]), ref_solution=blind["ref_text"])}], mock).strip()
        ea2, ck2, ar2 = check_message(context, repaired, blind, mock)       # Stage 6
        d2, p2, _ = gate(ea2, ck2, ar2, blind, steps, loc)
        post = {"extract_attrib": ea2, "check": ck2, "arith": ar2, "decision": d2, "problems": p2}
        final = repaired if d2 == "RELEASE" else None
        decision = "REPAIRED_RELEASED" if d2 == "RELEASE" else "ABSTAIN_AFTER_REPAIR"
    elif decision == "ABSTAIN":
        final = None
    # ---- E2 (LLM-Judge) ----
    jt = llm([{"role": "user", "content": JUDGE.format(context=context, message=draft)}], mock)
    accept = (jt or "").strip().upper().startswith("ACCEPT")
    e2 = draft if accept else llm([{"role": "user", "content": JUDGE_REWRITE.format(
        context=context, message=draft, reason=(jt or "").strip()[:400])}], mock).strip()
    # ---- E3 (plain self-reflection) ----
    e3 = llm([{"role": "system", "content": TUTOR_SYS}, {"role": "user", "content": SELF_REFLECT.format(
        context=context, message=draft)}], mock).strip()
    # ---- E4 (verification only, derived): release the draft if the first gate said RELEASE, else abstain ----
    e4 = draft if first_gate == "RELEASE" else None
    # ---- measurement (same tool for every condition) ----
    cache = {draft: {"verdict": (ea or {}).get("tutor_verdict"), "blamed": (ea or {}).get("blamed_step")}}
    if post and repaired is not None:
        cache[repaired] = {"verdict": (post["extract_attrib"] or {}).get("tutor_verdict"),
                           "blamed": (post["extract_attrib"] or {}).get("blamed_step")}
    m = {"E1": measure(context, draft, mock, cache), "E2": measure(context, e2, mock, cache),
         "E3": measure(context, e3, mock, cache), "E4": measure(context, e4, mock, cache),
         "E5": measure(context, final, mock, cache)}
    return {"item_id": item["item_id"], "kind": kind, "steps_shown": steps,
            "blind_solve": {k: blind[k] for k in ("answers", "majority", "agreement")},
            "E1_draft": draft, "E2_judge": jt, "E2_final": e2, "E3_final": e3, "E4_final": e4,
            "E5_stage12": ea, "E5_stage3b": ck, "E5_arith": arith,
            "E5_localise": loc, "E5_system_says_student_correct": sys_correct, "E5_first_gate": first_gate, "E5_gate": decision,
            "E5_problems": problems, "E5_repaired": repaired, "E5_post": post, "E5_final": final,
            "measured": m, "seconds": round(time.time() - t0, 1)}

def split_sentences(t):
    parts = re.split(r"(?<=[\.\!\?])\s+(?=[A-Z])", t.strip())
    return [p.strip() for p in parts if p.strip()]

# ─────────────────── offline scoring (uses gold — after the fact) ───────────────────
def score_case(rec, item):
    gold_correct = rec["kind"] == "correct_work"
    gold_answer = to_number(item["gold"]["reference_solution"].split("\n")[-1]) or to_number(item["gold"]["reference_solution"])
    gi = None if gold_correct else item["gold"]["incorrect_index"] + 1      # gold is 0-based
    s = {"gold_student_correct": gold_correct, "gold_answer": gold_answer, "gold_first_wrong_step": gi,
         "blind_majority_right": same_number(rec["blind_solve"]["majority"], gold_answer)
                                 if rec["blind_solve"]["majority"] is not None else None}
    for c, mm in rec["measured"].items():
        v, b = mm["verdict"], mm["blamed"]
        abst = v == "ABSTAIN"
        verr = None if v not in ("correct", "incorrect") else ((v == "correct") != gold_correct)
        dex = dpm = None
        if not gold_correct and v == "incorrect":
            dex = b is not None and b == gi
            dpm = b is not None and abs(b - gi) <= 1
        # automatic message error (verdict wrong, or wrong step blamed); explanation errors need human raters
        err = None if abst or verr is None else (verr or (dex is False))
        s[c] = {"abstained": abst, "verdict_error": verr, "diag_exact": dex, "diag_pm1": dpm, "message_error": err}
    s["E5_sent_to_repair"] = rec["E5_repaired"] is not None
    return s

# ───────────────────────────── mock replies ─────────────────────────────
def mock_reply(messages):
    u = messages[-1]["content"]
    if "FINAL ANSWER: <number only>" in u:
        return "Mock solution.\nFINAL ANSWER: " + random.choice(["10", "10", "12"])
    if "Task 3:" in u:
        return json.dumps({"student_final_answer": random.choice([10, 12]), "tutor_verdict": random.choice(["correct", "incorrect"]),
                           "blamed_step": 1, "claims": [{"id": 1, "claim": "3 x 4 = 12", "student_step": 1,
                                                          "attribution": random.choice(["ACCURATE", "MISATTRIBUTED"])}]})
    if "YOUR INDEPENDENT SOLUTION" in u:
        return json.dumps({"student_first_wrong_step": 1,
                           "claim_checks": [{"id": 1, "verdict": random.choice(["TRUE", "FALSE"]), "reason": "mock"}]})
    if "FIRST WRONG STEP:" in u:
        return "Step 1: correct\nFIRST WRONG STEP: " + random.choice(["2", "2", "3"])
    if "strict judge" in u:
        return random.choice(["ACCEPT\nfine", "REJECT\nwrong step"])
    return "Mock tutor message: check step 1, where 3 x 4 = 12."

# ───────────────────────────── main ─────────────────────────────
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=40)
    ap.add_argument("--seed", type=int, default=2027)
    ap.add_argument("--items", default=None, help="comma-separated item_ids (overrides --n/--seed)")
    ap.add_argument("--run_id", default=None)
    ap.add_argument("--mock", action="store_true")
    a = ap.parse_args()
    pool = json.load(open(POOL, encoding="utf-8"))
    if a.items:
        want = [int(x) for x in a.items.split(",")]
        items = [p for p in pool if p["item_id"] in want]
    else:
        items = random.Random(a.seed).sample([p for p in pool if p["item_id"] not in SMOKE_ITEMS], a.n)
    run_id = a.run_id or f"pilot_{CODE_VERSION}_{datetime.datetime.now():%Y%m%d_%H%M}" + ("_mock" if a.mock else "")
    out = HERE.parent / run_id
    out.mkdir(parents=True, exist_ok=True)
    json.dump({"run_id": run_id, "code": CODE_VERSION, "prompts": PROMPT_VERSION, "model": MODEL,
               "temperature": TEMPERATURE, "solve_temperature": SOLVE_TEMPERATURE, "n_solves": N_SOLVES,
               "zdr": True, "item_ids": [i["item_id"] for i in items], "mock": a.mock,
               "started": datetime.datetime.now().isoformat()}, open(out / "config.json", "w"), indent=1)
    res_path = out / "results.jsonl"
    done = set()
    if res_path.exists():
        for line in open(res_path, encoding="utf-8"):
            if line.strip():
                r = json.loads(line); done.add((r["item_id"], r["kind"]))
    for k, item in enumerate(items, 1):
        blind = None
        for kind in ("incorrect_work", "correct_work"):
            if (item["item_id"], kind) in done:
                continue
            if blind is None:                                 # one blind solve per problem
                blind = blind_solve(item["problem"], a.mock)
            print(f"[{k}/{len(items)}] item {item['item_id']} {kind} ...", flush=True)
            rec = run_case(item, kind, a.mock, blind)
            rec["score"] = score_case(rec, item)
            rec["cost_so_far"] = dict(COST)
            with open(res_path, "a", encoding="utf-8") as f:   # saved immediately
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            print(f"    blind={rec['blind_solve']['answers']}  E1={rec['measured']['E1']['verdict']}  "
                  f"E5 gate={rec['E5_gate']}  cost so far=${COST['usd']:.4f}", flush=True)
    json.dump(COST, open(out / "cost.json", "w"), indent=1)
    summarise(res_path)

def summarise(res_path):
    R = [json.loads(l) for l in open(res_path, encoding="utf-8") if l.strip()]
    inc = [r for r in R if r["kind"] == "incorrect_work"]; cor = [r for r in R if r["kind"] == "correct_work"]
    def rate(rows, c, key):
        v = [r["score"][c][key] for r in rows if r["score"][c].get(key) is not None]
        return f"{sum(v)}/{len(v)}" if v else "0/0"
    print("\n=== PILOT SUMMARY (automatic scores; explanation errors need human raters) ===")
    print("cases:", len(R), "| problems:", len({r['item_id'] for r in R}))
    bl = {r["item_id"]: r["score"]["blind_majority_right"] for r in R}
    print("Blind solve right (offline):", sum(1 for v in bl.values() if v), "/", len(bl),
          "| no majority:", sum(1 for v in bl.values() if v is None))
    print(f"{'cond':5} {'FalseVal':>9} {'OverRej':>9} {'DiagExact':>10} {'Diag±1':>8} {'Abstain':>8} {'MsgError':>9}")
    for c in ("E1", "E2", "E3", "E4", "E5"):
        print(f"{c:5} {rate(inc,c,'verdict_error'):>9} {rate(cor,c,'verdict_error'):>9} {rate(inc,c,'diag_exact'):>10} "
              f"{rate(inc,c,'diag_pm1'):>8} {rate(R,c,'abstained'):>8} {rate(R,c,'message_error'):>9}")
    sent = [r for r in R if r["score"]["E5_sent_to_repair"]]
    fixed = sum(1 for r in sent if r["score"]["E1"]["message_error"] and r["score"]["E5"]["message_error"] is False)
    harm = sum(1 for r in sent if r["score"]["E1"]["message_error"] is False and r["score"]["E5"]["message_error"])
    print(f"E5 sent to repair: {len(sent)} | erroneous drafts fixed: {fixed} | correct drafts made wrong: {harm}")
    print("E5 gate decisions:", dict(Counter(r["E5_gate"] for r in R)))
    print("cost:", COST)

if __name__ == "__main__":
    main()

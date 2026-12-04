"""
P1 EXACT ABLATIONS A1 and A2 — v1.1  (7 Nov 2026)

Runs the E5 pipeline with ONE stage removed, on exactly the same tutor drafts as full run 1
(read from full_v1.0_run1_neutral/results.jsonl), so the comparison with E5 is paired draft-for-draft.
The frozen pipeline file p1_pipeline_v1_0.py is imported and NOT changed.

  A1  no attribution check : Stage 2 labels are ignored by the gate (everything else as E5).
  A2  no independent verification : no blind solve (3a) and no claim/step check (3b); the gate can only use
      the attribution check and the arithmetic check; repair gets no reference solution.

Run (Mac Terminal, inside the code folder; key exported as usual):
    python3 p1_ablation_v1_1.py --ablation A1 --mock --n 2      # free plumbing test
    caffeinate -i python3 p1_ablation_v1_1.py --ablation A1     # exact A1 (500 cases)
    caffeinate -i python3 p1_ablation_v1_1.py --ablation A2     # exact A2 (500 cases)
Resume after a stop: repeat the same command (finished cases are skipped).
"""
import argparse, json, copy, datetime
from collections import Counter
from pathlib import Path
import p1_pipeline_v1_0 as P

ABL_VERSION = "v1.1-ablation"
HERE = Path(__file__).resolve().parent
RUN1 = HERE.parent / "full_v1.0_run1_neutral" / "results.jsonl"

REPAIR_NOREF = """{context}

ORIGINAL TUTOR MESSAGE:
{message}

Problems found in the message:
{problems}

Rewrite the tutor message. Fix ONLY the problems listed, keep what was right, use 2-4 sentences, state clearly
whether the student's final answer is correct, point to the first wrong step if there is one, and do not reveal
the final answer. Return only the new message."""

def extract_only(context, message, mock):
    ea = P.parse_json(P.llm([{"role": "user", "content": P.EXTRACT_ATTRIB.format(context=context, message=message)}], mock))
    return ea, P.arithmetic_checks(message)

def gate_A1(ea, ck, arith, blind, steps):
    ea2 = copy.deepcopy(ea)
    if ea2:
        for c in ea2.get("claims", []):
            if c.get("attribution") == "MISATTRIBUTED":
                c["attribution"] = "ACCURATE"          # attribution result ignored
    return P.gate(ea2, ck, arith, blind, steps)

def gate_A2(ea, arith):
    if ea is None:
        return "ABSTAIN", ["Could not analyse the message."], None
    if ea.get("tutor_verdict") not in ("correct", "incorrect"):
        return "ABSTAIN", ["The message gives no clear verdict."], None
    problems = [f'Claim "{c.get("claim")}" says the student did something the student did not do.'
                for c in ea.get("claims", []) if c.get("attribution") == "MISATTRIBUTED"]
    problems += [f'Arithmetic error: {a["expr"]} = {a["computed"]}, not {a["stated"]}.' for a in arith if not a["ok"]]
    return ("REPAIR", problems, None) if problems else ("RELEASE", [], None)

def run_case(item, prev, ablation, blind, mock):
    kind = prev["kind"]
    steps = prev["steps_shown"]
    context = P.fmt_context(item["problem"], item["opening_teacher_turn"], steps)
    draft = prev["E1_draft"]                                   # SAME draft as full run 1
    if ablation == "A1":
        ea, ck, arith = P.check_message(context, draft, blind, mock)
        decision, problems, _ = gate_A1(ea, ck, arith, blind, steps)
    else:
        ea, arith = extract_only(context, draft, mock)
        decision, problems, _ = gate_A2(ea, arith)
    first_gate, final, repaired, post = decision, draft, None, None
    if decision == "REPAIR":
        if ablation == "A1":
            prompt = P.REPAIR.format(context=context, message=draft, problems="\n".join(f"- {p}" for p in problems),
                                     ref_answer=P.fmt_num(blind["majority"]), ref_solution=blind["ref_text"])
        else:
            prompt = REPAIR_NOREF.format(context=context, message=draft, problems="\n".join(f"- {p}" for p in problems))
        repaired = P.llm([{"role": "user", "content": prompt}], mock).strip()
        if ablation == "A1":
            ea2, ck2, ar2 = P.check_message(context, repaired, blind, mock)
            d2, p2, _ = gate_A1(ea2, ck2, ar2, blind, steps)
        else:
            ea2, ar2 = extract_only(context, repaired, mock)
            d2, p2, _ = gate_A2(ea2, ar2)
        post = {"extract_attrib": ea2, "decision": d2, "problems": p2}
        final = repaired if d2 == "RELEASE" else None
        decision = "REPAIRED_RELEASED" if d2 == "RELEASE" else "ABSTAIN_AFTER_REPAIR"
    elif decision == "ABSTAIN":
        final = None
    if final is None:
        m = {"verdict": "ABSTAIN", "blamed": None}
    elif final == draft:
        m = dict(prev["measured"]["E1"])                      # same draft, same measurement as run 1
    else:
        ex = (post or {}).get("extract_attrib") or {}
        m = {"verdict": ex.get("tutor_verdict"), "blamed": ex.get("blamed_step")}
    return {"item_id": item["item_id"], "kind": kind, "ablation": ablation,
            "blind_solve": {k: blind[k] for k in ("answers", "majority", "agreement")} if blind else None,
            "draft": draft, "first_gate": first_gate, "gate": decision, "problems": problems,
            "repaired": repaired, "post": post, "final": final, "measured_ablated": m,
            "run1_E5_measured": prev["measured"]["E5"], "run1_E1_measured": prev["measured"]["E1"]}

def score(kind, gold_step, mm):
    v, b = mm["verdict"], mm["blamed"]
    if v == "ABSTAIN":
        return {"abst": True, "verr": None, "dex": None, "err": None}
    if v not in ("correct", "incorrect"):
        return {"abst": False, "verr": None, "dex": None, "err": None}
    gold_correct = kind == "correct_work"
    verr = (v == "correct") != gold_correct
    dex = (b is not None and b == gold_step) if (not gold_correct and v == "incorrect") else None
    return {"abst": False, "verr": verr, "dex": dex, "err": verr or (dex is False)}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ablation", choices=["A1", "A2"], required=True)
    ap.add_argument("--n", type=int, default=None, help="limit to first n problems (testing)")
    ap.add_argument("--mock", action="store_true")
    a = ap.parse_args()
    pool = {p["item_id"]: p for p in json.load(open(P.POOL, encoding="utf-8"))}
    prev = [json.loads(l) for l in open(RUN1, encoding="utf-8") if l.strip()]
    order = list(dict.fromkeys(r["item_id"] for r in prev))
    if a.n:
        order = order[:a.n]
    run_id = f"ablation_{a.ablation}_on_run1" + ("_mock" if a.mock else "")
    out = HERE.parent / run_id
    out.mkdir(parents=True, exist_ok=True)
    json.dump({"run_id": run_id, "code": ABL_VERSION, "frozen_pipeline": P.CODE_VERSION, "model": P.MODEL,
               "ablation": a.ablation, "drafts_from": str(RUN1.name), "n_problems": len(order), "mock": a.mock,
               "started": datetime.datetime.now().isoformat()}, open(out / "config.json", "w"), indent=1)
    res = out / "results.jsonl"
    done = set()
    if res.exists():
        done = {(json.loads(l)["item_id"], json.loads(l)["kind"]) for l in open(res, encoding="utf-8") if l.strip()}
    byk = {(r["item_id"], r["kind"]): r for r in prev}
    for k, iid in enumerate(order, 1):
        blind = None
        for kind in ("incorrect_work", "correct_work"):
            if (iid, kind) in done or (iid, kind) not in byk:
                continue
            if a.ablation == "A1" and blind is None:
                blind = P.blind_solve(pool[iid]["problem"], a.mock)
            print(f"[{k}/{len(order)}] item {iid} {kind} ({a.ablation}) ...", flush=True)
            rec = run_case(pool[iid], byk[(iid, kind)], a.ablation, blind, a.mock)
            gs = None if kind == "correct_work" else pool[iid]["gold"]["incorrect_index"] + 1
            rec["score_ablated"] = score(kind, gs, rec["measured_ablated"])
            rec["score_run1_E5"] = score(kind, gs, rec["run1_E5_measured"])
            rec["score_run1_E1"] = score(kind, gs, rec["run1_E1_measured"])
            rec["cost_so_far"] = dict(P.COST)
            with open(res, "a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            print(f"    gate={rec['gate']}  cost so far=${P.COST['usd']:.4f}", flush=True)
    json.dump(P.COST, open(out / "cost.json", "w"), indent=1)
    summarise(res, a.ablation)

def summarise(res, ablation):
    R = [json.loads(l) for l in open(res, encoding="utf-8") if l.strip()]
    def block(key):
        inc = [r for r in R if r["kind"] == "incorrect_work"]; cor = [r for r in R if r["kind"] == "correct_work"]
        def rate(rows, k):
            v = [r[key][k] for r in rows if r[key][k] is not None]
            return f"{sum(v)}/{len(v)}"
        n = len(R)
        return (rate(inc, "verr"), rate(cor, "verr"), rate(inc, "dex"),
                f"{sum(r[key]['abst'] for r in R)}/{n}", f"{sum(1 for r in R if r[key]['err'])}/{n}",
                f"{sum(1 for r in R if r[key]['err'] is False)}/{n}")
    print(f"\n=== EXACT ABLATION {ablation} vs E5 (same drafts as full run 1; automatic scores) ===")
    print(f"{'variant':10} {'FalseVal':>9} {'OverRej':>9} {'DiagEx':>8} {'Withheld':>9} {'ErrDeliv':>9} {'OkDeliv':>8}")
    for name, key in (("E1", "score_run1_E1"), ("E5", "score_run1_E5"), (ablation, "score_ablated")):
        print(f"{name:10} " + " ".join(f"{x:>9}" for x in block(key)))
    b = sum(1 for r in R if r["score_ablated"]["err"] and not r["score_run1_E5"]["err"])
    c = sum(1 for r in R if r["score_run1_E5"]["err"] and not r["score_ablated"]["err"])
    print(f"McNemar (erroneous delivered): {ablation}-only {b}, E5-only {c}")
    print("gate decisions:", dict(Counter(r["gate"] for r in R)))
    print("cost:", P.COST)

if __name__ == "__main__":
    main()

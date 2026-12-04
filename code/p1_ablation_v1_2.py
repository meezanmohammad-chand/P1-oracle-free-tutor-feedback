"""
P1 CONTROLLED ABLATION A1 (attribution) — v1.2  (18 Nov 2026)

Why: in v1.1, A1 re-ran the blind solve and the checks, so A1 differed from run-1 E5 in two things
(attribution handling AND fresh blind-solve/check outputs). Run 1 did not store the blind-solution text,
so its blind solve cannot be reused. v1.2 therefore runs, for every case, ONE blind solve and ONE set of
checks, and applies BOTH gates to exactly the same outputs:

  arm E5 : frozen gate  P.gate(...)            (unchanged)
  arm A1 : same gate, but MISATTRIBUTED labels are treated as ACCURATE (first gate and post-repair gate)

Everything else is shared and unchanged: tutor drafts (from full run 1), prompts, blind solve, claim/step
check, arithmetic check, repair prompt, post-repair check, scoring rules (imported from the frozen
p1_pipeline_v1_0.py, which is not modified). If both arms reach the same first-gate decision with the same
problem list, they share one repair and one post-repair check, so they can only differ where attribution
actually changes a decision. The v1.1 A1 results are kept unchanged as a secondary sensitivity analysis.

Run (Mac Terminal, in ~/P1_runs/code, key exported):
    python3 p1_ablation_v1_2.py --mock --n 2      # free plumbing test
    python3 p1_ablation_v1_2.py --n 5             # smoke (5 problems = 10 cases)
    caffeinate -i python3 p1_ablation_v1_2.py     # all 500 cases
Resume after a stop: repeat the same command (finished cases are skipped).
"""
import argparse, json, copy, datetime
from collections import Counter
from math import comb
from pathlib import Path
import p1_pipeline_v1_0 as P

ABL_VERSION = "v1.2-ablation-A1-controlled"
HERE = Path(__file__).resolve().parent
RUN1 = HERE.parent / "full_v1.0_run1_neutral" / "results.jsonl"

_orig_llm = P.llm
def _llm_stop(messages, mock=False, temperature=P.TEMPERATURE, retries=4):
    """Stop instead of recording API failures as abstentions."""
    if mock:
        return P.mock_reply(messages)
    out = _orig_llm(messages, mock, temperature, retries)
    if out == "ERROR":
        raise SystemExit("\nSTOPPED: the API failed 4 times (key limit, credit or network). "
                         "Fix it, then repeat the same command to resume.")
    return out
P.llm = _llm_stop

def gate_A1(ea, ck, arith, blind, steps):
    """Frozen gate with the attribution result ignored (the only difference from arm E5)."""
    ea2 = copy.deepcopy(ea)
    if ea2:
        for c in ea2.get("claims", []):
            if c.get("attribution") == "MISATTRIBUTED":
                c["attribution"] = "ACCURATE"
    return P.gate(ea2, ck, arith, blind, steps)

GATES = {"E5": P.gate, "A1": gate_A1}

def repair_and_recheck(context, draft, problems, blind, steps, mock, cache):
    """Stage 5 + Stage 6 checks, shared between arms when the problem list is identical."""
    key = tuple(problems)
    if key not in cache:
        prompt = P.REPAIR.format(context=context, message=draft, problems="\n".join(f"- {p}" for p in problems),
                                 ref_answer=P.fmt_num(blind["majority"]), ref_solution=blind["ref_text"])
        repaired = P.llm([{"role": "user", "content": prompt}], mock).strip()
        ea2, ck2, ar2 = P.check_message(context, repaired, blind, mock)
        cache[key] = (repaired, ea2, ck2, ar2)
    return cache[key]

def run_case(item, prev, blind, mock):
    steps = prev["steps_shown"]
    context = P.fmt_context(item["problem"], item["opening_teacher_turn"], steps)
    draft = prev["E1_draft"]                                       # same draft as full run 1
    ea, ck, arith = P.check_message(context, draft, blind, mock)   # ONE check, shared by both arms
    cache, arms = {}, {}
    for arm, g in GATES.items():
        decision, problems, _ = g(ea, ck, arith, blind, steps)
        first, repaired, post = decision, None, None
        if decision == "REPAIR":
            repaired, ea2, ck2, ar2 = repair_and_recheck(context, draft, problems, blind, steps, mock, cache)
            d2, p2, _ = g(ea2, ck2, ar2, blind, steps)              # each arm applies its own gate
            post = {"decision": d2, "problems": p2, "extract_attrib": ea2}
            decision = "REPAIRED_RELEASED" if d2 == "RELEASE" else "ABSTAIN_AFTER_REPAIR"
        final = draft if decision == "RELEASE" else (repaired if decision == "REPAIRED_RELEASED" else None)
        if final is None:
            m = {"verdict": "ABSTAIN", "blamed": None}
        elif final == draft:
            m = dict(prev["measured"]["E1"])                         # same draft, same measurement as run 1
        else:
            ex = post["extract_attrib"] or {}
            m = {"verdict": ex.get("tutor_verdict"), "blamed": ex.get("blamed_step")}
        arms[arm] = {"first_gate": first, "gate": decision, "problems": problems, "repaired": repaired,
                     "post": post, "final": final, "measured": m}
    return {"item_id": item["item_id"], "kind": prev["kind"], "code": ABL_VERSION,
            "blind_solve": {k: blind[k] for k in ("answers", "majority", "agreement", "ref_text")},
            "draft": draft, "stage12": ea, "stage3b": ck, "arith": arith, "arms": arms,
            "shared_repair": len(cache) == 1 and all(a["repaired"] for a in arms.values()),
            "run1_E5_measured": prev["measured"]["E5"], "run1_E1_measured": prev["measured"]["E1"]}

def score(kind, gold_step, mm):                                      # identical rule to v1.1 / frozen scoring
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
    ap.add_argument("--n", type=int, default=None, help="first n problems only (testing)")
    ap.add_argument("--mock", action="store_true")
    a = ap.parse_args()
    pool = {p["item_id"]: p for p in json.load(open(P.POOL, encoding="utf-8"))}
    prev = [json.loads(l) for l in open(RUN1, encoding="utf-8") if l.strip()]
    order = list(dict.fromkeys(r["item_id"] for r in prev))
    if a.n:
        order = order[:a.n]
    run_id = "ablation_A1ctrl_on_run1" + ("_mock" if a.mock else "")
    out = HERE.parent / run_id
    out.mkdir(parents=True, exist_ok=True)
    json.dump({"run_id": run_id, "code": ABL_VERSION, "frozen_pipeline": P.CODE_VERSION, "model": P.MODEL,
               "temperature": P.TEMPERATURE, "solve_temperature": P.SOLVE_TEMPERATURE, "n_solves": P.N_SOLVES,
               "zdr_requested": True, "drafts_from": RUN1.name, "n_problems": len(order), "mock": a.mock,
               "started": datetime.datetime.now().isoformat()}, open(out / "config.json", "w"), indent=1)
    res = out / "results.jsonl"
    done = set()
    if res.exists():
        done = {(json.loads(l)["item_id"], json.loads(l)["kind"]) for l in open(res, encoding="utf-8") if l.strip()}
    byk = {(r["item_id"], r["kind"]): r for r in prev}
    for k, iid in enumerate(order, 1):
        todo = [kd for kd in ("incorrect_work", "correct_work") if (iid, kd) in byk and (iid, kd) not in done]
        if not todo:
            continue
        blind = P.blind_solve(pool[iid]["problem"], a.mock)         # ONE blind solve per problem, both arms
        for kind in todo:
            print(f"[{k}/{len(order)}] item {iid} {kind} ...", flush=True)
            rec = run_case(pool[iid], byk[(iid, kind)], blind, a.mock)
            gs = None if kind == "correct_work" else pool[iid]["gold"]["incorrect_index"] + 1
            for arm in GATES:
                rec["arms"][arm]["score"] = score(kind, gs, rec["arms"][arm]["measured"])
            rec["blind_majority_right"] = P.same_number(blind["majority"], byk[(iid, kind)]["score"]["gold_answer"]) \
                if blind["majority"] is not None else None
            rec["cost_so_far"] = dict(P.COST)
            with open(res, "a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            print(f"    E5={rec['arms']['E5']['gate']}  A1={rec['arms']['A1']['gate']}  "
                  f"cost so far=${P.COST['usd']:.4f}", flush=True)
    json.dump(P.COST, open(out / "cost.json", "w"), indent=1)
    summarise(res)

def exact_p(b, c):
    n = b + c
    return 1.0 if n == 0 else min(1.0, 2 * sum(comb(n, i) for i in range(min(b, c) + 1)) / 2 ** n)

def summarise(res):
    R = [json.loads(l) for l in open(res, encoding="utf-8") if l.strip()]
    inc = [r for r in R if r["kind"] == "incorrect_work"]; cor = [r for r in R if r["kind"] == "correct_work"]
    def rate(rows, arm, k):
        v = [r["arms"][arm]["score"][k] for r in rows if r["arms"][arm]["score"][k] is not None]
        return f"{sum(v)}/{len(v)}"
    n = len(R)
    print(f"\n=== CONTROLLED A1 vs E5 (same drafts, same blind solve, same checks; automatic scores) ===")
    print(f"cases: {n}")
    print(f"{'arm':4} {'FalseVal':>9} {'OverRej':>9} {'DiagEx':>8} {'Withheld':>9} {'ErrDeliv':>9} {'OkDeliv':>8}")
    for arm in GATES:
        s = lambda r: r["arms"][arm]["score"]
        print(f"{arm:4} {rate(inc, arm, 'verr'):>9} {rate(cor, arm, 'verr'):>9} {rate(inc, arm, 'dex'):>8} "
              f"{sum(s(r)['abst'] for r in R):>5}/{n} {sum(1 for r in R if s(r)['err']):>5}/{n} "
              f"{sum(1 for r in R if s(r)['err'] is False):>4}/{n}")
    e = lambda r, arm: r["arms"][arm]["score"]["err"]
    b = sum(1 for r in R if e(r, "A1") and not e(r, "E5")); c = sum(1 for r in R if e(r, "E5") and not e(r, "A1"))
    both = [r for r in R if e(r, "A1") is not None and e(r, "E5") is not None]
    b2 = sum(1 for r in both if e(r, "A1") and not e(r, "E5")); c2 = sum(1 for r in both if e(r, "E5") and not e(r, "A1"))
    print(f"PRIMARY  McNemar, all cases (withheld = no erroneous delivery): A1-only {b}, E5-only {c}, exact p = {exact_p(b, c):.4f}")
    print(f"SECONDARY McNemar, cases delivered by both ({len(both)}): A1-only {b2}, E5-only {c2}, exact p = {exact_p(b2, c2):.4f}")
    print("first-gate decisions that differ between arms:",
          sum(1 for r in R if r["arms"]["E5"]["first_gate"] != r["arms"]["A1"]["first_gate"]
              or r["arms"]["E5"]["problems"] != r["arms"]["A1"]["problems"]))
    print("E5 gates:", dict(Counter(r["arms"]["E5"]["gate"] for r in R)))
    print("A1 gates:", dict(Counter(r["arms"]["A1"]["gate"] for r in R)))
    print("cost:", P.COST)

if __name__ == "__main__":
    main()

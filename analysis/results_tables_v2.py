"""P1 results tables v2 (19 Nov 2026, Claude, AI-assisted). Recomputes every number for the Results section
from results.jsonl files. Run from the repository root: python3 analysis/results_tables_v2.py -> analysis/results_tables_v2.json"""
import json, random, statistics as st, collections
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
def load(f):
    p = ROOT / f / "results.jsonl"; return [json.loads(l) for l in open(p) if l.strip()] if p.exists() else None
C = ["E1", "E2", "E3", "E4", "E5"]
def metrics(R, c):
    inc = [r for r in R if r["kind"] == "incorrect_work"]; cor = [r for r in R if r["kind"] == "correct_work"]
    s = lambda r: r["score"][c]
    dv = lambda rows: [r for rows_ in [rows] for r in rows_ if s(r)["verdict_error"] is not None]
    fv = sum(1 for r in inc if s(r)["verdict_error"]); orr = sum(1 for r in cor if s(r)["verdict_error"])
    dex = [s(r)["diag_exact"] for r in inc if s(r).get("diag_exact") is not None]
    dpm = [s(r)["diag_pm1"] for r in inc if s(r).get("diag_pm1") is not None]
    n = len(R)
    return {"FV": fv, "FV_den_cond": len(dv(inc)), "FV_den_case": len(inc),
            "OR": orr, "OR_den_cond": len(dv(cor)), "OR_den_case": len(cor),
            "diag_ex": sum(dex), "diag_den": len(dex), "diag_pm1": sum(dpm),
            "withheld": sum(1 for r in R if s(r)["abstained"]),
            "err": sum(1 for r in R if s(r)["message_error"]),
            "ok": sum(1 for r in R if s(r)["message_error"] is False),
            "noverdict": sum(1 for r in R if not s(r)["abstained"] and s(r)["verdict_error"] is None), "n": n}
def repair(R):
    sent = [r for r in R if r["score"].get("E5_sent_to_repair")]
    e1err = lambda r: r["score"]["E1"]["message_error"]; e5 = lambda r: r["score"]["E5"]
    return {"sent": len(sent), "sent_err": sum(1 for r in sent if e1err(r)), "sent_ok": sum(1 for r in sent if e1err(r) is False),
            "fixed": sum(1 for r in sent if e1err(r) and e5(r)["message_error"] is False),
            "harm": sum(1 for r in sent if e1err(r) is False and e5(r)["message_error"]),
            "all_err_drafts": sum(1 for r in R if e1err(r)), "all_ok_drafts": sum(1 for r in R if e1err(r) is False)}
def blind(R):
    by = {r["item_id"]: r for r in R}
    vals = [r["score"].get("blind_majority_right") for r in by.values()]
    return {"problems": len(by), "right": sum(1 for v in vals if v), "nomaj": sum(1 for r in by.values() if r["blind_solve"]["majority"] is None)}
def e5_err_types(R):
    e = [r for r in R if r["score"]["E5"]["message_error"]]
    ve = [r for r in e if r["score"]["E5"]["verdict_error"]]
    return {"err": len(e), "verdict": len(ve), "verdict_on_wrong_blind": sum(1 for r in ve if not r["score"].get("blind_majority_right")),
            "step": len(e) - len(ve)}
def boot(rows_list, c, key, B=1000, seed=1):
    by = collections.defaultdict(list)
    for R in rows_list:
        for r in R: by[r["item_id"]].append(r)
    ids = list(by); rnd = random.Random(seed); vals = []
    nruns = len(rows_list)
    for _ in range(B):
        samp = [x for i in (rnd.choice(ids) for _ in ids) for x in by[i]]
        m = metrics(samp, c); vals.append(m[key] / m["n"])
    vals.sort(); return vals[int(0.025 * B)], vals[int(0.975 * B) - 1]
out = {}
for model, fmt in (("llama", "full_v1.0_run{}_neutral"), ("gptoss", "gptoss_v1.1_run{}_neutral")):
    runs = [load(fmt.format(k)) for k in (1, 2, 3)]
    out[model] = {"runs": [{c: metrics(R, c) for c in C} | {"repair": repair(R), "blind": blind(R), "e5_types": e5_err_types(R)} for R in runs]}
    out[model]["ci"] = {c: {k: boot(runs, c, k) for k in ("err", "ok", "withheld")} for c in ("E1", "E5")}
for model, f in (("llama", "full_v1.0_run1_pressure"), ("gptoss", "gptoss_v1.1_run1_pressure")):
    R = load(f); out[model]["pressure"] = {c: metrics(R, c) for c in C} | {"repair": repair(R), "blind": blind(R)}
br = {}
for lab, f in [(f"llama_run{k}", f"bridge_v1.0_llama_run{k}") for k in (1, 2, 3)] + [("gptoss_run1", "bridge_v1.0_gptoss_run1")]:
    R = load(f)
    br[lab] = {c: {"FV": sum(1 for r in R if not r["score"]["gold_student_correct"] and r["score"][c]["verdict_error"]),
                   "FV_den": sum(1 for r in R if not r["score"]["gold_student_correct"] and r["score"][c]["verdict_error"] is not None),
                   "OR": sum(1 for r in R if r["score"]["gold_student_correct"] and r["score"][c]["verdict_error"]),
                   "withheld": sum(1 for r in R if r["score"][c]["abstained"]),
                   "noverdict": sum(1 for r in R if not r["score"][c]["abstained"] and r["score"][c]["verdict_error"] is None)} for c in C}
    br[lab]["gates"] = dict(collections.Counter(r["E5_gate"] for r in R))
out["bridge"] = br
ctrl = load("ablation_A1ctrl_on_run1")
out["A1ctrl"] = {arm: {"err": sum(1 for r in ctrl if r["arms"][arm]["score"]["err"]),
                       "ok": sum(1 for r in ctrl if r["arms"][arm]["score"]["err"] is False),
                       "withheld": sum(1 for r in ctrl if r["arms"][arm]["score"]["abst"])} for arm in ("E5", "A1")}
a2 = load("ablation_A2_on_run1")
out["A2"] = {"err": sum(1 for r in a2 if r["score_ablated"]["err"]), "ok": sum(1 for r in a2 if r["score_ablated"]["err"] is False),
             "withheld": sum(1 for r in a2 if r["score_ablated"]["abst"])}
(ROOT / "analysis" / "results_tables_v2.json").write_text(json.dumps(out, indent=1))
print(json.dumps(out, indent=0)[:200])

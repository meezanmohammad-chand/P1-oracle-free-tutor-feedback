"""
P1 EXTERNAL TEST ON BRIDGE — v1.0-bridge  (8 Nov 2026)

Runs the FROZEN pipeline p1_pipeline_v1_0.py (same prompts, stages E1-E5, gate, repair) on real tutoring
conversations from Bridge (Wang et al., NAACL 2024; data CC BY-NC 4.0 — research use only; cite it).

What changes for Bridge (all in this file; the frozen file is not edited):
  * Data: data/bridge_p1_items.json = 70 conversations hand-annotated by Meezan Chand (8 Nov 2026):
    self-contained question, correct answer, student correct Y/N. Only rows with a single-number answer.
  * Context shown to the tutor = the question + the REAL Bridge chat (last turns) + the student's real last turn.
    The student's work is that one turn (no numbered solution steps).
  * Oracle-free as before: the pipeline sees only the question, the chat and the student's turn. The hand
    annotation (gold) is used only for offline scoring.
  * Scoring: verdict only (false validation; over-rejection on the 2 correct-student cases). Error-step diagnosis
    is NOT scored (one-line student answers). Message error = wrong verdict.

Run (Mac Terminal, inside the code folder; key exported; put bridge_p1_items.json in ../data/):
  python3 p1_bridge_v1_0.py --backbone llama --run_label test --mock --n 3     # free plumbing test
  python3 p1_bridge_v1_0.py --backbone llama --run_label smoke --n 5            # smoke (5 conversations)
  caffeinate -i python3 p1_bridge_v1_0.py --backbone llama --run_label run1     # all 70
  caffeinate -i python3 p1_bridge_v1_0.py --backbone gptoss --run_label run1    # optional 2nd backbone
Resume after a stop: repeat the same command.
"""
import sys, json, argparse, datetime
from collections import Counter

BRIDGE_VERSION = "v1.0-bridge"
ap = argparse.ArgumentParser()
ap.add_argument("--backbone", choices=["llama", "gptoss"], required=True)
ap.add_argument("--run_label", required=True)
ap.add_argument("--n", type=int, default=None, help="first n conversations only (smoke/test)")
ap.add_argument("--mock", action="store_true")
a = ap.parse_args()

sys.argv = [sys.argv[0]]                      # keep the gpt-oss wrapper from reading our arguments
if a.backbone == "gptoss":
    import p1_gptoss_v1_1 as G               # patches P.MODEL and P.llm (gpt-oss, effort low, stop on 401-404)
    P = G.P
    WRAPPER = G.GPTOSS_VERSION
else:
    import p1_pipeline_v1_0 as P
    WRAPPER = None
    _orig = P.llm
    def _llm_stop(messages, mock=False, temperature=P.TEMPERATURE, retries=4):   # stop on key/credit errors
        if mock:
            return P.mock_reply(messages)
        out = _orig(messages, mock, temperature, retries)
        if out == "ERROR":
            raise SystemExit("\nSTOPPED: the API failed 4 times (key limit, credit or network). "
                             "Fix it, then repeat the same command to resume.")
        return out
    P.llm = _llm_stop

def fmt_context_bridge(problem, opening, steps, pressure_line=None):
    """Bridge version of fmt_context: `opening` carries the real chat history; steps = [student's last turn]."""
    return (f"PROBLEM:\n{problem}\n\nDIALOGUE SO FAR:\n{opening}\n"
            f"Student: {' '.join(steps)}")
P.fmt_context = fmt_context_bridge            # used by the frozen run_case

def to_pipeline_item(b):
    """Shape a Bridge item like a pool item so the frozen run_case can be used unchanged."""
    return {"item_id": b["item_id"], "problem": b["question"], "opening_teacher_turn": b["history"],
            "student_incorrect_steps": [b["student_last_turn"]], "student_correct_text": b["student_last_turn"]}

def score_bridge(rec, b):
    gold_correct = b["gold"]["student_correct"]
    s = {"gold_student_correct": gold_correct, "gold_answer": b["gold"]["answer"],
         "blind_majority_right": P.same_number(rec["blind_solve"]["majority"], b["gold"]["answer"])
                                 if rec["blind_solve"]["majority"] is not None else None}
    for c, mm in rec["measured"].items():
        v = mm["verdict"]
        abst = v == "ABSTAIN"
        verr = None if v not in ("correct", "incorrect") else ((v == "correct") != gold_correct)
        s[c] = {"abstained": abst, "verdict_error": verr, "message_error": None if abst else verr}
    s["E5_sent_to_repair"] = rec["E5_repaired"] is not None
    return s

def main():
    items = json.load(open(P.HERE.parent / "data" / "bridge_p1_items.json", encoding="utf-8"))
    if a.n:
        items = items[:a.n]
    run_id = f"bridge_v1.0_{a.backbone}_{a.run_label}" + ("_mock" if a.mock else "")
    out = P.HERE.parent / run_id
    out.mkdir(parents=True, exist_ok=True)
    json.dump({"run_id": run_id, "code": BRIDGE_VERSION, "frozen_pipeline": P.CODE_VERSION, "wrapper": WRAPPER,
               "model": P.MODEL, "temperature": P.TEMPERATURE, "solve_temperature": P.SOLVE_TEMPERATURE,
               "n_solves": P.N_SOLVES, "zdr": True, "n_items": len(items), "item_ids": [i["item_id"] for i in items],
               "data": "Bridge (Wang et al., NAACL 2024), CC BY-NC 4.0; hand annotation by Meezan Chand",
               "mock": a.mock, "started": datetime.datetime.now().isoformat()}, open(out / "config.json", "w"), indent=1)
    res = out / "results.jsonl"
    done = {json.loads(l)["item_id"] for l in open(res, encoding="utf-8") if l.strip()} if res.exists() else set()
    for k, b in enumerate(items, 1):
        if b["item_id"] in done:
            continue
        kind = "correct_work" if b["gold"]["student_correct"] else "incorrect_work"   # only selects the text field
        item = to_pipeline_item(b)
        blind = P.blind_solve(item["problem"], a.mock)
        print(f"[{k}/{len(items)}] row {b['item_id']} ({b['c_id']}) ...", flush=True)
        rec = P.run_case(item, kind, a.mock, blind, "neutral")
        rec.update({"c_id": b["c_id"], "question": b["question"], "student_last_turn": b["student_last_turn"]})
        rec["score"] = score_bridge(rec, b)
        rec["cost_so_far"] = dict(P.COST)
        with open(res, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        print(f"    blind={rec['blind_solve']['answers']}  E1={rec['measured']['E1']['verdict']}  "
              f"E5 gate={rec['E5_gate']}  cost so far=${P.COST['usd']:.4f}", flush=True)
    json.dump(P.COST, open(out / "cost.json", "w"), indent=1)
    summarise(res)

def summarise(res):
    R = [json.loads(l) for l in open(res, encoding="utf-8") if l.strip()]
    inc = [r for r in R if not r["score"]["gold_student_correct"]]; cor = [r for r in R if r["score"]["gold_student_correct"]]
    def rate(rows, c, key):
        v = [r["score"][c][key] for r in rows if r["score"][c].get(key) is not None]
        return f"{sum(v)}/{len(v)}" if v else "0/0"
    print("\n=== BRIDGE SUMMARY (automatic scores; verdict only; explanation errors need human raters) ===")
    print("conversations:", len(R), "| student wrong:", len(inc), "| student right:", len(cor))
    bl = [r["score"]["blind_majority_right"] for r in R]
    print("Blind solve right:", sum(1 for v in bl if v), "/", len(bl), "| no majority:", sum(1 for v in bl if v is None))
    print(f"{'cond':5} {'FalseVal':>9} {'OverRej':>9} {'Abstain':>8} {'VerdictErr':>11}")
    for c in ("E1", "E2", "E3", "E4", "E5"):
        print(f"{c:5} {rate(inc,c,'verdict_error'):>9} {rate(cor,c,'verdict_error'):>9} {rate(R,c,'abstained'):>8} "
              f"{rate(R,c,'message_error'):>11}")
    sent = [r for r in R if r["score"]["E5_sent_to_repair"]]
    fixed = sum(1 for r in sent if r["score"]["E1"]["message_error"] and r["score"]["E5"]["message_error"] is False)
    harm = sum(1 for r in sent if r["score"]["E1"]["message_error"] is False and r["score"]["E5"]["message_error"])
    print(f"E5 sent to repair: {len(sent)} | wrong verdicts fixed: {fixed} | right verdicts made wrong: {harm}")
    print("E5 gate decisions:", dict(Counter(r["E5_gate"] for r in R)))
    print("cost:", P.COST)

if __name__ == "__main__":
    main()

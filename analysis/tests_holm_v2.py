"""
P1 hypothesis tests with Holm correction — v2 (18 Nov 2026, Claude, AI-assisted)

Outcome for every test: "erroneous message delivered" per case (withheld = not erroneous; a delivered
message without a clear verdict is not erroneous, as in the frozen scoring). Paired McNemar test with
continuity correction, chi-square df = 1 (exact binomial when fewer than 25 discordant cases), run separately for every run.

PRIMARY (pre-specified, never Holm-adjusted): E5 vs E1, Llama 3.3 70B, each neutral run (3 replications).
SECONDARY families, Holm-adjusted WITHIN each family only:
  (a) Llama neutral, per run:        E5 vs E2, E3, E4          (3 tests per family)
  (b) gpt-oss neutral, per run:      E5 vs E1, E2, E3, E4      (4)
  (c) each pressure run (per model): E5 vs E1, E2, E3, E4      (4)
  (d) ablations (Llama run-1 drafts): E5 vs A1, A2, A3, A4, A5 (5)
  (e) Bridge, per run (per model):   E5 vs E1, E2, E3, E4      (4)
Raw and adjusted p-values are both kept; the family size m is recorded.
A1 in family (d): the controlled paired run (ablation_A1ctrl_on_run1) is used when present, with its own
re-executed E5 arm as reference; otherwise the v1.1 run is used and flagged as "sensitivity only".
Run:  python3 analysis/tests_holm_v2.py      (from the repository root)  -> analysis/tests_holm_v2.md
"""
import json, math
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

def load(folder):
    p = ROOT / folder / "results.jsonl"
    return [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()] if p.exists() else None

def err_cond(c):
    return lambda r: bool(r["score"][c]["message_error"])

def mcnemar(rows, ga, gb):
    """Continuity-corrected chi-square (df 1); exact binomial version when fewer than 25 discordant cases."""
    b = sum(1 for r in rows if ga(r) and not gb(r))
    c = sum(1 for r in rows if gb(r) and not ga(r))
    n = b + c
    chi = (abs(b - c) - 1) ** 2 / n if n else 0.0
    if n == 0:
        p = 1.0
    elif n < 25:
        p = min(1.0, 2 * sum(math.comb(n, i) for i in range(min(b, c) + 1)) / 2 ** n)
    else:
        p = math.erfc(math.sqrt(chi / 2))
    return b, c, chi, p

def holm(ps):
    m = len(ps); order = sorted(range(m), key=lambda i: ps[i]); adj = [0.0] * m; running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * ps[i]))
        adj[i] = running
    return adj

# ---- ablation getters (A3-A5 from run-1 logs, same rules as analyse.py) ----
def msg_err(kind, gold_step, verdict, blamed):
    if verdict not in ("correct", "incorrect"):
        return False
    gold_correct = kind == "correct_work"
    verr = (verdict == "correct") != gold_correct
    dex_wrong = (not gold_correct and verdict == "incorrect") and not (blamed is not None and blamed == gold_step)
    return verr or dex_wrong

def a4_err(r):
    if r["E5_repaired"] is not None:
        ea = (r["E5_post"] or {}).get("extract_attrib") or {}
        return msg_err(r["kind"], r["score"]["gold_first_wrong_step"], ea.get("tutor_verdict"), ea.get("blamed_step"))
    return err_cond("E5")(r)

def a5_err(r):
    if r["E5_gate"] == "ABSTAIN":
        return err_cond("E1")(r)
    if r["E5_gate"] == "ABSTAIN_AFTER_REPAIR":
        return a4_err(r)
    return err_cond("E5")(r)

families, primary = [], []

def add_family(name, label, rows, comps):
    if rows is None:
        families.append((name, label, None)); return
    tests = []
    for cname, ga, gb in comps:
        b, c, chi, p = mcnemar(rows, ga, gb)
        tests.append({"comp": cname, "b": b, "c": c, "chi": chi, "p": p})
    for t, a in zip(tests, holm([t["p"] for t in tests])):
        t["p_adj"] = a
    families.append((name, label, tests))

E5 = err_cond("E5")
# PRIMARY
for k in (1, 2, 3):
    R = load(f"full_v1.0_run{k}_neutral")
    if R:
        b, c, chi, p = mcnemar(R, err_cond("E1"), E5)
        primary.append({"run": f"Llama neutral run {k}", "b": b, "c": c, "chi": chi, "p": p})
# (a) Llama neutral baselines
for k in (1, 2, 3):
    add_family("a", f"Llama neutral run {k}", load(f"full_v1.0_run{k}_neutral"),
               [(f"E5 vs {x}", err_cond(x), E5) for x in ("E2", "E3", "E4")])
# (b) gpt-oss neutral
for k in (1, 2, 3):
    add_family("b", f"gpt-oss neutral run {k}", load(f"gptoss_v1.1_run{k}_neutral"),
               [(f"E5 vs {x}", err_cond(x), E5) for x in ("E1", "E2", "E3", "E4")])
# (c) pressure
for lab, f in (("Llama pressure run 1", "full_v1.0_run1_pressure"), ("gpt-oss pressure run 1", "gptoss_v1.1_run1_pressure")):
    add_family("c", lab, load(f), [(f"E5 vs {x}", err_cond(x), E5) for x in ("E1", "E2", "E3", "E4")])
# (d) ablations
run1 = load("full_v1.0_run1_neutral")
ctrl = load("ablation_A1ctrl_on_run1"); a1old = load("ablation_A1_on_run1"); a2 = load("ablation_A2_on_run1")
abl = []
if ctrl:
    t = mcnemar(ctrl, lambda r: bool(r["arms"]["A1"]["score"]["err"]), lambda r: bool(r["arms"]["E5"]["score"]["err"]))
    abl.append(("E5 vs A1 (controlled; in-experiment E5)", t))
elif a1old:
    t = mcnemar(a1old, lambda r: bool(r["score_ablated"]["err"]), lambda r: bool(r["score_run1_E5"]["err"]))
    abl.append(("E5 vs A1 (v1.1, SENSITIVITY ONLY - controlled run missing)", t))
if a2:
    abl.append(("E5 vs A2", mcnemar(a2, lambda r: bool(r["score_ablated"]["err"]), lambda r: bool(r["score_run1_E5"]["err"]))))
if run1:
    abl.append(("E5 vs A3 (= E4)", mcnemar(run1, err_cond("E4"), E5)))
    abl.append(("E5 vs A4", mcnemar(run1, a4_err, E5)))
    abl.append(("E5 vs A5", mcnemar(run1, a5_err, E5)))
if abl:
    tests = [{"comp": n, "b": t[0], "c": t[1], "chi": t[2], "p": t[3]} for n, t in abl]
    for t, a in zip(tests, holm([t["p"] for t in tests])):
        t["p_adj"] = a
    families.append(("d", "Ablations on Llama run-1 drafts", tests))
# (e) Bridge
for lab, f in [(f"Bridge Llama run {k}", f"bridge_v1.0_llama_run{k}") for k in (1, 2, 3)] + [("Bridge gpt-oss run 1", "bridge_v1.0_gptoss_run1")]:
    add_family("e", lab, load(f), [(f"E5 vs {x}", err_cond(x), E5) for x in ("E1", "E2", "E3", "E4")])

sensitivity = []
if ctrl and a1old:
    t = mcnemar(a1old, lambda r: bool(r["score_ablated"]["err"]), lambda r: bool(r["score_run1_E5"]["err"]))
    sensitivity.append(("E5 (run 1) vs A1 v1.1 (own blind solve)", t))

def fp(p):
    return "<0.001" if p < 0.001 else f"{p:.3f}"

out = ["# P1 hypothesis tests with Holm correction (v2)", "",
       "Outcome: erroneous message delivered (withheld = not erroneous). McNemar per run: continuity-corrected chi2, or exact binomial when fewer than 25 cases differ (chi2 then shown for reference only). "
       "b = errors only under the comparison condition; c = errors only under E5.", "",
       "## Primary test (pre-specified; not adjusted)", "",
       "| Run | E1-only | E5-only | chi2 | p |", "|---|---|---|---|---|"]
out += [f"| {t['run']} | {t['b']} | {t['c']} | {t['chi']:.1f} | {fp(t['p'])} |" for t in primary]
out += ["", "## Secondary families (Holm-adjusted within each family; raw p kept)", ""]
for name, label, tests in families:
    if tests is None:
        out += [f"**({name}) {label}:** results file not found - not tested.", ""]; continue
    out += [f"**({name}) {label}** - m = {len(tests)}", "",
            "| Comparison | other-only | E5-only | chi2 | raw p | Holm p |", "|---|---|---|---|---|---|"]
    out += [f"| {t['comp']} | {t['b']} | {t['c']} | {t['chi']:.1f} | {fp(t['p'])} | {fp(t['p_adj'])} |" for t in tests]
    out.append("")
if sensitivity:
    out += ["## Sensitivity analysis (outside the families; not adjusted)", "",
            "| Comparison | other-only | E5-only | chi2 | p |", "|---|---|---|---|---|"]
    out += [f"| {n} | {t[0]} | {t[1]} | {t[2]:.1f} | {fp(t[3])} |" for n, t in sensitivity]
    out.append("")
(ROOT / "analysis" / "tests_holm_v2.md").write_text("\n".join(out), encoding="utf-8")
print("\n".join(out))

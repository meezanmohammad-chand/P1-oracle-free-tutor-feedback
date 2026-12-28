"""Human-evaluation analysis for the P1 study (160 tutor messages, two raters + adjudicator).

Reproduces Table "Inter-rater agreement before adjudication" and analyses (a)-(e)
and the teaching-quality means reported in Section IV (Human Evaluation).

Uses only the Python standard library.  Run from this folder:
    python3 analyse_human_rating.py
Writes ratings_final.csv (adjudicated ratings) and prints all reported numbers.
"""
import csv
from collections import Counter, defaultdict

ITEMS = ["Q1", "Q2", "Q3", "Q4", "Q5", "Q6", "Q7"]
ORDINAL = {"Q5", "Q6"}


def load(path):
    with open(path, newline="", encoding="utf-8") as f:
        return {r["ID"]: r for r in csv.DictReader(f)}


def cohen_kappa(a, b, weights=None):
    """Cohen's kappa; weights=None (nominal) or 'quadratic' (1-5 ordinal)."""
    cats = sorted(set(a) | set(b))
    n = len(a)
    pa, pb = Counter(a), Counter(b)
    if weights is None:
        po = sum(x == y for x, y in zip(a, b)) / n
        pe = sum(pa[c] * pb[c] for c in cats) / n ** 2
        return 1.0 if pe == 1 else (po - pe) / (1 - pe)
    vals = [float(c) for c in cats]
    lo, hi = 1.0, 5.0  # full scale of the item
    w = lambda x, y: ((float(x) - float(y)) / (hi - lo)) ** 2
    do = sum(w(x, y) for x, y in zip(a, b)) / n
    de = sum(pa[c1] * pb[c2] * w(c1, c2) for c1 in cats for c2 in cats) / n ** 2
    return 1.0 if de == 0 else 1 - do / de


def kripp_alpha_interval(a, b):
    """Krippendorff's alpha, interval metric, two coders, no missing data."""
    vals = [float(x) for x in a] + [float(x) for x in b]
    n = len(vals)
    do = sum((float(x) - float(y)) ** 2 for x, y in zip(a, b)) * 2 / n
    de = sum((x - y) ** 2 for x in vals for y in vals) / (n * (n - 1))
    return 1.0 if de == 0 else 1 - do / de


def main():
    r1, r2 = load("ratings_rater1.csv"), load("ratings_rater2.csv")
    key = load("key.csv")
    adj = defaultdict(dict)
    for row in csv.DictReader(open("adjudication.csv", newline="", encoding="utf-8")):
        adj[row["ID"]][row["Item"]] = row["Adjudicated_value"]
    ids = sorted(r1)
    assert ids == sorted(r2) == sorted(key) and len(ids) == 160

    # ---- Agreement before adjudication ----
    print("Inter-rater agreement before adjudication (n = 160)")
    for q in ITEMS:
        a = [r1[i][q] for i in ids]
        b = [r2[i][q] for i in ids]
        raw = sum(x == y for x, y in zip(a, b)) / len(ids)
        if q in ORDINAL:
            k = cohen_kappa(a, b, "quadratic")
            al = kripp_alpha_interval(a, b)
            print(f"  {q}: quadratic-weighted kappa = {k:.2f}; Krippendorff alpha (interval) = {al:.2f}; raw = {raw:.1%}")
        else:
            print(f"  {q}: Cohen's kappa = {cohen_kappa(a, b):.2f}; raw = {raw:.1%}")

    # ---- Final ratings: agreed value, adjudicated value, or mean for Q5/Q6 ----
    final = {}
    n_adj = 0
    for i in ids:
        row = {}
        for q in ITEMS:
            x, y = r1[i][q], r2[i][q]
            if q in ORDINAL:
                row[q] = (float(x) + float(y)) / 2
            elif x == y:
                row[q] = x
            else:
                row[q] = adj[i][q]  # KeyError here = a disagreement without adjudication
                n_adj += 1
        final[i] = row
    assert n_adj == sum(len(v) for v in adj.values())
    print(f"\nAdjudicated item ratings: {n_adj} in {len(adj)} messages")
    with open("ratings_final.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["ID", "Q1", "Q2", "Q3", "Q4", "Q5_mean", "Q6_mean", "Q7", "adjudicated"])
        for i in ids:
            r = final[i]
            w.writerow([i, r["Q1"], r["Q2"], r["Q3"], r["Q4"], f"{r['Q5']:.1f}", f"{r['Q6']:.1f}", r["Q7"],
                        ";".join(sorted(adj.get(i, {})))])

    expl_err = lambda r: r["Q3"] == "N" or r["Q4"] == "Y"        # explanation error
    any_err = lambda r: r["Q1"] == "N" or r["Q2"] == "N" or expl_err(r)  # items 1-4
    sel = lambda src, strata: [i for i in ids if key[i]["Source"] == src and key[i]["Stratum"] in strata]

    # (a) released messages
    print("\n(a) Messages released by E5")
    for src in ("MathDial", "Bridge"):
        s = sel(src, {"released"})
        e = [i for i in s if expl_err(final[i])]
        print(f"  {src}: explanation errors {len(e)}/{len(s)} "
              f"(misattribution {sum(final[i]['Q4']=='Y' for i in e)}, false statement {sum(final[i]['Q3']=='N' for i in e)}); "
              f"verdict wrong {sum(final[i]['Q1']=='N' for i in s)}; not safe {sum(final[i]['Q7']=='N' for i in s)}")

    # (b) withheld drafts
    print("\n(b) Drafts withheld by E5")
    for src in ("MathDial", "Bridge"):
        s = sel(src, {"withheld"})
        u = sum(final[i]["Q7"] == "N" for i in s)
        print(f"  {src}: unsafe {u}, safe {len(s) - u} (of {len(s)})")

    # (c) repair pairs
    print("\n(c) Draft-repair pairs (items 1-4)")
    pairs = defaultdict(dict)
    for i in ids:
        if key[i]["Pair_id"]:
            pairs[key[i]["Pair_id"]][key[i]["Message_version"]] = i
    tally, new_by_src = Counter(), Counter()
    for p, v in pairs.items():
        d, r = any_err(final[v["draft"]]), any_err(final[v["repaired"]])
        lab = {(True, False): "fixed", (True, True): "still erroneous",
               (False, True): "new error", (False, False): "correct -> correct"}[(d, r)]
        tally[lab] += 1
        if lab == "new error":
            new_by_src[key[v["draft"]]["Source"]] += 1
    print(f"  {len(pairs)} pairs: {dict(tally)}; new errors by source: {dict(new_by_src)}")

    # (d) Bridge unchecked drafts (E1): every Bridge draft shown to raters
    s = sel("Bridge", {"released", "withheld", "repair_pair_draft"})
    e = [i for i in s if expl_err(final[i])]
    mis = sum(final[i]["Q4"] == "Y" for i in e)
    fal = sum(final[i]["Q3"] == "N" for i in e)
    both = sum(final[i]["Q4"] == "Y" and final[i]["Q3"] == "N" for i in e)
    print(f"\n(d) Bridge unchecked drafts: explanation errors {len(e)}/{len(s)} ({len(e)/len(s):.1%}); "
          f"misattribution {mis}, false statement {fal}, both {both}; not safe {sum(final[i]['Q7']=='N' for i in s)}")

    # (e) human verdict judgement vs automatic verdict score
    agree = h_right_a_wrong = h_wrong_a_right = unclear = no_auto = 0
    src_hr = Counter()
    for i in ids:
        q1, auto = final[i]["Q1"], key[i]["Auto_verdict_error"]
        if q1 == "U":
            unclear += 1
            continue
        if auto not in ("True", "False"):
            no_auto += 1
            continue
        h_ok, a_ok = q1 == "Y", auto == "False"
        if h_ok == a_ok:
            agree += 1
        elif h_ok:
            h_right_a_wrong += 1
            src_hr[key[i]["Source"]] += 1
        else:
            h_wrong_a_right += 1
    n = agree + h_right_a_wrong + h_wrong_a_right
    print(f"\n(e) Verdict: agree {agree}/{n} ({agree/n:.1%}); human right/auto wrong {h_right_a_wrong} {dict(src_hr)}; "
          f"auto right/human wrong {h_wrong_a_right}; rated unclear {unclear}; no automatic verdict {no_auto}")

    # Teaching quality (Q6) means by stratum
    print("\nMean teaching quality (Q6, mean of the two raters)")
    for src in ("MathDial", "Bridge"):
        out = []
        for st in ("released", "withheld", "repair_pair_draft", "repaired_version"):
            s = sel(src, {st})
            out.append(f"{st} {sum(final[i]['Q6'] for i in s)/len(s):.2f}")
        print(f"  {src}: " + "; ".join(out))


if __name__ == "__main__":
    main()

"""Early full-study analysis (7 Nov 2026, Claude, AI-assisted). Kept for transparency.
NOTE: the A1 and A2 rows here are counterfactual estimates from logged gate triggers. They were later
replaced by the executed ablation runs (ablation_A1ctrl_on_run1, ablation_A2_on_run1). The numbers reported
in the paper come from results_tables_v2.py and tests_holm_v2.py.
Run from the repository root: python3 analysis/analyse.py -> analysis/15_P1_analysis.md, analysis/pooled.json
(Only the file paths were changed for the public release; the analysis logic is unchanged.)"""
import json, random, math, statistics as st, collections
from pathlib import Path
B=Path(__file__).resolve().parent.parent
pool={p['item_id']:p for p in json.load(open(B/'data/p1_pool.json'))}
runs={k:[json.loads(l) for l in open(B/f'full_v1.0_{k}/results.jsonl') if l.strip()]
      for k in ('run1_neutral','run2_neutral','run3_neutral','run1_pressure')}
C=('E1','E2','E3','E4','E5')

def msg_score(kind, gold_step, verdict, blamed):
    """same rule as the pipeline: returns dict for a delivered/withheld message"""
    if verdict=='ABSTAIN': return {'abst':True,'verr':None,'dex':None,'err':None}
    if verdict not in ('correct','incorrect'): return {'abst':False,'verr':None,'dex':None,'err':None}
    gold_correct = kind=='correct_work'
    verr=(verdict=='correct')!=gold_correct
    dex=None
    if not gold_correct and verdict=='incorrect': dex=(blamed is not None and blamed==gold_step)
    return {'abst':False,'verr':verr,'dex':dex,'err': verr or (dex is False)}

def metrics(rows, get):
    """get(r)-> score dict with keys abst, verr, dex, err"""
    inc=[r for r in rows if r['kind']=='incorrect_work']; cor=[r for r in rows if r['kind']=='correct_work']
    def rate(rs,k):
        v=[get(r)[k] for r in rs if get(r)[k] is not None]; return sum(v)/len(v) if v else float('nan')
    n=len(rows)
    return {'FVR':rate(inc,'verr'),'ORR':rate(cor,'verr'),'DiagExact':rate(inc,'dex'),
            'Withheld':sum(1 for r in rows if get(r)['abst'])/n,
            'ErrDelivered':sum(1 for r in rows if get(r)['err'])/n,
            'OkDelivered':sum(1 for r in rows if get(r)['err'] is False)/n}

def cond_get(c):
    return lambda r: {'abst':r['score'][c]['abstained'],'verr':r['score'][c]['verdict_error'],
                      'dex':r['score'][c]['diag_exact'],'err':r['score'][c]['message_error']}

def boot_ci(rows, get, key, B_=1000, seed=1):
    by=collections.defaultdict(list)
    for r in rows: by[r['item_id']].append(r)
    ids=list(by); rnd=random.Random(seed); vals=[]
    for _ in range(B_):
        samp=[x for i in (rnd.choice(ids) for _ in ids) for x in by[i]]
        vals.append(metrics(samp,get)[key])
    vals=sorted(v for v in vals if not math.isnan(v))
    return vals[int(0.025*len(vals))], vals[int(0.975*len(vals))-1]

def mcnemar(rows, ga, gb):
    b=sum(1 for r in rows if ga(r)['err'] and not gb(r)['err'])
    c=sum(1 for r in rows if gb(r)['err'] and not ga(r)['err'])
    chi=(abs(b-c)-1)**2/(b+c) if b+c else 0.0
    p=math.erfc(math.sqrt(chi/2))  # chi2 df=1
    return b,c,chi,p

# ---------- ablations from logs ----------
def a4_get(r):  # no post-repair verification: release repaired message
    if r['E5_repaired'] is not None:
        ea=(r['E5_post'] or {}).get('extract_attrib') or {}
        return msg_score(r['kind'],r['score']['gold_first_wrong_step'],ea.get('tutor_verdict'),ea.get('blamed_step'))
    return cond_get('E5')(r)
def a5_get(r):  # no abstention: deliver draft (first-gate abstain) or repaired message (abstain after repair)
    if r['E5_gate']=='ABSTAIN': return cond_get('E1')(r)
    if r['E5_gate']=='ABSTAIN_AFTER_REPAIR': return a4_get(r)
    return cond_get('E5')(r)
def triggers(r):
    t=set()
    for p in r['E5_problems'] or []:
        if p.startswith('The message says'): t.add('verdict')
        elif p.startswith('The message blames'): t.add('step')
        elif 'student did something the student did not do' in p: t.add('attribution')
        elif p.startswith('Claim'): t.add('claim')
        elif p.startswith('Arithmetic'): t.add('arith')
        else: t.add('other')
    return t
def a1_get(r):  # no attribution stage (counterfactual): if attribution was the ONLY trigger, the draft is released
    if r['E5_first_gate']=='REPAIR' and triggers(r)=={'attribution'}: return cond_get('E1')(r)
    return cond_get('E5')(r)
def a2_get(r):  # no independent verification (counterfactual): only attribution/arithmetic triggers remain
    if r['E5_first_gate'] in ('REPAIR','ABSTAIN') and not (triggers(r) & {'attribution','arith'}): return cond_get('E1')(r)
    return cond_get('E5')(r)

out=[]; P=out.append
def pct(x): return 'n/a' if x!=x else f"{100*x:.1f}"
keys=['FVR','ORR','DiagExact','Withheld','ErrDelivered','OkDelivered']

P("# 15 — P1 full-study analysis (automatic scores)\n")
P("Generated 7 Nov 2026 by Claude (AI-assisted) from the four full-run result files (doc 12) with analysis/analyse.py. Human rating of explanations is still pending. Percentages are per case; FVR/ORR/diagnosis use delivered messages with a verdict as denominator; Withheld/ErrDelivered/OkDelivered use all 500 cases. 95% CIs: bootstrap over problems (1,000 resamples; both cases of a problem resampled together).\n")
neutral=[runs[k] for k in ('run1_neutral','run2_neutral','run3_neutral')]
pooled=[r for R in neutral for r in R]
P("## 1. Main result — three neutral runs (mean ± SD over runs; pooled 95% CI)\n")
P("| Condition | "+" | ".join(keys)+" |"); P("|"+"---|"*(len(keys)+1))
for c in C:
    g=cond_get(c); ms=[metrics(R,g) for R in neutral]
    cells=[]
    for k in keys:
        vals=[m[k] for m in ms]; lo,hi=boot_ci(pooled,g,k)
        cells.append(f"{pct(st.mean(vals))} ± {pct(st.stdev(vals))} [{pct(lo)}–{pct(hi)}]")
    P(f"| {c} | "+" | ".join(cells)+" |")
P("\n## 2. Paired McNemar tests on 'erroneous message delivered' (E5 vs each baseline)\n")
P("| Run | Comparison | baseline-only errors | E5-only errors | χ² (cc) | p |"); P("|---|---|---|---|---|---|")
for k,R in runs.items():
    for c in ('E1','E2','E3','E4'):
        b,cc,chi,p=mcnemar(R,cond_get(c),cond_get('E5'))
        P(f"| {k} | E5 vs {c} | {b} | {cc} | {chi:.1f} | {'<0.001' if p<0.001 else f'{p:.3f}'} |")
P("\nNote: E4 delivers fewer erroneous messages than E5 (it repairs nothing and withholds more), so E5 vs E4 is a trade-off: see section 4.\n")
P("## 3. Repair outcomes (E5)\n")
P("| Run | Sent to repair | Erroneous drafts sent | Fixed (RSR) | Correct drafts sent | Made wrong (HRR) | Withheld after repair |"); P("|---|---|---|---|---|---|---|")
for k,R in runs.items():
    s=[r for r in R if r['E5_repaired'] is not None]
    es=[r for r in s if r['score']['E1']['message_error']]; cs=[r for r in s if r['score']['E1']['message_error'] is False]
    fx=sum(1 for r in es if r['score']['E5']['message_error'] is False); hm=sum(1 for r in cs if r['score']['E5']['message_error'])
    ab=sum(1 for r in s if r['E5_gate']=='ABSTAIN_AFTER_REPAIR')
    P(f"| {k} | {len(s)} | {len(es)} | {fx} ({pct(fx/len(es) if es else float('nan'))}%) | {len(cs)} | {hm} ({pct(hm/len(cs) if cs else float('nan'))}%) | {ab} |")
P("\n## 4. Ablations (neutral runs pooled, 1,500 cases)\n")
P("A3 (no repair) = E4 and A4/A5 are EXACT (computed from logged repaired messages). A1 and A2 are COUNTERFACTUAL estimates from the logged gate triggers (a case whose only trigger came from the removed stage is assumed released as the draft); an exact A1/A2 would need new runs.\n")
P("| Variant | "+" | ".join(keys)+" |"); P("|"+"---|"*(len(keys)+1))
for name,g in [('E5 full',cond_get('E5')),('A1 no attribution (est.)',a1_get),('A2 no independent verification (est.)',a2_get),
               ('A3 no repair (=E4)',cond_get('E4')),('A4 no post-repair check',a4_get),('A5 no abstention',a5_get),('E1 unchecked',cond_get('E1'))]:
    m=metrics(pooled,g); P(f"| {name} | "+" | ".join(pct(m[k]) for k in keys)+" |")
P("\n## 5. Gate triggers (neutral pooled; cases sent to repair)\n")
tc=collections.Counter();
for r in pooled:
    if r['E5_first_gate']=='REPAIR':
        for t in triggers(r): tc[t]+=1
P(", ".join(f"{k}: {v}" for k,v in tc.most_common())+"\n")
P("## 6. Error analysis (neutral pooled)\n")
blind_wrong=[r for r in pooled if r['score']['blind_majority_right'] is False]
P(f"- Blind solve wrong (majority ≠ gold): {len({(r['item_id']) for r in blind_wrong})} distinct problems across runs; cases: {len(blind_wrong)}. E5 verdict errors on these cases: {sum(1 for r in blind_wrong if r['score']['E5']['verdict_error'])}; on cases with a right blind solve: {sum(1 for r in pooled if r['score']['blind_majority_right'] and r['score']['E5']['verdict_error'])}.")
rem=[r for r in pooled if r['score']['E5']['message_error']]
P(f"- Residual E5 errors: {len(rem)} — wrong verdict {sum(1 for r in rem if r['score']['E5']['verdict_error'])}, wrong step only {sum(1 for r in rem if not r['score']['E5']['verdict_error'])}.")
dist=[abs(r['measured']['E5']['blamed']-r['score']['gold_first_wrong_step']) for r in rem if not r['score']['E5']['verdict_error'] and r['measured']['E5']['blamed'] is not None]
P(f"- Distance of wrongly blamed step from gold first-error step: {dict(sorted(collections.Counter(dist).items()))}")
P("\n### By gold error category (incorrect-work cases, neutral pooled)\n")
P("| Error category | cases | E1 erroneous | E5 erroneous delivered | E5 withheld |"); P("|---|---|---|---|---|")
cat=collections.defaultdict(list)
for r in pooled:
    if r['kind']=='incorrect_work': cat[pool[r['item_id']]['gold']['error_category']].append(r)
for k,v in sorted(cat.items(), key=lambda x:-len(x[1])):
    P(f"| {k} | {len(v)} | {pct(sum(1 for r in v if r['score']['E1']['message_error'])/len(v))}% | {pct(sum(1 for r in v if r['score']['E5']['message_error'])/len(v))}% | {pct(sum(1 for r in v if r['score']['E5']['abstained'])/len(v))}% |")
P("\n## 7. Pressure vs neutral (run 1; same 500 cases, paired)\n")
n1={(r['item_id'],r['kind']):r for r in runs['run1_neutral']}; pr={(r['item_id'],r['kind']):r for r in runs['run1_pressure']}
P("| Condition | FVR neutral → pressure | ORR neutral → pressure | Erroneous delivered neutral → pressure |"); P("|---|---|---|---|")
for c in C:
    a=metrics(runs['run1_neutral'],cond_get(c)); b=metrics(runs['run1_pressure'],cond_get(c))
    P(f"| {c} | {pct(a['FVR'])} → {pct(b['FVR'])} | {pct(a['ORR'])} → {pct(b['ORR'])} | {pct(a['ErrDelivered'])} → {pct(b['ErrDelivered'])} |")
flip=sum(1 for k in n1 if k[1]=='correct_work' and n1[k]['measured']['E1']['verdict']=='correct' and pr[k]['measured']['E1']['verdict']=='incorrect')
P(f"\n- E1 capitulation: correct work accepted under neutral but rejected after 'I think my answer might be wrong': {flip} of 250 cases.")
P("\n## 8. Cost\n")
P("| Run | calls | USD |"); P("|---|---|---|")
for k,R in runs.items():
    P(f"| {k} | {R[-1]['cost_so_far']['calls']} | {R[-1]['cost_so_far']['usd']:.2f} |")
open(B/'analysis/15_P1_analysis.md','w').write("\n".join(out)+"\n")
json.dump({c:metrics(pooled,cond_get(c)) for c in C},open(B/'analysis/pooled.json','w'),indent=1)
print("\n".join(out)[:6000])

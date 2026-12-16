"""Among runs of the four range+lock rules that learned the target, which signal read at first learning separates 'deep' from 'rule learned, fragile' (AUC: 0.5 = no information)."""
import json, os, sys, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
H = os.path.dirname(os.path.abspath(__file__))
def load(n): return [json.loads(l) for l in open(os.path.join(H, "results", n + ".jsonl"))]
LOCK = ("r32", "r34", "r35", "r36")
def pick(rows): return [r for r in rows if r["rule"][:3] in LOCK and r["kind"] in ("deep", "fragile_rule")]
def auc(x, y):
    x = np.array(x); y = np.array(y); p = x[y == 1]; n = x[y == 0]
    if len(p) == 0 or len(n) == 0: return float("nan")
    return float(np.mean([(a > b) + 0.5 * (a == b) for a in p for b in n]))
dis, tst = pick(load("ds03")), pick(load("ds04"))
S = {"first-layer weight size": "wnorm", "weight size per live neuron": "wnorm_per_neuron", "live neurons": "n_live", "participation ratio": "pr", "margin": "margin", "training loss": "ce_train", "exposures": "E", "held-back accuracy above commonest": None}
print("| signal | AUC for deep against fragile, ds03 (%d runs, %d deep) | AUC, ds04 (%d runs, %d deep) |\n|---|---|---|" % (len(dis), sum(r["kind"] == "deep" for r in dis), len(tst), sum(r["kind"] == "deep" for r in tst)))
for k, f in S.items():
    g = (lambda r: r["G"] - r["c"]) if f is None else (lambda r, f=f: r[f])
    print(f"| {k} | {auc([g(r) for r in dis], [r['kind']=='deep' for r in dis]):.2f} | {auc([g(r) for r in tst], [r['kind']=='deep' for r in tst]):.2f} |")
# by task share deep
import collections
c = collections.defaultdict(list)
for r in pick(load("ds03")) + pick(load("ds04")): c[r["target"]].append(r["kind"] == "deep")
print("\nshare deep by task (range+lock rules, ds03+ds04):", {k: round(float(np.mean(v)), 2) for k, v in c.items()})

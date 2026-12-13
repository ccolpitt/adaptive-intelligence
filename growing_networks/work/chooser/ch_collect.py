"""Tables from ch001/ch002/ch003 json. Usage: ch_collect.py ch001|ch002|ch003 [--report]"""
import json, sys, statistics as st
from collections import Counter
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2]))
which = sys.argv[1]
R = json.loads((HERE / f"{which}.json").read_text())
by = {}
for k, r in R.items():
    by.setdefault(r["chooser"], []).append(r)
ORDER = ["fixed", "random", "randu", "all", "lp", "lprel", "loss", "rev"]
BIG = {"calc", "B1", "B2", "B3", "B4"}
med = st.median
print(f"{'chooser':8} {'n':>2} {'solved':>6} {'work med (1e9)':>14} {'min-max':>13} {'steps':>7} {'revisits':>8} {'H_end':>5} {'stalls':>6} {'1st stall step':>14} first-stall tasks")
for c in ORDER:
    if c not in by:
        continue
    rs = by[c]
    w = [r["work"] / 1e9 for r in rs]
    fs = [r["stalls"][0] for r in rs if r["stalls"]]
    ft = Counter(f["task"] for f in fs)
    print(f"{c:8} {len(rs):2} {sum(r['solved'] for r in rs):6} {med(w):14.2f} {min(w):6.2f}-{max(w):5.2f} {med(r['steps'] for r in rs):7.0f} {med(r['revisits'] for r in rs):8.0f} "
          f"{med(r['H_end'] for r in rs):5.0f} {med(r['n_stalls'] for r in rs):6.0f} {med(f['step'] for f in fs) if fs else float('nan'):14.0f} {dict(ft)}")
if which == "ch001":
    print("\nlearned order (mean rank of first-learned position over runs) per chooser:")
    for c in ORDER:
        if c in by:
            rk = {}
            for r in by[c]:
                for i, t in enumerate(r["learned_order"]):
                    rk.setdefault(t, []).append(i)
            print(c, [t for t, _ in sorted(rk.items(), key=lambda kv: st.mean(kv[1]))])
    # Kendall tau of learned order vs hand order, per run
    import ch_core
    pos = {t: i for i, t in enumerate(ch_core.ORDER)}
    from itertools import combinations
    print("\nmedian Kendall tau between learned order and hand order (1 = same):")
    for c in ORDER:
        if c in by:
            taus = []
            for r in by[c]:
                o = r["learned_order"]
                if len(o) < 16:
                    continue
                s = sum(1 if pos[a] < pos[b] else -1 for a, b in combinations(o, 2))
                taus.append(s / 120)
            print(c, round(med(taus), 2) if taus else None)
if "--report" in sys.argv:
    from swarm import protocol
    ids = {"ch001": "ch001-choosers-fixed-size", "ch002": "ch002-stall-fixed-small", "ch003": "ch003-grow-on-stall", "ch004": "ch004-progress-vs-skipping-learned"}
    arms = {}
    for c, rs in by.items():
        d = dict(work=[r["work"] for r in rs], solved=[int(r["solved"]) for r in rs], H_end=[r["H_end"] for r in rs],
                 revisits=[r["revisits"] for r in rs])
        d["first_stall_on_big"] = [1.0 if (r["stalls"] and r["stalls"][0]["task"] in BIG) else 0.0 for r in rs]
        arms[c] = d
    e = protocol.report(ids[which], {"arms": arms}, agent="chooser")
    print(e["verdict"], e["judge"])

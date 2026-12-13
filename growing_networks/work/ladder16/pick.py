import json, os, statistics as st
H = os.path.dirname(os.path.abspath(__file__))
def rows(f):
    p = os.path.join(H, f)
    return [json.loads(l) for l in open(p)] if os.path.exists(p) else []
def best_sep(pf_file="sweep_sep.jsonl", tasks=None):
    cf = os.path.join(H, "sep_chosen.json" if pf_file == "sweep_sep.jsonl" else pf_file.replace("sweep_sep_", "sep_chosen_").replace(".jsonl", ".json"))
    if os.path.exists(cf):
        return {t: (v[0], v[1]) for t, v in json.load(open(cf)).items()}
    g = {}
    for r in rows(pf_file):
        g.setdefault((r["task"], r["layers"], r["lr"], r["N"]), []).append(r)
    best = {}
    for (t, L, lr, N), rs in g.items():
        if len(rs) < 3 or not all(r["ok"] for r in rs): continue
        w = st.median(r["work"] for r in rs)
        if t not in best or w < best[t][0]: best[t] = (w, dict(layers=L, lr=lr, N=N))
    return best
def best_shared(variant):
    g = {}
    for r in rows(f"sweep_shared_{variant}.jsonl"):
        g.setdefault((r["layers"], r["lr"], r["N"]), []).append(r)
    cands = []
    for (L, lr, N), rs in g.items():
        if len(rs) < 3 or not all(r["ok"] for r in rs): continue
        cands.append((st.median(r["work"] for r in rs), dict(layers=L, lr=lr, N=N)))
    return min(cands, key=lambda c: c[0]) if cands else None
if __name__ == "__main__":
    b = best_sep(); tot = 0
    for t, (w, c) in b.items(): print(t, "%.3g" % w, c); tot += w
    print("sum of medians %.3g" % tot)

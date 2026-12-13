import json, os, statistics as st, glob
H = os.path.dirname(os.path.abspath(__file__))
def rows(f):
    p = os.path.join(H, f)
    return [json.loads(l) for l in open(p)] if os.path.exists(p) else []
def shared_table(prefix="sweep_shared_"):
    """{variant: sorted [(median work, cfg)] over configs whose 3 tuning runs were all right}"""
    out = {}
    for f in sorted(glob.glob(os.path.join(H, prefix + "*.jsonl"))):
        v = os.path.basename(f)[len(prefix):-6]
        g = {}
        for r in rows(os.path.basename(f)):
            g.setdefault((r["lr"], r["N"], r.get("test_every", 10), r.get("n_old", 2), json.dumps(r["layers"]), json.dumps(r["pf"])), []).append(r)
        c = [(st.median(r["work"] for r in rs), dict(lr=k[0], N=k[1], test_every=k[2], n_old=k[3], layers=json.loads(k[4]), pf=json.loads(k[5])), len(rs)) for k, rs in g.items() if len(rs) >= 3 and all(r["ok"] for r in rs)]
        out[v] = sorted(c, key=lambda x: x[0])
    return out
def best_shared(v):
    return shared_table()[v][0]
if __name__ == "__main__":
    for v, c in shared_table().items():
        print(v, ["%.3g %s" % (w, cfg) for w, cfg, _ in c[:3]])

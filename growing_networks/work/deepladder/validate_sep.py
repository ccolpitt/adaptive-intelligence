"""Per task and per family (adding-only / products allowed), walk tuning candidates from cheapest; take the first that learns on
20 validation seeds 7200-7219. Writes sep_chosen.json = {family: {task: [tuning_work, cfg]}}. Also needs ladder16's choice for the 11 small tasks."""
import json, os, statistics as st, sys
import dl
H = os.path.dirname(os.path.abspath(__file__)); VAL = list(range(7200, 7220))
g = {}
for l in open(os.path.join(H, "sweep_sep.jsonl")):
    r = json.loads(l); g.setdefault((r["task"], r["layers"], tuple(r["pf"]), r["lr"], r["N"]), []).append(r)
cands = {}
for (t, L, pf, lr, N), rs in g.items():
    if len(rs) == 3 and all(r["ok"] for r in rs):
        fam = "add" if pf == (0, 0) else "prod"
        w = st.median(r["work"] for r in rs); c = dict(layers=L, pf=list(pf), lr=lr, N=N)
        if fam == "add": cands.setdefault(("add", t), []).append((w, c))
        if fam == "prod": cands.setdefault(("prodonly", t), []).append((w, c))
        cands.setdefault(("any", t), []).append((w, c))
out = {}
for fam in ("add", "any"):
    for t in ("B2", "B3", "B4"):
        for w, c in sorted(cands.get((fam, t), []), key=lambda x: x[0]):
            if all(dl.fit_alone(t, c["N"], s, layers=c["layers"], lr=c["lr"], pf=tuple(c["pf"]))["ok"] for s in VAL):
                out.setdefault(fam, {})[t] = [w, c]; break
        print(fam, t, out.get(fam, {}).get(t), flush=True)
json.dump(out, open(os.path.join(H, "sep_chosen.json"), "w"))

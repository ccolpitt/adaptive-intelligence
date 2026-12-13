"""Make the separate settings robust: per task, walk the tuning candidates from cheapest up; take the first that also learns
every question on 20 more validation seeds (7200-7219). Writes sep_chosen[_pfX].json = {task: [work, cfg]}."""
import json, os, sys, statistics as st
import l16, pick
H = os.path.dirname(os.path.abspath(__file__))
VAL = list(range(7200, 7220))
def validate(sepfile, pf, out):
    g = {}
    for r in pick.rows(sepfile):
        g.setdefault((r["task"], r["layers"], r["lr"], r["N"]), []).append(r)
    cands = {}
    for (t, L, lr, N), rs in g.items():
        if len(rs) == 3 and all(r["ok"] for r in rs) and (t in ("B2", "B3", "B4") or (N >= 8 and lr <= 0.1)):
            cands.setdefault(t, []).append((st.median(r["work"] for r in rs), dict(layers=L, lr=lr, N=N)))
    chosen = {}
    for t in l16.ORDER:
        for w, c in sorted(cands[t], key=lambda x: x[0]):
            ok = True
            for s in VAL:
                r = l16.fit_alone(t, c["N"], s, layers=c["layers"], lr=c["lr"], pf=pf)
                if not r["ok"]:
                    ok = False; break
            if ok:
                chosen[t] = [w, c]; break
        print(t, chosen[t], flush=True)
    json.dump(chosen, open(os.path.join(H, out), "w"))
if __name__ == "__main__":
    pf = float(sys.argv[1]) if len(sys.argv) > 1 else 0.0
    validate("sweep_sep.jsonl" if pf == 0 else f"sweep_sep_pf{pf}.jsonl", pf, "sep_chosen.json" if pf == 0 else f"sep_chosen_pf{pf}.json")

"""Write chosen.json: separate settings per task (family add / any) and the best tuned shared setting per variant.
Usage: choose.py [extra shared variants are picked up from sweep_shared_*.jsonl automatically]"""
import json, os, pick, sweep_shared
H = os.path.dirname(os.path.abspath(__file__))
l16 = json.load(open(os.path.join(H, "../ladder16/sep_chosen.json")))
sc = json.load(open(os.path.join(H, "sep_chosen.json")))
small = {t: dict(layers=c["layers"], lr=c["lr"], N=c["N"], pf=[0, 0]) for t, (w, c) in l16.items()}
arms = {}
for fam, name in (("add", "sep_add"), ("any", "sep_any")):
    cfg = dict(small)
    for t, (w, c) in sc[fam].items(): cfg[t] = c
    arms[name] = dict(kind="sep", cfg=cfg)
tab = pick.shared_table()
for v, c in tab.items():
    if not c: continue
    w, k, _ = c[0]; V = dict(layers=k["layers"], pf=k["pf"])
    arms["shared_" + v] = dict(kind="shared", tuned_median_work=w, cfg=dict(N=k["N"], lr=k["lr"], layers=V["layers"], pf=list(V["pf"]), test_every=k["test_every"], n_old=k["n_old"]))
json.dump(dict(arms=arms), open(os.path.join(H, "chosen.json"), "w"), indent=1)
for a, v in arms.items(): print(a, v.get("tuned_median_work"), v["cfg"] if v["kind"] == "shared" else "")

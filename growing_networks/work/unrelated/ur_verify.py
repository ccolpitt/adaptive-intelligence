"""Quick check on other seeds: usage ur_verify.py 400 401 ...   Uses the sizes and step sizes tuned on seeds 100-103 (cache/).
Prints the shared/separate compute ratio for nested B1-B4 (expect below 1) and for four different operations on the same two numbers (expect well above 1)."""
import sys
from ur import *
seeds = [int(a) for a in sys.argv[1:]] or [400, 401, 402]
for fam, n in [("a_brackets", 4), ("c_ops", 4)]:
    ts = family(fam, n); byn = {t["name"]: t for t in ts}; cfg = sep_cfg(fam, ts)
    ev = jload(CACHE / f"ev_{fam}_{n}_easy_hard.json")["rows"]["200"]; order = [p[0] for p in ev["sep"]["per"]]
    sh = jload(CACHE / f"sh_{fam}_{n}_easy_hard.json"); rs = []
    for s in seeds:
        a = teach_sequence([byn[k] for k in order], sh["N"], s, lr=sh["lr"])
        b = [alone(byn[k], cfg[k][0], s, lr=cfg[k][1]) for k in order]
        rs.append(a["compute"] / sum(r["compute"] for r in b))
        print(f"{fam} seed {s}: ratio {rs[-1]:.2f} shared all right {a['all_ok']} separate all right {all(r['ok'] for r in b)}", flush=True)
    print(f"{fam}: median ratio {np.median(rs):.2f}, below 1 in {sum(r<1 for r in rs)}/{len(rs)}")

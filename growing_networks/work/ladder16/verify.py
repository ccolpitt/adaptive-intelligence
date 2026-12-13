"""Ratio of the shared network to 16 tuned separate networks on seeds you give. Usage: verify.py 9000 9001 ...  (about 15 s per seed)"""
import sys, statistics as st
import l16, pick
sep = {t: v[1] for t, v in pick.best_sep().items()}
sh = pick.best_shared("layer1")[1]
R = []
for s in map(int, sys.argv[1:]):
    sw = 0; sok = True
    for t in l16.ORDER:
        c = sep[t]; r = l16.fit_alone(t, c["N"], s, layers=c["layers"], lr=c["lr"]); sw += r["work"]; sok &= r["ok"]
    r = l16.fit_sequence(l16.ORDER, sh["N"], s, layers=sh["layers"], lr=sh["lr"])
    R.append(r["work"] / sw)
    print(s, "separate %.3g (all learned %s) shared %.3g (all right %s) ratio %.2f" % (sw, sok, r["work"], r["ok"], R[-1]), flush=True)
print("median ratio %.2f, below 1 on %d of %d" % (st.median(R), sum(x < 1 for x in R), len(R)))

import sys
sys.path.insert(0, "/local/home/cmcol/projects/adaptive-intelligence/growing_networks/work/parts")
import parts
for s in range(9000, 9006):
    t = parts.make("sumdiff", s)
    for frac in (0.0, 0.25):
        r = parts.run(t, s, ["add"], "work", frac=frac)
        print(s, frac, r["fit"], r["parts"], round(r["held"], 3), r["conns"], r["steps"], flush=True)

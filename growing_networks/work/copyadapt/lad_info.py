import sys
sys.path.insert(0,"/local/home/cmcol/projects/adaptive-intelligence/growing_networks/work/deepladder")
import dl as D
d = D.data()
for r in D.ORDER: print(r, d[r]["X"].shape, "O", d[r]["O"], "a", d[r]["a"], "q", d[r]["q"])

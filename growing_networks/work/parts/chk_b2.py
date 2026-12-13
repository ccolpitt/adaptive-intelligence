import sys
sys.dont_write_bytecode = True
sys.path.insert(0, "/local/home/cmcol/projects/adaptive-intelligence/growing_networks/work/brackets")
sys.path.insert(0, "/local/home/cmcol/projects/adaptive-intelligence/growing_networks/work/tasks")
import data
for n in ("B2", "B3"):
    d = data.task(n); y = d["y"]
    print(n, tuple(y.shape), (y > 0).sum(1).unique().tolist(), tuple(d["x"].shape), d["x"].abs().sum(0).tolist())
    print(d["items"][0], d["items"][100])

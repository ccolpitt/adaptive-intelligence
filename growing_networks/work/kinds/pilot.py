import sys, os, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import kinds as K
TASKS = ["B1", "B2", "pointer", "largest4", "shapecolour", "count8"]
for name in TASKS:
    t = K.make(name, 9000)
    t0 = time.time()
    r = K.fixed(t, 9000, ["add"] * 4)
    t1 = time.time()
    g = K.grow(t, 9000, K.ALL)
    t2 = time.time()
    print(name, "train", len(t.tr), "held", len(t.he), "base", {k: round(v, 2) for k, v in t.baselines.items()},
          "| fixed add4:", r["fit"], r["steps"], round(r["held"], 2), round(t1 - t0, 1), "s | grow:", g["fit"], g["parts"], g["hidden"], g["conns"], round(g["held"], 2), round(t2 - t1, 1), "s", flush=True)

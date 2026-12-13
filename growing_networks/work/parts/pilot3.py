import sys, time
sys.path.insert(0, "/local/home/cmcol/projects/adaptive-intelligence/growing_networks/work/parts")
import parts
t = parts.make("B3", 0); print(t.D, t.C, len(t.tr))
for s, menu, layers in [(9000, ["add", "prod"], 2), (9000, ["prod"], 1), (9000, ["add"], 1), (9001, ["add", "prod"], 2)]:
    t0 = time.time(); r = parts.run(t, s, menu, "work", layers=layers, frac=0.0, maxsteps=14000)
    print(s, menu, layers, {k: r[k] for k in ("fit", "steps", "parts", "hidden", "conns", "work", "trials", "train")}, round(time.time() - t0), "s", flush=True)

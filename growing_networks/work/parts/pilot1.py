import sys, time, json
sys.path.insert(0, "/local/home/cmcol/projects/adaptive-intelligence/growing_networks/work/parts")
import parts
ALL = ["add", "prod", "gate", "group"]
tasks = sys.argv[1].split(",")
seeds = [int(a) for a in sys.argv[2].split(",")]
arms = {"full_work": (ALL, "work"), "full_slice": (ALL, "slice"), "addonly": (["add"], "work")}
for name in tasks:
    for s in seeds:
        t = parts.make(name, s)
        if s == seeds[0]: print(name, t.baselines, "tr", len(t.tr), "he", len(t.he), flush=True)
        for an, (menu, sc) in arms.items():
            t0 = time.time(); r = parts.run(t, s, menu, sc)
            print(name, s, an, {k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items() if k in ("fit", "steps", "held", "slice", "parts", "hidden", "conns", "work", "trials")}, round(time.time() - t0, 1), "s", flush=True)

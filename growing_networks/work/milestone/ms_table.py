import json, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
rows = [json.loads(l) for l in open(os.path.join(HERE, sys.argv[1] if len(sys.argv) > 1 else "ms_final_rows.jsonl"))]
NAMES = ["B1", "B2", "B3", "B4"]
by = {}
for r in rows: by.setdefault(r["arm"], {})[r["seed"]] = r
seeds = sorted(by["shared_sequence"])
med = np.median
def sep_total(prefix):
    return {s: sum(by[f"{prefix}|{n}"][s]["compute"] for n in NAMES) for s in seeds}
for pre in ["sepC", "sepS", "alone_sharedsize"]:
    tot = sep_total(pre)
    ok = sum(all(by[f"{pre}|{n}"][s]["ok"] for n in NAMES) for s in seeds)
    mem = sum(by[f"{pre}|{n}"][seeds[0]]["C"] for n in NAMES)
    peak = max(3 * by[f"{pre}|{n}"][seeds[0]]["C"] for n in NAMES)
    print(pre, "all four ok", ok, "total compute median", f"{med(list(tot.values())):.3e}", "range", f"{min(tot.values()):.2e}-{max(tot.values()):.2e}",
          "steps per task", {n: med([by[f'{pre}|{n}'][s]['steps'] for s in seeds]) for n in NAMES}, "stored", mem, "peak", peak)
    print("   compute per task", {n: f"{med([by[f'{pre}|{n}'][s]['compute'] for s in seeds]):.2e}" for n in NAMES})
base = med(list(sep_total("sepC").values())); baseS = med(list(sep_total("sepS").values()))
memC = sum(by[f"sepC|{n}"][seeds[0]]["C"] for n in NAMES)
for arm in ["shared_sequence", "shared_smallsize", "shuffled_earlier", "reversed", "together"]:
    if arm not in by: continue
    d = by[arm]; ss = sorted(d)
    comp = np.array([d[s]["compute"] for s in ss]); ok = sum(d[s]["all_ok"] for s in ss)
    print(arm, "all right", ok, "/", len(ss), "N", d[ss[0]]["N"], "C", d[ss[0]]["C"], "compute median", f"{med(comp):.3e}", "range", f"{comp.min():.2e}-{comp.max():.2e}",
          "ratio vs sepC", f"{med(comp)/base:.2f} ({comp.min()/base:.2f}-{comp.max()/base:.2f})", "vs sepS", f"{med(comp)/baseS:.2f}", "memory ratio", f"{d[ss[0]]['C']/memC:.2f}")
    if "stages" in d[ss[0]]:
        for i in range(len(NAMES)):
            st = [d[s]["stages"][i] for s in ss if len(d[s]["stages"]) > i]
            if not st: continue
            print("   stage", st[0]["task"], "median steps", med([x["steps"] for x in st]), "compute", f"{med([x['compute'] for x in st]):.2e}",
                  "new", f"{med([x['train_new'] for x in st]):.2e}", "old", f"{med([x['train_old'] for x in st]):.2e}", "test", f"{med([x['test'] for x in st]):.2e}", "ok", sum(x["ok"] for x in st))
    else:
        print("   steps median", med([d[s]["steps"] for s in ss]), "train", f"{med([d[s]['train'] for s in ss]):.2e}", "test", f"{med([d[s]['test'] for s in ss]):.2e}")

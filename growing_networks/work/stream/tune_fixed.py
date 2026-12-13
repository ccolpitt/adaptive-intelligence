"""tuning of the round-seven fixed-position network on the same 235 sentences (seeds 9100-9102)."""
import sys, json, numpy as np
sys.path.insert(0, "../arith_language")
import lang
rows = lang.all_rows(lang.KINDS); cls = lang.classes_of(rows)
out = {}
for h in (12, 16, 20, 24):
    for lr in (0.02, 0.03, 0.05):
        res = []
        for seed in (9100, 9101, 9102):
            net = lang.Net(h, 4, np.random.default_rng(seed), cls)
            s = net.train(rows, 3000, lr)
            res.append((s, net.compute))
        ok = [r for r in res if r[0] is not None]
        out[f"{h},{lr}"] = (len(ok), float(np.median([r[1] for r in ok])) if ok else None, float(np.median([r[0] for r in ok])) if ok else None)
        print(h, lr, out[f"{h},{lr}"], flush=True)
json.dump(out, open("tune_fixed_results.json", "w"))

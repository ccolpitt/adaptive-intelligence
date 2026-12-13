"""ms001 and ms002 on fresh seeds 200-209, sizes chosen on seeds 100-109 (ms_sweep_*.json). Resumable: ms_final_rows.jsonl.
Usage: ms_final.py [--dry]   (--dry does not report to the experiment record)"""
import json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "..", "..", "swarm"))
from ms import *
SEEDS = list(range(200, 210))
ROWS = os.path.join(HERE, "ms_final_rows.jsonl")


def choose():
    sep = json.load(open(os.path.join(HERE, "ms_sweep_sep.json")))
    sh = json.load(open(os.path.join(HERE, "ms_sweep_shared.json")))
    cheap, small = {}, {}
    for nm in NAMES:
        cands = []
        for k, v in sep.items():
            n, N = k.split("|")
            if n == nm and v["ok"] >= 8:
                good = [c for c, o in zip(v["compute"], v["okl"]) if o]
                cands.append((int(N), float(np.median(good))))
        cands.sort()
        small[nm] = cands[0][0]; cheap[nm] = min(cands, key=lambda a: a[1])[0]
    shc = [(int(N), float(np.median([c for c, o in zip(v["compute"], v["ok"]) if o]))) for N, v in sh.items() if sum(v["ok"]) >= 8]
    shc.sort()
    return cheap, small, shc[0][0], min(shc, key=lambda a: a[1])[0]


def done():
    if not os.path.exists(ROWS): return set()
    return {(r["arm"], r["seed"]) for r in map(json.loads, open(ROWS))}


def add(row):
    with open(ROWS, "a") as f: f.write(json.dumps(row) + "\n")


def main():
    cheap, small, sh_small, sh_cheap = choose()
    NS = sh_cheap
    print("separate cheapest", cheap, "smallest", small, "shared smallest", sh_small, "shared cheapest", sh_cheap, flush=True)
    dn = done()
    T = tasks_common()
    for s in SEEDS:
        def go(arm, fn):
            if (arm, s) in dn: return
            r = fn(); r.update(arm=arm, seed=s); add(r); print(arm, s, r.get("compute"), r.get("all_ok", r.get("ok")), flush=True)
        for nm in NAMES:
            go(f"sepC|{nm}", lambda: alone(nm, cheap[nm], s))
            go(f"sepS|{nm}", lambda: alone(nm, small[nm], s))
            go(f"alone_sharedsize|{nm}", lambda: alone(nm, NS, s))
        go("shared_sequence", lambda: teach_sequence(NAMES, NS, s))
        go("shuffled_earlier", lambda: teach_sequence(NAMES, NS, s, shuffle_old=True))
        go("reversed", lambda: teach_sequence(NAMES[::-1], NS, s))
        go("together", lambda: teach_together(NAMES, NS, s))
        if sh_small != sh_cheap:
            go("shared_smallsize", lambda: teach_sequence(NAMES, sh_small, s))
    print("sizes", dict(cheap=cheap, small=small, shared_cheapest=sh_cheap, shared_smallest=sh_small))


if __name__ == "__main__":
    main()

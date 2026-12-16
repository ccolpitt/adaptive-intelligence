"""Evolutionary search over the learner's rules (sr001). Usage: search.py <seconds budget>. Resumable (state in search_state.json).
Mutate and keep the best: 4 parents (elites); each generation 12 children, made from a parent by changing 1 to 4 genes (75%) or by mixing two
parents' genes (25%). EVERY candidate (children and parents) is run on the same 4 tuning seeds of that generation (13000-13049, rotating, so no
seed is special) on both task sets (ladder 8|8, bank 12|12). Parents keep a running mean over every seed they have met; the next 4 parents are the 4
best running means among parents and children. The score is sr.score (written before the search). Search compute is counted: all multiply-adds and seconds."""
import sys, json, time, os, random
sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import sr

BUDGET = float(sys.argv[1]); HERE = os.path.dirname(os.path.abspath(__file__))
TUNE = list(range(13000, 13050))
MEM = os.environ.get("MEM") == "1"; SFX = "_mem" if MEM else ""
REFF = os.path.join(HERE, "ref.json"); STATE = os.path.join(HERE, f"search_state{SFX}.json"); LOG = os.path.join(HERE, f"search_log{SFX}.jsonl")
rnd = random.Random(13001 if os.environ.get('MEM') == '1' else 13000)
t_start = time.time()


def ref_consts():
    if os.path.exists(REFF): return json.load(open(REFF))
    ref = {}
    for which in ("ladder", "bank"):
        rs = [sr.run(which, s, sr.HAND) for s in TUNE[:25]]
        ref[which] = dict(W0=float(np.median([r['work1'] + r['work2'] for r in rs])), E0=float(np.median([r['expo1'] + r['expo2'] for r in rs])))
    json.dump(ref, open(REFF, "w")); return ref


def key(g): return json.dumps(g, sort_keys=True)


def mutate(g, n):
    g = dict(g)
    for k in rnd.sample(list(sr.GRID), n):
        vals = sr.GRID[k]; i = vals.index(g[k]) if g[k] in vals else 0
        if isinstance(vals[0], str) or rnd.random() < 0.2: g[k] = rnd.choice(vals)
        else: g[k] = vals[min(len(vals) - 1, max(0, i + rnd.choice([-1, 1])))]
    return g


def mix(a, b): return {k: (a[k] if rnd.random() < 0.5 else b[k]) for k in a}


def evaluate(g, seeds, ref):
    out = []; mult = 0.0
    for which in ("ladder", "bank"):
        for s in seeds:
            r = sr.run(which, s, g, cap=4000); mult += r['work1'] + r['work2']
            out.append(sr.score(r, ref[which], MEM))
    return out, mult


ref = ref_consts()
if os.path.exists(STATE): st = json.load(open(STATE))
else:
    init = [sr.HAND, sr.ROUND11] + [mutate(sr.HAND, 3) for _ in range(6)] + [mutate(sr.ROUND11, 3) for _ in range(2)]
    st = dict(gen=0, parents=[dict(g=g, scores=[]) for g in init], search_work=0.0, search_secs=0.0, evals=0, hall=[])
while time.time() - t_start < BUDGET:
    gen = st['gen']; seeds = [TUNE[(4 * gen + i) % 50] for i in range(4)]
    cur = st['parents']
    kids = []; seen = {key(p['g']) for p in cur}
    if gen > 0:
        top = cur[:4]
        while len(kids) < 12:
            if rnd.random() < 0.25: g = mutate(mix(rnd.choice(top)['g'], rnd.choice(top)['g']), 1)
            else: g = mutate(rnd.choice(top)['g'], rnd.choice([1, 2, 3, 4]))
            if key(g) not in seen: seen.add(key(g)); kids.append(dict(g=g, scores=[]))
    pool = cur + kids
    t0 = time.time()
    for p in pool:
        sc, w = evaluate(p['g'], seeds, ref); p['scores'] += sc; st['search_work'] += w; st['evals'] += len(sc)
    st['search_secs'] += time.time() - t0
    pool.sort(key=lambda p: np.mean(p['scores']))
    st['parents'] = pool[:4] if gen > 0 else pool[:8]
    st['gen'] += 1
    json.dump(st, open(STATE, "w"))
    with open(LOG, "a") as f:
        f.write(json.dumps(dict(gen=gen, seeds=seeds, secs=round(time.time() - t0, 1), best=[(round(float(np.mean(p['scores'])), 3), len(p['scores'])) for p in st['parents']],
                                best_genome=st['parents'][0]['g'], search_secs=round(st['search_secs']), evals=st['evals'])) + "\n")
print("done gen", st['gen'], "secs", round(st['search_secs']))

"""Random search, then breeding, over the strategy family (space.py).

Usage: search.py PROC N_RANDOM_CHUNKS N_GENS     (PROC is 0 or 1; run under taskset)
Everything is deterministic from PROC and the chunk / generation number.
Output: out/p{PROC}_rand_{i}.npz, out/p{PROC}_gen_{g}.npz   (resumable)
Found-on sequences: 2-input functions from POOL_A only.
"""
import sys, os, time, json
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import engine, space, seqs

CAP = 600
CHUNK = 1500
OUT = os.path.join(HERE, 'out')
os.makedirs(OUT, exist_ok=True)


def make_set(seed, pool, n_in, ks=(2, 3), per=4, must=None):
    rng = np.random.default_rng(seed)
    S = []
    for K in ks:
        got = []
        while len(got) < per:
            s = seqs.make_sequences(rng, n_in, K, 1, pool)[0]
            if must is not None and must not in s:
                continue
            got.append(s)
        for q, s in enumerate(got):
            S.append((n_in, K, s, 10_000 + seed * 100 + K * 10 + q))
    return S


FOUND = make_set(1, seqs.POOL_A, 2, must=9)   # every found-on sequence contains 'same'


def evaluate(G, S, cap=CAP, keep_state=False):
    """G: genome dict (n strategies). S: list of (n_in,K,seq,seed). Returns dict of
    per-strategy arrays averaged over S (each strategy runs on every sequence)."""
    n = len(G['rate'])
    frac = np.zeros((n, len(S)))
    full = np.zeros((n, len(S)))
    ex = np.zeros((n, len(S)))
    hid = np.zeros((n, len(S)))
    con = np.zeros((n, len(S)))
    states = {}
    groups = {}
    for si, (n_in, K, seq, sd) in enumerate(S):
        groups.setdefault((n_in, K), []).append(si)
    for (n_in, K), sis in groups.items():
        m = len(sis)
        GG = {k: np.tile(np.asarray(v), m) for k, v in G.items()}       # [m*n]
        Ys = np.stack([seqs.Y_for(n_in, S[si][2]) for si in sis for _ in range(n)])
        seeds = np.array([S[si][3] for si in sis for _ in range(n)])
        C = 2 ** n_in
        r = engine.run_batch(GG, seqs.X_for(n_in), Ys, seeds, cap=cap, keep_state=keep_state)
        for q, si in enumerate(sis):
            sl = slice(q * n, (q + 1) * n)
            frac[:, si] = r.mastered[sl].mean(1)
            full[:, si] = r.mastered[sl].all(1)
            ex[:, si] = r.examples[sl] / (C * K * cap)
            hid[:, si] = r.hidden[sl]
            con[:, si] = r.conns[sl]
            if keep_state:
                for i in range(n):
                    states[(i, si)] = r.state[q * n + i]
    out = dict(mastered=frac.mean(1), full=full.mean(1), ex=ex.mean(1), hidden=hid.mean(1),
               conns=con.mean(1), frac_by_seq=frac, hid_by_seq=hid, ex_by_seq=ex, con_by_seq=con)
    out['fitness'] = fitness(out)
    if keep_state:
        out['states'] = states
    return out


def fitness(m):
    return m['mastered'] - 0.25 * m['ex'] - 0.02 * m['hidden']


def save(path, G, m):
    np.savez(path, **{f'g_{k}': np.asarray(v) for k, v in G.items()},
             **{k: m[k] for k in ('mastered', 'full', 'ex', 'hidden', 'conns', 'fitness')})


def load(path):
    z = np.load(path)
    G = {k[2:]: z[k] for k in z.files if k.startswith('g_')}
    m = {k: z[k] for k in z.files if not k.startswith('g_')}
    return G, m


def main():
    proc, nchunks, ngens = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3])
    log = open(os.path.join(OUT, f'p{proc}.log'), 'a')

    def say(s):
        log.write(time.strftime('%H:%M:%S ') + s + '\n')
        log.flush()

    say(f'start proc {proc}; found-on set {[(a, b, c) for a, b, c, _ in FOUND]}')
    pool_G, pool_m = [], []
    for i in range(nchunks):
        path = os.path.join(OUT, f'p{proc}_rand_{i}.npz')
        if os.path.exists(path):
            G, m = load(path)
        else:
            rng = np.random.default_rng(1000 * (proc + 1) + i)
            G = space.sample(rng, CHUNK)
            t0 = time.time()
            m = evaluate(G, FOUND)
            save(path, G, m)
            say(f'random chunk {i}: {CHUNK} strategies x {len(FOUND)} seqs in {time.time()-t0:.0f}s; '
                f'best fitness {m["fitness"].max():.3f} mean mastered {m["mastered"].mean():.3f}')
        pool_G.append(G)
        pool_m.append(m)
    allG = {k: np.concatenate([g[k] for g in pool_G]) for k in pool_G[0]}
    allm = {k: np.concatenate([m[k] for m in pool_m]) for k in ('mastered', 'full', 'ex', 'hidden', 'conns', 'fitness')}
    order = np.argsort(-allm['fitness'])[:300]
    popG = space.take(allG, order)
    popF = allm['fitness'][order]
    say(f'random phase done: {len(allG["rate"])} strategies; top fitness {popF[0]:.3f}, 300th {popF[-1]:.3f}')
    for gen in range(ngens):
        path = os.path.join(OUT, f'p{proc}_gen_{gen}.npz')
        rng = np.random.default_rng(777 * (proc + 1) + gen)
        if os.path.exists(path):
            G, m = load(path)
        else:
            rows = [space.row(popG, i) for i in range(len(popF))]
            kids = []
            for _ in range(CHUNK):
                a, b = (rows[i] for i in rng.integers(0, len(rows), 2))
                # tournament by fitness: pick the better of two parents each
                i1, i2 = rng.integers(0, len(rows), 2)
                i3, i4 = rng.integers(0, len(rows), 2)
                pa = rows[min(i1, i2)] if popF[min(i1, i2)] >= popF[max(i1, i2)] else rows[max(i1, i2)]
                pb = rows[min(i3, i4)] if popF[min(i3, i4)] >= popF[max(i3, i4)] else rows[max(i3, i4)]
                kids.append(space.crossover(rng, pa, pb))
            kids = space.mutate(rng, kids, p=0.12)
            G = space.from_rows(kids)
            t0 = time.time()
            m = evaluate(G, FOUND)
            save(path, G, m)
            say(f'gen {gen}: best {m["fitness"].max():.3f}, mean {m["fitness"].mean():.3f}, '
                f'mean mastered {m["mastered"].mean():.3f} ({time.time()-t0:.0f}s)')
        # elitist: keep best 300 of parents + kids
        cG = {k: np.concatenate([np.asarray(popG[k]), np.asarray(G[k])]) for k in popG}
        cF = np.concatenate([popF, m['fitness']])
        o = np.argsort(-cF)[:300]
        popG, popF = space.take(cG, o), cF[o]
    say('done')


if __name__ == '__main__':
    main()

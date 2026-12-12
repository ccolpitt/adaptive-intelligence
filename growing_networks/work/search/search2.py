"""Round two search: carry-over in the score, harder exam, wider family (space2, engine2).

Usage: search2.py PROC FIRST_CHUNK N_CHUNKS CAP [CHUNK_SIZE]     (run under taskset, one core)
Random sampling only. Chunk c of proc p uses default_rng(5000*(p+1)+c). Output out2/p{p}_c{c}.npz (resumable).
"""
import sys, os, time, json
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import engine2, space2, seqs2, seqs_r2

OUT = os.path.join(HERE, 'out2')
os.makedirs(OUT, exist_ok=True)
TABLE = json.load(open(os.path.join(HERE, '..', 'tasks', 'smallest_networks_summary.json')))['n']

# found-on exam: 3-input, 19 sequences: 8 related pairs, 3 related chains, 5 unrelated pairs, 3 unrelated triples
FOUND = seqs_r2.make_set(1, 3, 8, 3, 5, 3)


def yardstick(n_in, seq):
    """(lower bound on hidden nodes, sum of separate smallest connections) or (nan, nan) when unknown."""
    if str(n_in) not in TABLE:
        return np.nan, np.nan
    e = [TABLE[str(n_in)][str(x)] for x in seq]
    return max(x['hidden'] for x in e), sum(x['connections'] for x in e)


def evaluate(G, S, cap, keep_state=False):
    """Every strategy in G on every sequence in S (tuples from seqs_r2.make_set) once.
    Per (strategy, sequence) arrays. Related sequences also get the last task learned from nothing
    (a one-task run with the same seed) so the saving can be computed."""
    n = len(G['rate'])
    nS = len(S)
    o = dict(frac=np.zeros((n, nS)), full=np.zeros((n, nS)), ex=np.zeros((n, nS)), hid=np.zeros((n, nS)),
             con=np.zeros((n, nS)), last_ex=np.zeros((n, nS)), scratch_ex=np.full((n, nS), np.nan),
             scratch_ok=np.zeros((n, nS)), last_ok=np.zeros((n, nS)))
    states = {}
    groups = {}
    for si, s in enumerate(S):
        groups.setdefault((s[0], s[1]), []).append(si)
    for (n_in, K), sis in groups.items():
        m = len(sis)
        GG = {k: np.tile(np.asarray(v), m) for k, v in G.items()}
        Ys = np.stack([seqs2.Y_for(n_in, S[si][2]) for si in sis for _ in range(n)])
        seeds = np.array([S[si][3] for si in sis for _ in range(n)])
        C = 2 ** n_in
        r = engine2.run_batch(GG, seqs2.X_for(n_in), Ys, seeds, cap=cap, keep_state=keep_state)
        for q, si in enumerate(sis):
            sl = slice(q * n, (q + 1) * n)
            o['frac'][:, si] = r.mastered[sl].mean(1)
            o['full'][:, si] = r.mastered[sl].all(1)
            o['ex'][:, si] = r.examples[sl] / (C * K * cap)
            o['hid'][:, si] = r.hidden[sl]
            o['con'][:, si] = r.conns[sl]
            tex = r.tex[sl]
            o['last_ex'][:, si] = (tex[:, K - 1] - tex[:, K - 2]) / (C * cap)
            o['last_ok'][:, si] = r.mastered[sl][:, K - 1]
            if keep_state:
                for i in range(n):
                    states[(i, si)] = r.state[q * n + i]
    # scratch runs: last task alone, related sequences only
    rel = [si for si, s in enumerate(S) if s[4]]
    sgroups = {}
    for si in rel:
        sgroups.setdefault(S[si][0], []).append(si)
    for n_in, sis in sgroups.items():
        m = len(sis)
        GG = {k: np.tile(np.asarray(v), m) for k, v in G.items()}
        Ys = np.stack([seqs2.Y_for(n_in, (S[si][2][-1],)) for si in sis for _ in range(n)])
        seeds = np.array([S[si][3] for si in sis for _ in range(n)])
        C = 2 ** n_in
        r = engine2.run_batch(GG, seqs2.X_for(n_in), Ys, seeds, cap=cap)
        for q, si in enumerate(sis):
            sl = slice(q * n, (q + 1) * n)
            o['scratch_ex'][:, si] = r.examples[sl] / (C * cap)
            o['scratch_ok'][:, si] = r.mastered[sl][:, 0]
    if keep_state:
        o['states'] = states
    return o


def summarize(o, S):
    """Five numbers per strategy plus the fitness. Arrays of length n."""
    nS = len(S)
    rel = np.array([s[4] for s in S])
    ys = [yardstick(s[0], s[2]) for s in S]
    lbh = np.array([y[0] for y in ys])
    sumc = np.array([y[1] for y in ys])
    r = {}
    r['mastered'] = o['frac'].mean(1)
    r['all_share'] = o['full'].mean(1)
    r['ex'] = o['ex'].mean(1)
    r['hidden'] = o['hid'].mean(1)
    with np.errstate(invalid='ignore'):
        r['hidden_excess'] = np.nanmean(np.maximum(o['hid'] - lbh[None], 0), axis=1)
        r['conn_ratio'] = np.nanmean(o['con'] / np.maximum(sumc[None], 1), axis=1)
    # saving on the last task of related sequences: 1 - (examples on it after earlier tasks) / (from nothing),
    # computed on means over related sequences; only counted when mastered both ways.
    if rel.any():
        a = o['last_ex'][:, rel].mean(1)
        b = o['scratch_ex'][:, rel].mean(1)
        r['saving'] = 1.0 - a / np.maximum(b, 1e-9)
        r['related_last_mastered'] = o['last_ok'][:, rel].mean(1)
        r['scratch_last_mastered'] = o['scratch_ok'][:, rel].mean(1)
    else:
        r['saving'] = np.zeros(len(r['ex']))
    r['fitness'] = (r['mastered'] - 0.25 * r['ex'] - 0.05 * np.nan_to_num(r['hidden_excess'])
                    + 0.25 * np.clip(r['saving'], -1, 1) * r['related_last_mastered'])
    return r


KEYS = ('mastered', 'all_share', 'ex', 'hidden', 'hidden_excess', 'conn_ratio', 'saving',
        'related_last_mastered', 'scratch_last_mastered', 'fitness')


def save(path, G, r):
    np.savez(path, **{f'g_{k}': np.asarray(v) for k, v in G.items()}, **{k: r[k] for k in KEYS})


def load(path):
    z = np.load(path)
    G = {k[2:]: z[k] for k in z.files if k.startswith('g_')}
    r = {k: z[k] for k in z.files if not k.startswith('g_')}
    return G, r


def main():
    proc, first, nch, cap = (int(x) for x in sys.argv[1:5])
    size = int(sys.argv[5]) if len(sys.argv) > 5 else 1000
    log = open(os.path.join(OUT, f'p{proc}.log'), 'a')
    for c in range(first, first + nch):
        path = os.path.join(OUT, f'cap{cap}_p{proc}_c{c}.npz')
        if os.path.exists(path):
            continue
        rng = np.random.default_rng(5000 * (proc + 1) + c)
        G = space2.sample(rng, size)
        t0 = time.time()
        o = evaluate(G, FOUND, cap)
        r = summarize(o, FOUND)
        save(path, G, r)
        log.write(time.strftime('%H:%M:%S ') + f'cap {cap} chunk {c}: {size} strategies in {time.time()-t0:.0f}s; '
                  f'best fitness {r["fitness"].max():.3f}; share with every task mastered on every sequence '
                  f'{(r["all_share"] == 1.0).mean():.4f}; mean mastered {r["mastered"].mean():.3f}\n')
        log.flush()


if __name__ == '__main__':
    main()

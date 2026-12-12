"""Round three search (experiment s200). Family space3 (space2 + how strengths change + one local rule), engine3.

Usage: search3.py PROC FIRST_CHUNK N_CHUNKS [CHUNK_SIZE]   (taskset -c 7 or 15, one thread)
Chunk c of proc p: strategies from default_rng(9000*(p+1)+c); network seed replicate 0.
Output out3/p{p}_c{c}.npz (resumable).

Numbers kept per strategy (mean over sequences): mastered share, all-mastered share, work (connection uses, training
and every test question, failed attempts included), work per answer at the end (connections), hidden nodes, hidden
above the smallest known (lower bound: the largest single-skill minimum), shared nodes (hidden nodes whose silencing
breaks two or more mastered skills).

Ranking (never a sum of mastery and cost): mastery first, in tiers of TIER; within a tier,
  score A: least work;  score B: least work * 0.8 ** shared  (each node that two or more skills depend on cuts the
  effective work by a fifth). Both carry a reuse incentive: work charges every extra connection on every question.
"""
import sys, os, time, json
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import engine3, space3, seqs2, seqs3

OUT = os.path.join(HERE, 'out3')
os.makedirs(OUT, exist_ok=True)
TABLE = json.load(open(os.path.join(HERE, '..', 'tasks', 'smallest_networks_summary.json')))['n']
CAP = 300
TIER = 0.02
FOUND = seqs3.make_set(1, 3, [4, 4, 5, 6, 6, 8])          # found-on: six sequences of 4-8 three-input skills


def lower_bound(n_in, seq):
    if str(n_in) not in TABLE:
        return np.nan
    return max(TABLE[str(n_in)][str(x)]['hidden'] for x in seq)


def evaluate(G, S, cap=CAP, rep=0, keep_state=False):
    n = len(G['rate'])
    nS = len(S)
    o = {k: np.zeros((n, nS)) for k in ('frac', 'full', 'work', 'conn', 'hid', 'excess', 'shared', 'ex')}
    states = {}
    for si, (n_in, K, s, sd, rel, lab) in enumerate(S):
        Ys = np.stack([seqs2.Y_for(n_in, s)] * n)
        seeds = np.full(n, sd + 1000 * rep)
        r = engine3.run_batch(G, seqs2.X_for(n_in), Ys, seeds, cap=cap, keep_state=keep_state)
        o['frac'][:, si] = r.mastered.mean(1)
        o['full'][:, si] = r.mastered.all(1)
        o['work'][:, si] = r.work
        o['conn'][:, si] = r.conns
        o['hid'][:, si] = r.hidden
        o['excess'][:, si] = r.hidden - lower_bound(n_in, s)
        o['shared'][:, si] = r.shared
        o['ex'][:, si] = r.examples
        if keep_state:
            for i in range(n):
                states[(i, si)] = r.state[i]
    if keep_state:
        o['states'] = states
    return o


def summarize(o):
    r = dict(mastered=o['frac'].mean(1), all_share=o['full'].mean(1), work=np.exp(np.log(np.maximum(o['work'], 1)).mean(1)),
             conn=o['conn'].mean(1), hidden=o['hid'].mean(1), excess=np.nanmean(o['excess'], 1), shared=o['shared'].mean(1),
             examples=o['ex'].mean(1))
    return r


KEYS = ('mastered', 'all_share', 'work', 'conn', 'hidden', 'excess', 'shared', 'examples')


def rank_key(r, which):
    """Sort order (best first) for score 'A' or 'B'. Mastery tier first, then (effective) work."""
    tier = np.floor(r['mastered'] / TIER + 1e-9)
    w = r['work'] if which == 'A' else r['work'] * 0.8 ** r['shared']
    return np.lexsort((np.log(w), -tier))


def save(path, G, r):
    np.savez(path, **{f'g_{k}': np.asarray(v) for k, v in G.items()}, **{k: r[k] for k in KEYS})


def load(path):
    z = np.load(path)
    G = {k[2:]: z[k] for k in z.files if k.startswith('g_')}
    r = {k: z[k] for k in z.files if not k.startswith('g_')}
    return G, r


def main():
    proc, first, nch = (int(x) for x in sys.argv[1:4])
    size = int(sys.argv[4]) if len(sys.argv) > 4 else 500
    log = open(os.path.join(OUT, f'p{proc}.log'), 'a')
    for c in range(first, first + nch):
        path = os.path.join(OUT, f'p{proc}_c{c}.npz')
        if os.path.exists(path):
            continue
        rng = np.random.default_rng(9000 * (proc + 1) + c)
        G = space3.sample(rng, size)
        t0 = time.time()
        r = summarize(evaluate(G, FOUND))
        save(path, G, r)
        log.write(time.strftime('%H:%M:%S ') + f'chunk {c}: {size} in {time.time()-t0:.0f}s; mean mastered {r["mastered"].mean():.3f}; '
                  f'all-mastered>=0.99 {(r["mastered"] >= 0.99).mean():.3f}\n')
        log.flush()


if __name__ == '__main__':
    main()

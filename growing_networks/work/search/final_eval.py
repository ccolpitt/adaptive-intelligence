"""Held-back evaluation of what the search found.

Usage: final_eval.py [N_TOP] [N_RANDOM]       (run under taskset, after search.py)
Writes final_eval.json. Sets (all new sequences/seeds except FOUND):
  FOUND  the 8 sequences the search saw (selection-biased)
  FRESH2 new 2-input sequences from the same function pool as FOUND
  HELD2  2-input sequences from functions the search never saw (incl. xor)
  HELD3  random 3-input sequences (functions of more inputs than found on), cap 1000
Each set is run on 5 seed replicates.
"""
import sys, os, glob, json, time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import engine, space, seqs, search, reference
from search import make_set, evaluate

NTOP = int(sys.argv[1]) if len(sys.argv) > 1 else 100
NRAND = int(sys.argv[2]) if len(sys.argv) > 2 else 500
REPS = 5

G000 = dict(rate=0.5, init_scale=0.1, reuse=0, old_mode=0, r=0.1, P=2, grow_kind=1, deep=0, tgt_all=1,
            grow_scale=0.1, hmax=6, win=200, drop=0.01, thaw=0, freeze_f=1.0, prune=0)
G000_BIG = dict(G000, grow_scale=1.0, win=100)
PLAIN = dict(G000, grow_kind=0)


def reps(S):
    return [(a, b, c, d + 1000 * r) for r in range(REPS) for (a, b, c, d) in S]


SETS = {
    'FOUND': (search.FOUND, 600),
    'FRESH2': (make_set(50, seqs.POOL_A, 2), 600),
    'HELD2': (make_set(60, seqs.POOL_B, 2), 600),
    'HELD3': (make_set(70, None, 3), 1000),
}


def load_all():
    Gs, Ms, src = [], [], []
    for f in sorted(glob.glob(os.path.join(search.OUT, 'p*_*.npz'))):
        G, m = search.load(f)
        Gs.append(G)
        Ms.append(m)
        src += [os.path.basename(f).split('_')[1]] * len(m['fitness'])
    G = {k: np.concatenate([g[k] for g in Gs]) for k in Gs[0]}
    m = {k: np.concatenate([x[k] for x in Ms]) for k in Ms[0]}
    return G, m, np.array(src)


def net_from_state(st, n_in, K):
    from growing_networks.core.network import Network
    net = Network(n_in, K, output_squash='tanh')
    H = engine.HCAP
    slot_id = {}
    for s in range(H):
        if st['alive'][s]:
            slot_id[s] = net.add_node()
    outs = net.output_ids

    def nid(idx):
        if idx < n_in:
            return idx
        if idx < n_in + H:
            return slot_id[idx - n_in]
        return outs[idx - n_in - H]
    for s, i in slot_id.items():
        net.bias[net.index(i)] = st['bias_fix'][n_in + s] if 'bias_fix' in st else st['b'][n_in + s]
    for k in range(K):
        net.bias[net.index(outs[k])] = st['b'][n_in + H + k]
    N = st['W'].shape[0]
    for i in range(N):
        for j in range(N):
            if st['E'][i, j]:
                net.add_connection(nid(i), nid(j), float(st['W'][i, j]))
    return net


def main():
    t0 = time.time()
    G, m, src = load_all()
    n_all = len(m['fitness'])
    # unique genomes, ranked by found-on fitness
    keys = [tuple(G[k][i] for k in space.NAMES) for i in range(n_all)]
    seen, order = set(), []
    for i in np.argsort(-m['fitness']):
        if keys[i] in seen:
            continue
        seen.add(keys[i])
        order.append(i)
        if len(order) >= NTOP:
            break
    top = np.array(order)
    rng = np.random.default_rng(99)
    rand_idx = rng.choice(np.nonzero(src == 'rand')[0], NRAND, replace=False)
    rows = [G000, G000_BIG, PLAIN] + [space.row(G, i) for i in top] + [space.row(G, i) for i in rand_idx]
    names = ['g000', 'g000_big', 'plain'] + [f'top{r}' for r in range(len(top))] + [f'rand{r}' for r in range(len(rand_idx))]
    GG = space.from_rows(rows)
    out = {'n_strategies_searched': int(n_all), 'n_random_phase': int((src == 'rand').sum()),
           'n_breeding_phase': int((src == 'gen').sum()), 'sets': {}}
    res = {}
    for name, (S, cap) in SETS.items():
        mm = evaluate(GG, reps(S), cap=cap)
        res[name] = mm
        print(name, 'done', time.time() - t0, flush=True)
    n = len(rows)

    def summ(idx, setname):
        mm = res[setname]
        per_rep = lambda a: a.reshape(n, REPS, -1).mean(2)[idx]          # [len(idx), REPS]
        return {k: float(np.mean(per_rep(mm['frac_by_seq'] if k == 'mastered' else mm[k + '_by_seq'])))
                for k in ('mastered', 'ex', 'hid', 'con')} | {
            'all_tasks_mastered_share': float(np.mean((mm['frac_by_seq'].reshape(n, REPS, -1) == 1.0).mean(2)[idx]))}
    groups = {'g000': [0], 'g000_big_init': [1], 'plain_gradient': [2], 'top1': [3],
              'top10': list(range(3, 13)), f'top{len(top)}': list(range(3, 3 + len(top))),
              'random_sample': list(range(3 + len(top), n))}
    for s in SETS:
        out['sets'][s] = {g: summ(np.array(ix), s) for g, ix in groups.items()}
    # percentile of g000 and of top1 within the random sample, on held-back sets
    pct = {}
    for s in SETS:
        r = res[s]['frac_by_seq'].reshape(n, -1).mean(1)
        rs = r[3 + len(top):]
        pct[s] = {'g000_beats_share_of_random': float((r[0] > rs).mean()),
                  'top1_beats_share_of_random': float((r[3] > rs).mean()),
                  'top10_mean_beats_g000': float((r[3:13] > r[0]).mean())}
    out['percentiles'] = pct
    # per-seed-replicate lists for the registered prediction
    arms = {'search_best': {}, 'grow_when_stuck': {}}
    for arm, i in (('search_best', 3), ('grow_when_stuck', 0)):
        for s, key in (('HELD2', 'mastered_frac_held_2in'), ('HELD3', 'mastered_frac_held_3in')):
            arms[arm][key] = [float(x) for x in res[s]['frac_by_seq'][i].reshape(REPS, -1).mean(1)]
    out['registered_results'] = {'arms': arms}
    out['top_strategies'] = [dict(space.row(G, i), found_fitness=float(m['fitness'][i]),
                                  description=space.describe(space.row(G, i))) for i in top[:20]]
    # core re-score of top 5 + baseline on held-back sets (replicate 0)
    chk = []
    for label, i in (('g000', 0), ('top1', 3), ('top2', 4), ('top3', 5), ('top4', 6), ('top5', 7)):
        g1 = space.from_rows([rows[i]])
        for s in ('HELD2', 'HELD3'):
            S, cap = SETS[s]
            S0 = [x for x in S]
            mm = evaluate(g1, S0, cap=cap, keep_state=True)
            agree = tot = 0
            for si, (n_in, K, seq, sd) in enumerate(S0):
                st = mm['states'][(0, si)]
                net = net_from_state(st, n_in, K)
                core = reference.rescore(net, n_in, seq)
                eng = mm['frac_by_seq'][0, si]
                tot += 1
                agree += int(core.mean() == eng)
            chk.append({'strategy': label, 'set': s, 'trials': tot, 'core_agrees': agree})
    out['core_rescore'] = chk
    json.dump(out, open(os.path.join(HERE, sys.argv[3] if len(sys.argv) > 3 else 'final_eval.json'), 'w'), indent=1, default=float)
    print(json.dumps({k: out[k] for k in ('sets', 'percentiles', 'core_rescore')}, indent=1, default=float)[:6000])


if __name__ == '__main__':
    main()

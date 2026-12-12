"""Held-back comparison for round two (experiment s100). Run after search2.py has finished.
Usage: final2.py [N_TOP] [N_RANDOM] [OUTFILE]
Strategies: hand-written rules written in the family, the best found, a random sample.
Sets (5 seed replicates each; none was seen by the search):
  HB3  fresh 3-input sequences, same generators as the found-on exam, cap 300
  HB4  4-input sequences (never seen), cap 600
  HBX  unseen kinds, 3-input, cap 300: reversed related pairs, length-4 sequences, the shared-network quartet
"""
import sys, os, glob, json, time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import engine2, space2, seqs2, seqs_r2, search2, reference2

_A = sys.argv if __name__ == "__main__" else [sys.argv[0]]
NTOP = int(_A[1]) if len(_A) > 1 else 50
NRAND = int(_A[2]) if len(_A) > 2 else 200
OUTFILE = _A[3] if len(_A) > 3 else "final2.json"
REPS = 5

BASE = dict(rate=0.5, init_scale=0.1, reuse=0, old_mode=0, r=0.1, P=2, grow_kind=1, deep=0, tgt_all=1,
            grow_scale=0.1, hmax=6, win=200, drop=0.01, thaw=0, freeze_f=1.0, prune=0, grow_init=0, gate=0)
HAND = {
    'g000': dict(BASE),
    # growth gr008: new skill reads old nodes, freeze incoming of nodes an old skill depends on,
    # aligned new node when the correction is not rising (gr001, gr005)
    'growth_freeze_read': dict(BASE, reuse=1, freeze_f=0.0, grow_init=1, gate=1, win=50, tgt_all=0, hmax=6),
    # gr005: aligned start only, no reading of old nodes, no freezing
    'aligned_only': dict(BASE, grow_init=1, gate=1, win=50, tgt_all=0),
    # gr007 / l003 in its static form: aligned growth then remove unneeded nodes and weak connections
    'aligned_prune': dict(BASE, grow_init=1, gate=1, win=50, tgt_all=0, prune=2),
    'freeze_read_prune': dict(BASE, reuse=1, freeze_f=0.0, grow_init=1, gate=1, win=50, tgt_all=0, prune=1),
}


def round1_best():
    d = json.load(open(os.path.join(HERE, 'final_eval.json')))
    t = d['top_strategies'][0]
    row = {k: t[k] for k in space2.NAMES if k in t}
    row.setdefault('grow_init', 0)
    row.setdefault('gate', 0)
    return row


def sets():
    rev = []
    base = seqs_r2.make_set(31, 3, 6, 0, 0, 0)
    for (n_in, K, s, sd, rel, lab) in base:
        rev.append((n_in, K, tuple(reversed(s)), sd + 7, True, 'reversed ' + lab))
    k4 = []
    rng = np.random.default_rng(33)
    for q in range(4):
        s, lab = seqs_r2.related_chain(rng, 3)
        s = tuple(s) + (seqs_r2.random_seq(rng, 3, 1)[0],)
        if len(set(s)) == 4:
            k4.append((3, 4, s, 60_000 + q, True, lab + ' -> random'))
    sa = seqs_r2.num(3, lambda a, b, c: a == b)
    sb = seqs_r2.num(3, lambda a, b, c: b == c)
    sc = seqs_r2.num(3, lambda a, b, c: a == c)
    par = seqs_r2.num(3, lambda a, b, c: (a != b) != c)
    k4.append((3, 4, (sa, sb, sc, par), 60_010, False, 'same_ab, same_bc, same_ac, parity3'))
    return {
        'HB3': (seqs_r2.make_set(21, 3, 8, 3, 5, 3), 300),
        'HB4': (seqs_r2.make_set(22, 4, 6, 2, 4, 2), 600),
        'HBX': (rev + k4, 300),
    }


def with_rep(S, rep):
    return [(a, b, c, d + 1000 * rep, e, f) for (a, b, c, d, e, f) in S]


def load_all():
    Gs, Rs = [], []
    for f in sorted(glob.glob(os.path.join(search2.OUT, 'cap300_p*_c*.npz'))):
        G, r = search2.load(f)
        Gs.append(G)
        Rs.append(r)
    G = {k: np.concatenate([g[k] for g in Gs]) for k in Gs[0]}
    r = {k: np.concatenate([x[k] for x in Rs]) for k in Rs[0]}
    return G, r


def net_from_state(st, n_in, K):
    from growing_networks.core.network import Network
    net = Network(n_in, K, output_squash='tanh')
    H = engine2.HCAP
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
        net.bias[net.index(i)] = st['b'][n_in + s]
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
    G, r = load_all()
    n_all = len(r['fitness'])
    keys = [tuple(G[k][i] for k in space2.NAMES) for i in range(n_all)]
    seen, order = set(), []
    for i in np.argsort(-r['fitness']):
        if keys[i] in seen:
            continue
        seen.add(keys[i])
        order.append(i)
        if len(order) >= NTOP:
            break
    top = np.array(order)
    st2 = sorted(glob.glob(os.path.join(search2.OUT, 'stage2_p*.npz')))
    stage2_info = None
    if st2:
        zs = [np.load(f) for f in st2]
        cand = zs[0]['order']
        fresh = np.concatenate([z['fitness'] for z in zs], axis=0)       # [reps, N + hand]
        nc = len(cand)
        mean_fresh = fresh[:, :nc].mean(0)
        o2 = np.argsort(-mean_fresh)
        top = cand[o2][:NTOP]
        stage2_info = {'reps': int(fresh.shape[0]), 'candidates': int(nc),
                       'best_fresh_fitness': float(mean_fresh.max()),
                       'median_fresh_fitness_of_candidates': float(np.median(mean_fresh)),
                       'best_original_fitness': float(r['fitness'][cand].max()),
                       'median_original_fitness_of_candidates': float(np.median(r['fitness'][cand])),
                       'hand_rules_fresh_fitness': {k: float(fresh[:, nc + q].mean()) for q, k in enumerate(list(HAND) + ['round1_best'])},
                       'rank_correlation_original_vs_fresh': float(np.corrcoef(np.argsort(np.argsort(r['fitness'][cand])), np.argsort(np.argsort(mean_fresh)))[0, 1])}
    rng = np.random.default_rng(4242)
    ridx = rng.choice(n_all, NRAND, replace=False)
    rows, names = [], []
    for k, v in HAND.items():
        rows.append(v); names.append(k)
    rows.append(round1_best()); names.append('round1_best')
    rows.append(dict(round1_best(), reuse=1, freeze_f=0.0)); names.append('round1_best_plus_read_freeze')
    for q, i in enumerate(top):
        rows.append(space2.row(G, i)); names.append(f'top{q}')
    for q, i in enumerate(ridx):
        rows.append(space2.row(G, i)); names.append(f'rand{q}')
    GG = space2.from_rows(rows)
    n = len(rows)
    nh = len(HAND) + 2
    S_all = sets()
    out = {'n_searched': int(n_all), 'found_on_top_share_all_mastered_ge_0.9': float((r['all_share'] >= 0.9).mean()),
           'found_on_share_every_task_every_sequence': float((r['all_share'] == 1.0).mean()),
           'names': names[:nh + 3], 'sets': {}, 'raw': {}}
    res = {}
    for sname, (S, cap) in S_all.items():
        per = []
        for rep in range(REPS):
            o = search2.evaluate(GG, with_rep(S, rep), cap)
            per.append(search2.summarize(o, S))
        res[sname] = per
        print(sname, 'done', time.time() - t0, flush=True)
    groups = {nm: [i] for i, nm in enumerate(names[:nh + 3])}
    groups['top10_mean'] = list(range(nh, nh + 10))
    groups[f'top{len(top)}_mean'] = list(range(nh, nh + len(top)))
    groups['random_mean'] = list(range(nh + len(top), n))
    for sname in S_all:
        out['sets'][sname] = {}
        for gname, ix in groups.items():
            d = {}
            for k in ('mastered', 'all_share', 'ex', 'hidden', 'hidden_excess', 'conn_ratio', 'saving',
                      'related_last_mastered', 'scratch_last_mastered', 'fitness'):
                d[k] = float(np.nanmean([np.nanmean(res[sname][rep][k][ix]) for rep in range(REPS)]))
            out['sets'][sname][gname] = d
    # per-replicate lists for the registered prediction
    arms = {a: {} for a in ('search_best', 'round1_best', 'growth_freeze_read', 'g000')}
    idx = {'search_best': nh, 'round1_best': names.index('round1_best'),
           'growth_freeze_read': names.index('growth_freeze_read'), 'g000': names.index('g000')}
    for a, i in idx.items():
        for sname, key in (('HB3', 'hb3'), ('HB4', 'hb4')):
            arms[a][f'mastered_{key}'] = [float(res[sname][rep]['mastered'][i]) for rep in range(REPS)]
            arms[a][f'saving_{key}'] = [float(res[sname][rep]['saving'][i]) for rep in range(REPS)]
    out['registered_results'] = {'arms': arms}
    out['stage2'] = stage2_info
    # percentile of each named strategy among the random sample on HB3 (mean over replicates, fitness)
    pct = {}
    for sname in S_all:
        f = np.mean([res[sname][rep]['fitness'] for rep in range(REPS)], axis=0)
        rs = f[nh + len(top):]
        pct[sname] = {nm: float((f[i] > rs).mean()) for nm, i in idx.items()}
    out['beats_share_of_random_by_fitness'] = pct
    out['top_strategies'] = [dict(space2.row(G, i), found_fitness=float(r['fitness'][i]),
                                  description=space2.describe(space2.row(G, i)) +
                                  f"; start {'aligned' if G['grow_init'][i] else 'random'}; gate {int(G['gate'][i])}")
                             for i in top[:20]]
    # common choices among the best found vs random strategies
    common = {}
    for k in list(space2.CHOICES):
        vals = space2.CHOICES[k]
        common[k] = {str(v): [float(np.mean(np.asarray(G[k])[top] == v)),
                              float(np.mean(np.asarray(G[k]) == v))] for v in vals}
    out['common_top_vs_all'] = common
    # core re-score and node sharing on HB3 replicate 0
    chk, share = [], {}
    S, cap = S_all['HB3']
    S0 = with_rep(S, 0)
    for label in ['search_best', 'growth_freeze_read', 'round1_best', 'g000'] + ['top1', 'top2']:
        i = idx[label] if label in idx else names.index(label)
        g1 = space2.from_rows([rows[i]])
        o = search2.evaluate(g1, S0, cap, keep_state=True)
        agree = tot = 0
        for si, (n_in, K, seq, sd, rel, lab) in enumerate(S0):
            st = o['states'][(0, si)]
            net = net_from_state(st, n_in, K)
            core = reference2.rescore(net, n_in, seq)
            tot += 1
            agree += int(core.mean() == o['frac'][0, si])
        chk.append({'strategy': label, 'trials': tot, 'core_agrees': agree})
    out['core_rescore'] = chk
    for label in ['search_best', 'growth_freeze_read', 'round1_best'] + [f'top{q}' for q in range(1, 10)]:
        i = idx[label] if label in idx else names.index(label)
        g1 = space2.from_rows([rows[i]])
        o = search2.evaluate(g1, S0, cap, keep_state=True)
        shared = tot = 0
        reads_old = 0
        for si, (n_in, K, seq, sd, rel, lab) in enumerate(S0):
            st = o['states'][(0, si)]
            Hh, h0 = engine2.HCAP, n_in + engine2.HCAP
            tot += 1
            sh = False
            for j in range(Hh):
                if st['alive'][j]:
                    outs_fed = [k for k in range(K) if st['E'][n_in + j, h0 + k]]
                    if len(outs_fed) >= 2:
                        sh = True
            shared += sh
        share[label] = {'trials_with_a_hidden_node_feeding_two_or_more_tasks': shared, 'trials': tot}
    out['node_sharing_HB3_rep0'] = share
    json.dump(out, open(os.path.join(HERE, OUTFILE), 'w'), indent=1, default=float)
    print(json.dumps({k: out[k] for k in ('core_rescore', 'node_sharing_HB3_rep0', 'beats_share_of_random_by_fitness')}, indent=1)[:3000])
    for sname in S_all:
        print(sname)
        for g, d in out['sets'][sname].items():
            print(f"  {g:32s} " + ' '.join(f"{k}={d[k]:.3f}" for k in ('mastered', 'all_share', 'ex', 'hidden', 'hidden_excess', 'conn_ratio', 'saving')))


if __name__ == '__main__':
    main()

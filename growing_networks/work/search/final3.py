"""Held-back comparison for s200. Run after stage3.py. Usage: final3.py PART OUTFILE   (PART = a | b | all)
Part a: HB3 and WALL.  Part b: HB4 and SCALE.  Five network-seed replicates each; nothing here was seen by the search.
Each reported strategy's final networks on HB3 are rebuilt in the core Network and re-scored by the unmodified
core evaluator (reference2.rescore)."""
import sys, os, json, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import engine3, space3, search3, seqs3, stage3
import final2

REPS = 5
DEFAULTS = dict(upd=0, noise_sd=0.05, local=0, l_theta=1.0, l_age=50, l_idle=0.1, l_dep=0.3, l_remove=0, recycle=0)
HAND = {k: dict(v, **DEFAULTS) for k, v in final2.HAND.items() if k in ('g000', 'growth_freeze_read', 'freeze_read_prune')}
WALL_F = [90, 105, 75, 137, 22, 27, 97, 202, 100, 214, 111, 172]   # gr019's twelve three-input functions


def sets():
    return {
        'HB3': (seqs3.make_set(21, 3, [4, 5, 6, 6, 7, 8]), 300, 1),
        'WALL': ([(3, 1, (f,), 80_000 + q, False, f'gr019 f{f}') for q, f in enumerate(WALL_F)], 2000, 1),
        'HB4': (seqs3.make_set(22, 4, [4, 6, 8]), 600, 1),
        'SCALE': (seqs3.make_set(23, 4, [8, 8, 8]), 600, 2),
    }


def stage2_table():
    G, r1 = stage3.load_all()
    zs = [np.load(os.path.join(search3.OUT, f'stage3_p{p}.npz')) for p in (0, 1)]
    order = zs[0]['order']
    assert (zs[1]['order'] == order).all()
    r2 = {}
    for k in search3.KEYS:
        v = np.concatenate([z[k] for z in zs])          # [reps, n]
        r2[k] = np.exp(np.log(np.maximum(v, 1)).mean(0)) if k == 'work' else v.mean(0)
    return G, r1, order, r2, zs


def choose():
    G, r1, order, r2, zs = stage2_table()
    Gs = space3.take(G, order)
    arms = {}
    kA = search3.rank_key(r2, 'A')
    kB = search3.rank_key(r2, 'B')
    arms['top10_A'] = list(kA[:10])
    arms['top10_B'] = list(kB[:10])
    nb = np.nonzero(np.isin(Gs['upd'], (3, 4, 6)))[0]
    arms['best_no_backprop'] = [int(nb[search3.rank_key({k: v[nb] for k, v in r2.items()}, 'A')[0]])]
    lo = np.nonzero(Gs['local'] == 1)[0]
    arms['best_local'] = [int(lo[search3.rank_key({k: v[lo] for k, v in r2.items()}, 'A')[0]])]
    gl = np.nonzero((Gs['local'] == 0) & (Gs['upd'] == 0))[0]
    arms['best_global'] = [int(gl[search3.rank_key({k: v[gl] for k, v in r2.items()}, 'A')[0]])]
    for u in range(7):
        m = np.nonzero(Gs['upd'] == u)[0]
        if len(m):
            arms[f'best_upd{u}'] = [int(m[search3.rank_key({k: v[m] for k, v in r2.items()}, 'A')[0]])]
    for u in (3, 4, 6):
        m = np.nonzero(Gs['upd'] == u)[0]
        if len(m):
            arms[f'top5_upd{u}'] = [int(i) for i in m[search3.rank_key({k: v[m] for k, v in r2.items()}, 'A')[:5]]]
    lo5 = lo[search3.rank_key({k: v[lo] for k, v in r2.items()}, 'A')[:5]]
    gl5 = gl[search3.rank_key({k: v[gl] for k, v in r2.items()}, 'A')[:5]]
    arms['top5_local'] = [int(i) for i in lo5]
    arms['top5_global'] = [int(i) for i in gl5]
    return Gs, r2, arms


def rows_for(Gs, arms):
    uniq = sorted({i for v in arms.values() for i in v})
    rows = [space3.row(Gs, i) for i in uniq] + list(HAND.values())
    pos = {i: q for q, i in enumerate(uniq)}
    for q, k in enumerate(HAND):
        arms[k] = [('hand', q)]
    return rows, pos, len(uniq)


def net_from_state(st, n_in, K, H):
    from growing_networks.core.network import Network
    net = Network(n_in, K, output_squash='tanh')
    slot = {}
    for s in range(H):
        if st['alive'][s]:
            slot[s] = net.add_node()
    outs = net.output_ids

    def nid(i):
        return i if i < n_in else (slot[i - n_in] if i < n_in + H else outs[i - n_in - H])
    for s, i in slot.items():
        net.bias[net.index(i)] = st['b'][n_in + s]
    for k in range(K):
        net.bias[net.index(outs[k])] = st['b'][n_in + H + k]
    N = st['W'].shape[0]
    for i in range(N):
        for j in range(N):
            if st['E'][i, j]:
                net.add_connection(nid(i), nid(j), float(st['W'][i, j]))
    return net


def run_set(GG, S, cap, hmult, rescore_n=0):
    import reference2
    G2 = dict(GG)
    if hmult > 1:
        G2['hmax'] = np.minimum(np.asarray(GG['hmax']) * hmult, 16)
        engine3.HCAP = 16
    else:
        engine3.HCAP = 8
    per = []
    agree = [0, 0]
    for rep in range(REPS):
        keep = rescore_n > 0 and rep == 0
        o = search3.evaluate(G2, S, cap=cap, rep=rep, keep_state=keep)
        if keep:
            for i in range(rescore_n):
                for si, (n_in, K, s, sd, rel, lab) in enumerate(S):
                    net = net_from_state(o['states'][(i, si)], n_in, K, engine3.HCAP)
                    core = reference2.rescore(net, n_in, s)
                    eng = o['frac'][i, si]
                    agree[0] += int(abs(core.mean() - eng) < 1e-9)
                    agree[1] += 1
        per.append(search3.summarize(o))
    engine3.HCAP = 8
    return per, agree


def main():
    part = sys.argv[1]
    outfile = sys.argv[2]
    Gs, r2, arms = choose()
    rows, pos, nu = rows_for(Gs, arms)
    GG = space3.from_rows(rows)
    names = {'a': ['HB3', 'WALL'], 'b': ['HB4', 'SCALE'], 'all': ['HB3', 'WALL', 'HB4', 'SCALE']}[part]
    S_all = sets()
    res = {'arms': {}, 'agree_core': {}, 'strategies': [space3.row(GG, i) for i in range(len(rows))],
           'arm_index': {}, 'stage2': {}}
    for a, v in arms.items():
        res['arm_index'][a] = [pos[i] if not isinstance(i, tuple) else nu + i[1] for i in v]
        res['stage2'][a] = {k: [float(r2[k][i]) for i in v if not isinstance(i, tuple)] for k in search3.KEYS}
    t0 = time.time()
    for nm in names:
        S, cap, hm = S_all[nm]
        per, agree = run_set(GG, S, cap, hm, rescore_n=len(rows) if nm == 'HB3' else 0)
        res['agree_core'][nm] = agree
        for a, idx in res['arm_index'].items():
            d = res['arms'].setdefault(a, {})
            for k in search3.KEYS:
                d[f'{k}_{nm.lower()}'] = [float(np.mean(p[k][idx])) for p in per]
        print(nm, f'{time.time()-t0:.0f}s', 'core agreement', agree, flush=True)
        json.dump(res, open(os.path.join(HERE, outfile), 'w'), indent=1, default=float)
    print('done', flush=True)


if __name__ == '__main__':
    main()

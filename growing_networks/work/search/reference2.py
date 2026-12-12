"""One trial driven through the real core Network (slow, one at a time).
Used (a) to check engine.py gives the same answers and (b) to re-score final
networks with the unmodified core evaluator (`rescore`)."""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from growing_networks.core import evaluator, representations, tasks  # noqa: E402
from growing_networks.core.network import Network  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from engine2 import HCAP, RING, CONN_CAP, MC, GWIN, GRING, draw_noise  # noqa: E402
import seqs2 as seqs  # noqa: E402

REP = representations.SIGNED


def rescore(net, n_in, seq):
    """Score each task of the sequence with core evaluator.score on a view of
    the network that keeps only that task's output node."""
    d = net.to_dict()
    outs = [n for n in d['nodes'] if n['kind'] == 'out']
    res = []
    for k, number in enumerate(seq):
        keep = outs[k]['id']
        nodes = [n for n in d['nodes'] if n['kind'] != 'out' or n['id'] == keep]
        conns = [c for c in d['connections'] if c['to'] == keep or
                 next(n for n in d['nodes'] if n['id'] == c['to'])['kind'] != 'out']
        v = dict(d, n_outputs=1, nodes=nodes, connections=conns)
        view = Network.from_dict(v)
        task = tasks.boolean_function(n_in, number)
        res.append(evaluator.score(view, task, REP)['mastered'])
    return np.array(res)


def run(g, n_in, seq, seed, cap):
    K = len(seq)
    X = seqs.X_for(n_in)
    Y = seqs.Y_for(n_in, seq)                 # [K,C]
    C = X.shape[0]
    Z = draw_noise(seed, n_in, K)
    net = Network(n_in, K, output_squash='tanh')
    outs = net.output_ids
    slot_id = {}                              # creation index -> node id
    created = 0
    nconn = 0
    cur, son, last, t = 0, 0, 0, 0
    hist = np.zeros(RING)
    gh = np.zeros(GRING)
    tex = np.zeros(K, np.int64)
    examples = 0
    frozen = False
    sc = g['init_scale']
    for i in range(n_in):
        net.add_connection(i, outs[0], float(sc * Z['init'][0, i]))

    def alive_slots():
        return [s for s in range(created) if slot_id[s] in net.hidden_ids]

    def pos(node):
        return net.index(node)

    def mast_set(silence=()):
        o = net.run(X, silence=silence)
        m = ((o > 0) == (Y.T > 0)).all(0)
        return m & (np.arange(K) <= cur)

    def scale_p(src, dst, f):
        p = net.plasticity[net.index(src), net.index(dst)]
        net.change_plasticity(-(1 - f) * p, src=src, dst=dst)

    def scale_b(node, f):
        p = net.bias_plasticity[net.index(node)]
        net.change_plasticity(-(1 - f) * p, node=node)

    def freeze():
        f = g['freeze_f']
        if f >= 1.0:
            return
        base = net.run(X)[:, cur] > 0
        dep = []
        for s in alive_slots():
            o2 = net.run(X, silence=(slot_id[s],))[:, cur] > 0
            if (o2 != base).any():
                dep.append(s)
        for s in dep:
            nid = slot_id[s]
            for (a, b_, w, p) in net.connections():
                if a == nid or b_ == nid:
                    scale_p(a, b_, f)
            scale_b(nid, f)
        for (a, b_, w, p) in net.connections():
            if b_ == outs[cur]:
                scale_p(a, b_, f)
        scale_b(outs[cur], f)
        nonlocal frozen
        frozen = True

    def prune():
        lv = g['prune']
        if lv == 0:
            return
        base = mast_set()
        for s in alive_slots():
            m2 = mast_set(silence=(slot_id[s],))
            if (~base | m2).all():
                net.remove_node(slot_id[s])
        if lv >= 2:
            tried = set()
            for _ in range(6):
                best = None
                for (a, b_, w, p) in net.connections():
                    key = (abs(w), net.index(a), net.index(b_))
                    if (a, b_) in tried:
                        continue
                    if best is None or key < best[0]:
                        best = (key, a, b_, w)
                if best is None:
                    break
                _, a, b_, w = best
                tried.add((a, b_))
                i, j = net.index(a), net.index(b_)
                old = net.weight[i, j]
                net.weight[i, j] = 0.0
                m2 = mast_set()
                net.weight[i, j] = old
                if (~base | m2).all():
                    net.remove_connection(a, b_)

    def add_node(out_now=None):
        nonlocal created
        gi = created
        nid = net.add_node()
        slot_id[gi] = nid
        created += 1
        if g['grow_init']:
            resid = Y.T[:, cur] - out_now[:, cur]
            Zc = Z['cand'][gi]
            a = np.tanh(X @ Zc[:, :n_in].T + 0.5 * Zc[:, n_in][None, :])
            ac = a - a.mean(0)
            rc = resid - resid.mean()
            corr = (ac * rc[:, None]).sum(0) / (np.sqrt((ac ** 2).sum(0)) * np.sqrt((rc ** 2).sum()) + 1e-12)
            m = int(np.abs(corr).argmax())
            for i in range(n_in):
                net.add_connection(i, nid, float(Zc[m, i]))
            net.bias[net.index(nid)] = 0.5 * Zc[m, n_in]
            net.add_connection(nid, outs[cur], 0.1 * (1.0 if corr[m] >= 0 else -1.0))
            return
        sc_ = g['grow_scale']
        srcs = list(net.input_ids)
        if g['deep']:
            srcs += [slot_id[s] for s in range(gi) if slot_id[s] in net.hidden_ids]
        for i, sid in enumerate(srcs):
            slot = i if sid < n_in else n_in + [q for q in range(gi) if slot_id[q] == sid][0]
            net.add_connection(sid, nid, float(sc_ * Z['node'][gi, slot]))
        tg = range(cur + 1) if g['tgt_all'] else [cur]
        for k in tg:
            net.add_connection(nid, outs[k], float(sc_ * Z['node'][gi, n_in + HCAP + k]))

    def slot_of(node):
        if node < n_in:
            return node
        if node in outs:
            return n_in + HCAP + outs.index(node)
        return n_in + [q for q in range(created) if slot_id[q] == node][0]

    def add_pulled(gW):
        nonlocal nconn
        srcs = list(net.input_ids) + [slot_id[s] for s in alive_slots()]
        dsts = [slot_id[s] for s in alive_slots()] + [outs[k] for k in range(cur + 1)]
        best = None
        for a in srcs:
            for b_ in dsts:
                if slot_of(a) >= slot_of(b_) or net.has_connection(a, b_):
                    continue
                key = (-abs(gW[net.index(a), net.index(b_)]), slot_of(a), slot_of(b_))
                if best is None or key < best[0]:
                    best = (key, a, b_)
        if best is None:
            return False
        net.add_connection(best[1], best[2], 0.0)
        nconn += 1
        return True

    def thaw():
        nonlocal frozen
        for (a, b_, w, p) in net.connections():
            net.change_plasticity(1.0 - p, src=a, dst=b_)
        for node in net.node_id:
            if node >= n_in:
                net.change_plasticity(1.0 - net.bias_plasticity[net.index(node)], node=node)
        frozen = False

    def advance_intro():
        k = cur + 1
        for i in range(n_in):
            net.add_connection(i, outs[k], float(sc * Z['init'][k, i]))
        if g['reuse']:
            for s in alive_slots():
                net.add_connection(slot_id[s], outs[k], float(sc * Z['hid'][k, s]))

    while True:
        out = net.run(X)
        mast = ((out > 0) == (Y.T > 0)).all(0)
        frac = ((out > 0) == (Y.T > 0)).mean(0)
        ks = np.arange(K)
        old = ks < cur
        wt = np.zeros(K)
        wt[cur] = 1.0
        mode = g['old_mode']
        if mode == 1:
            wt[old] = g['r']
        elif mode == 2:
            wt[old & ~mast] = g['r']
        elif mode == 3:
            if son % g['P'] == 0:
                wt[old] = g['r']
        elif mode == 4:
            key = np.where(ks <= cur, frac - 1e-6 * (ks == cur), 9.0)
            wt = np.zeros(K)
            wt[key.argmin()] = 1.0
        diff = out - Y.T
        loss = 0.5 * (wt * (diff ** 2).sum(0) / C).sum()
        hist[t % RING] = loss
        ytgt = out - wt[None, :] * diff
        _, gW, gb = net.error_and_slopes(X, ytgt)
        notin = np.array([k != 'in' for k in net.kind])
        gn = np.sqrt(((gW * net.plasticity * net.exists) ** 2).sum() + ((gb * net.bias_plasticity * notin) ** 2).sum())
        gh[t % GRING] = gn
        ev = False
        fin = False
        adv = False
        if mast[cur] or son >= cap:
            tex[cur] = examples
        if mast[cur]:
            freeze()
            prune()
            ev = adv = True
        elif son >= cap:
            if cur == K - 1:
                prune()
            ev = adv = True
        if adv:
            if cur == K - 1:
                fin = True
            else:
                advance_intro()
                cur += 1
                son = 0
                last = t
        if not ev:
            if ((t - last) >= g['win'] and loss > (1 - g['drop']) * hist[(t - g['win']) % RING]
                    and (not g['gate'] or ((t - last) >= GWIN and gn <= 1.05 * gh[(t - GWIN) % GRING]))):
                if g['grow_kind'] > 0 or (g['thaw'] and frozen):
                    n_alive = len(alive_slots())
                    did = False
                    want_conn = g['grow_kind'] == 2 and n_alive >= 1 and nconn < CONN_CAP
                    if g['grow_kind'] in (1, 2) and not want_conn:
                        if n_alive < g['hmax'] and created < HCAP:
                            add_node(out)
                            did = True
                    elif want_conn:
                        did = add_pulled(gW)
                        if not did and n_alive < g['hmax'] and created < HCAP:
                            add_node(out)
                            did = True
                    if not did and g['thaw'] and frozen:
                        thaw()
                        did = True
                    if did:
                        last = t
                        ev = True
        if not ev:
            net.change_all(-g['rate'] * gW, -g['rate'] * gb)
            examples += C * int((wt > 0).sum())
        son += 1
        if fin:
            break
        t += 1
    final = ((net.run(X) > 0) == (Y.T > 0)).all(0)
    return dict(mastered=final, hidden=net.n_hidden, conns=net.n_connections,
                examples=examples, iters=t + 1, net=net, tex=tex,
                core_mastered=rescore(net, n_in, seq))

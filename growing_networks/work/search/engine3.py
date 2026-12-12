"""ROUND THREE copy of engine2 (engine2 untouched). Adds: work (connection uses), shared-node count at the end,
strength-update rules (upd), and a per-node local rule (local). Original docstring follows.

Batched engine: runs thousands of small growing networks at once.

One row of the batch = one trial = (strategy, task sequence, seed).
All rows in one batch share the number of inputs (n_in), the number of tasks
(K) and so the number of questions per task (C = 2**n_in).

The network rules are those of growing_networks/core/network.py (version 0.1):
tanh nodes, signed representation (True=+1, False=-1), error = half the squared
difference averaged over questions, one gradient step = change_all(-rate*slope).
The ONLY differences from the core object are (a) many networks are held in
padded arrays, (b) the random numbers come from pre-drawn standard normals
(`draw_noise`) so that `reference.py`, which drives the real core Network, can
reproduce a trial exactly. engine.py never imports or writes to core.

Strategy family: see STRATEGY.md in this folder.
"""
from __future__ import annotations

import numpy as np

HCAP = 8        # most hidden nodes ever created in one trial
RING = 512      # error history length (>= largest stall window)
CONN_CAP = 4    # most connections a "pull" strategy may add
MC = 32         # candidate directions for an "aligned" new node
GWIN = 25       # steps back for the "gradient not rising" gate
GRING = 64


def draw_noise(seed, n_in, K):
    """Standard normals used by a trial. Same call in engine and reference."""
    r = np.random.default_rng(seed)
    return dict(
        init=r.standard_normal((K, n_in)),
        hid=r.standard_normal((K, HCAP)),
        node=r.standard_normal((HCAP, n_in + HCAP + K)),
        cand=r.standard_normal((HCAP, MC, n_in + 1)),   # round two: appended last, earlier draws unchanged
    )


def forward(W, b, X, nin, H, silence=None, noise=None):
    B, N = b.shape
    C = X.shape[0]
    act = np.zeros((B, C, N))
    act[:, :, :nin] = X[None]
    for j in range(nin, nin + H):
        pre = np.matmul(act[:, :, :j], W[:, :j, j, None])[..., 0] + b[:, None, j]
        if noise is not None:
            pre = pre + noise[:, :, j]
        a = np.tanh(pre)
        if silence is not None:
            a = a * (~silence[:, None, j])
        act[:, :, j] = a
    h = nin + H
    pre = np.matmul(act[:, :, :h], W[:, :h, h:]) + b[:, None, h:]
    if noise is not None:
        pre = pre + noise[:, :, h:]
    act[:, :, h:] = np.tanh(pre)
    return act


def backward(W, act, Y, wt, nin, H, K):
    """dz for every node, given per-task loss weights wt [B,K]. Y is [B,C,K] +-1."""
    B, C, N = act.shape
    h = nin + H
    out = act[:, :, h:]
    dz = np.zeros_like(act)
    dz[:, :, h:] = wt[:, None, :] * (out - Y) / C * (1.0 - out * out)
    for j in range(h - 1, nin - 1, -1):
        d_act = np.matmul(dz[:, :, j + 1:], W[:, j, j + 1:, None])[..., 0]
        dz[:, :, j] = d_act * (1.0 - act[:, :, j] ** 2)
    gW = np.einsum('bci,bcj->bij', act, dz)
    gb = dz.sum(1)
    return gW, gb, dz


class Result:
    pass


def run_batch(G, X, Ys, seeds, cap, keep_state=False, compact_every=50):
    """G: dict of genome arrays (length B). X: [C,n_in] +-1. Ys: [B,K,C] +-1 targets.
    seeds: [B] ints. cap: iterations allowed per task. Returns Result."""
    B0 = len(seeds)
    C, nin = X.shape
    K = Ys.shape[1]
    H = HCAP
    N = nin + H + K
    h0 = nin + H
    noise = [draw_noise(int(s), nin, K) for s in seeds]
    Zi = np.stack([n['init'] for n in noise])
    Zh = np.stack([n['hid'] for n in noise])
    Zn = np.stack([n['node'] for n in noise])
    Zc = np.stack([n['cand'] for n in noise])
    Y = np.transpose(Ys, (0, 2, 1)).astype(float)         # [B,C,K]
    g = {k: np.asarray(v) for k, v in G.items()}
    ar = np.arange(B0)

    # state (indexed by current row; `orig` maps back)
    st = dict(
        W=np.zeros((B0, N, N)), E=np.zeros((B0, N, N), bool), Pw=np.zeros((B0, N, N)),
        b=np.zeros((B0, N)), Pb=np.zeros((B0, N)), alive=np.zeros((B0, H), bool),
        created=np.zeros(B0, int), nconn_added=np.zeros(B0, int),
        cur=np.zeros(B0, int), son=np.zeros(B0, int), last=np.zeros(B0, int),
        hist=np.zeros((B0, RING)), examples=np.zeros(B0, np.int64),
        frozen=np.zeros(B0, bool), orig=ar.copy(),
        gh=np.zeros((B0, GRING)), tex=np.zeros((B0, K), np.int64),
        work=np.zeros(B0), S=np.zeros((B0, N, N)), prv=np.zeros((B0, N, N)),
        Sb=np.zeros((B0, N)), prvb=np.zeros((B0, N)),
        born=np.zeros((B0, H), np.int64), fz=np.zeros((B0, H), bool), ofz=np.zeros((B0, K), bool),
        pf=np.zeros(B0), ps=np.zeros(B0),
    )
    st['S'][:] = (g['rate'] * 0.1)[:, None, None]
    st['Sb'][:] = (g['rate'] * 0.1)[:, None]
    rng = np.random.default_rng(int(np.sum(seeds)) % (2 ** 32))
    st['Pb'][:, h0:] = 1.0
    # task 0 output connected from inputs
    for i in range(nin):
        st['W'][:, i, h0] = g['init_scale'] * Zi[:, 0, i]
    st['E'][:, :nin, h0] = True
    st['Pw'][:, :nin, h0] = 1.0

    res = Result()
    res.mastered = np.zeros((B0, K), bool)
    res.hidden = np.zeros(B0, int)
    res.conns = np.zeros(B0, int)
    res.examples = np.zeros(B0, np.int64)
    res.iters = np.zeros(B0, int)
    res.tex = np.zeros((B0, K), np.int64)     # cumulative examples when each task ended
    res.finished = np.zeros(B0, bool)
    res.work = np.zeros(B0)
    res.shared = np.zeros(B0, int)
    res.ndep = np.zeros((B0, H), int)
    res.state = {} if keep_state else None
    ks = np.arange(K)
    t = 0
    maxT = K * cap + K + 5
    cols = {k: v for k, v in g.items()}

    def sub(idx):
        return {k: v[idx] for k, v in st.items()}

    while len(st['orig']) > 0 and t < maxT + 2:
        Bc = len(st['orig'])
        o = st['orig']
        gg = {k: v[o] for k, v in cols.items()}
        Yc = Y[o]
        W, b = st['W'], st['b']
        act = forward(W, b, X, nin, H)
        out = act[:, :, h0:]
        corr = (out > 0) == (Yc > 0)
        frac = corr.mean(1)                                   # [B,K]
        mast = frac == 1.0
        cur = st['cur']
        arc = np.arange(Bc)
        # ---- loss weights
        old = ks[None, :] < cur[:, None]
        wt = np.zeros((Bc, K))
        wt[arc, cur] = 1.0
        mode = gg['old_mode']
        r = gg['r'][:, None]
        m1 = (mode == 1)[:, None] & old
        wt = np.where(m1, r, wt)
        m2 = (mode == 2)[:, None] & old & ~mast
        wt = np.where(m2, r, wt)
        per = (st['son'] % gg['P']) == 0
        m3 = (mode == 3)[:, None] & old & per[:, None]
        wt = np.where(m3, r, wt)
        m4 = mode == 4
        if m4.any():
            intro = ks[None, :] <= cur[:, None]
            key = np.where(intro, frac - 1e-6 * (ks[None, :] == cur[:, None]), 9.0)
            am = key.argmin(1)
            w4 = np.zeros((Bc, K))
            w4[arc, am] = 1.0
            wt = np.where(m4[:, None], w4, wt)
        diff = out - Yc
        loss = 0.5 * (wt * (diff ** 2).sum(1) / C).sum(1)
        st['hist'][:, t % RING] = loss
        gW, gb, dz = backward(W, act, Yc, wt, nin, H, K)
        # ---- work: questions put to the network this step (training + reading old tasks) times connections in use
        nw = (wt > 0).sum(1)
        qs = C * np.maximum(nw, 1) + C * cur * np.isin(mode, (2, 4))
        qs = qs + C * np.isin(gg['upd'], (4, 5, 6))
        nconn = st['E'].sum((1, 2))
        st['work'] += qs * nconn
        gn = np.sqrt(((gW * st['Pw']) ** 2).sum((1, 2)) + ((gb * st['Pb']) ** 2).sum(1))
        st['gh'][:, t % GRING] = gn

        ev = np.zeros(Bc, bool)
        finish = np.zeros(Bc, bool)

        # ---- A: current task mastered
        curm = mast[arc, cur]
        iA = np.nonzero(curm)[0]
        if len(iA):
            iG = iA[gg['local'][iA] == 0]
            _freeze(st, gg, iG, X, nin, H, K, h0)
            _prune(st, gg, iG, X, Yc, nin, H, K, h0, ks)
            ev[iA] = True
        # ---- B: cap reached
        capd = (~ev) & (st['son'] >= cap)
        iB = np.nonzero(capd)[0]
        if len(iB):
            last = cur[iB] == K - 1
            if last.any():
                lg = iB[last]
                _prune(st, gg, lg[gg['local'][lg] == 0], X, Yc, nin, H, K, h0, ks)
            ev[iB] = True
        adv = np.zeros(Bc, bool)
        adv[iA] = True
        adv[iB] = True
        ia = np.nonzero(adv)[0]
        if len(ia):
            st['tex'][ia, cur[ia]] = st['examples'][ia]
        fin = adv & (cur == K - 1)
        mv = adv & ~fin
        iM = np.nonzero(mv)[0]
        if len(iM):
            _intro(st, gg, iM, Zi, Zh, o, nin, H, h0)
            st['pf'][iM] = 0.0
            st['ps'][iM] = 0.0
            st['cur'][iM] += 1
            st['son'][iM] = 0
            st['last'][iM] = t
        # ---- C: stall -> grow / thaw
        rest = np.nonzero(~ev)[0]
        if len(rest):
            Wn = gg['win'][rest]
            idxh = (t - Wn) % RING
            past = st['hist'][rest, idxh]
            stalled = ((t - st['last'][rest]) >= Wn) & (loss[rest] > (1 - gg['drop'][rest]) * past)
            gpast = st['gh'][rest, (t - GWIN) % GRING]
            gate_ok = (gg['gate'][rest] == 0) | ((t - st['last'][rest] >= GWIN) & (gn[rest] <= 1.05 * gpast))
            stalled = stalled & gate_ok & (gg['local'][rest] == 0)
            iS = rest[stalled]
            iS = iS[(gg['grow_kind'][iS] > 0) | ((gg['thaw'][iS] > 0) & st['frozen'][iS])]
            if len(iS):
                ok = _grow(st, gg, iS, gW, Zn, Zc, o, nin, H, K, h0, t, X, Yc, out)
                ev[iS[ok]] = True
        # ---- C2: the one local rule, applied at every unit every LOC steps
        iL = np.nonzero((~ev) & (gg['local'] == 1))[0]
        if len(iL):
            pull = np.sqrt(((gW[iL, :, :][np.arange(len(iL)), :, h0 + cur[iL]] * st['Pw'][iL][np.arange(len(iL)), :, h0 + cur[iL]]) ** 2).sum(1))
            fresh = st['son'][iL] == 0
            st['pf'][iL] = np.where(fresh, pull, 0.8 * st['pf'][iL] + 0.2 * pull)
            st['ps'][iL] = np.where(fresh, pull, 0.98 * st['ps'][iL] + 0.02 * pull)
            due = iL if t % LOC == 0 else iL[:0]
            if len(due):
                _local_rule(st, gg, due, act, mast, W, nin, H, K, h0, t, Zn, Zc, o, X, Yc, out)
                ev[due[st['last'][due] == t]] = True
        # ---- D: train
        train = ~ev
        n_tr = np.nonzero(train)[0]
        if len(n_tr):
            _update(st, gg, n_tr, gW, gb, act, wt, Yc, X, nin, H, h0, rng)
            st['examples'][n_tr] += C * (wt[n_tr] > 0).sum(1)
        st['son'] += 1
        # ---- finish bookkeeping
        iF = np.nonzero(fin)[0]
        if len(iF):
            a2 = forward(st['W'][iF], st['b'][iF], X, nin, H)
            c2 = ((a2[:, :, h0:] > 0) == (Yc[iF] > 0)).all(1)
            oo = st['orig'][iF]
            res.mastered[oo] = c2
            res.hidden[oo] = st['alive'][iF].sum(1)
            res.conns[oo] = st['E'][iF].sum((1, 2))
            res.examples[oo] = st['examples'][iF]
            res.tex[oo] = st['tex'][iF]
            res.iters[oo] = t + 1
            res.work[oo] = st['work'][iF]
            Wf, bf = st['W'][iF], st['b'][iF]
            m0 = c2
            for j in range(H):
                S_ = np.zeros(bf.shape, bool)
                S_[:, nin + j] = True
                a3 = forward(Wf, bf, X, nin, H, silence=S_)
                flip = ((a3[:, :, h0:] > 0) != (a2[:, :, h0:] > 0)).any(1) & m0
                res.ndep[oo, j] = np.where(st['alive'][iF, j], flip.sum(1), 0)
            res.shared[oo] = (res.ndep[oo] >= 2).sum(1)
            res.finished[oo] = True
            if keep_state:
                for q, ii in enumerate(iF):
                    res.state[int(oo[q])] = dict(W=st['W'][ii].copy(), E=st['E'][ii].copy(),
                                                 b=st['b'][ii].copy(), alive=st['alive'][ii].copy(),
                                                 Pw=st['Pw'][ii].copy())
            keep = np.nonzero(~fin)[0]
            for k in list(st):
                st[k] = st[k][keep]
        t += 1
    return res


# ------------------------------------------------------------------ events
def _intro(st, gg, idx, Zi, Zh, o, nin, H, h0):
    k = st['cur'][idx] + 1
    oo = st['orig'][idx]
    col = h0 + k
    for q, ii in enumerate(idx):
        c = col[q]
        sc = gg['init_scale'][ii]
        for i in range(nin):
            st['W'][ii, i, c] = sc * Zi[oo[q], k[q], i]
            st['E'][ii, i, c] = True
            st['Pw'][ii, i, c] = 1.0
        if gg['reuse'][ii]:
            for j in range(H):
                if st['alive'][ii, j]:
                    st['W'][ii, nin + j, c] = sc * Zh[oo[q], k[q], j]
                    st['E'][ii, nin + j, c] = True
                    st['Pw'][ii, nin + j, c] = 1.0


def _freeze(st, gg, idx, X, nin, H, K, h0):
    f = gg['freeze_f'][idx]
    sel = idx[f < 1.0]
    if len(sel) == 0:
        return
    st['work'][sel] += 2 * st['alive'][sel].sum(1) * X.shape[0] * st['E'][sel].sum((1, 2))
    k = st['cur'][sel]
    fs = gg['freeze_f'][sel]
    W, b = st['W'][sel], st['b'][sel]
    Ysel = None
    # which hidden nodes does the current task need? (silence one at a time)
    dep = np.zeros((len(sel), H), bool)
    for j in range(H):
        al = st['alive'][sel, j]
        if not al.any():
            continue
        S = np.zeros(b.shape, bool)
        S[:, nin + j] = True
        a2 = forward(W, b, X, nin, H, silence=S)
        a0 = forward(W, b, X, nin, H)
        o2 = a2[np.arange(len(sel)), :, h0 + k]
        o0 = a0[np.arange(len(sel)), :, h0 + k]
        dep[:, j] = al & (((o2 > 0) != (o0 > 0)).any(1))
    Pw, Pb = st['Pw'][sel], st['Pb'][sel]
    for j in range(H):
        d = dep[:, j]
        if d.any():
            s = nin + j
            fac = np.where(d, fs, 1.0)
            Pw[:, s, :] *= fac[:, None]
            Pw[:, :, s] *= fac[:, None]
            Pb[:, s] *= fac
    ar = np.arange(len(sel))
    Pw[ar, :, h0 + k] *= fs[:, None]
    Pb[ar, h0 + k] *= fs
    st['Pw'][sel] = Pw
    st['Pb'][sel] = Pb
    st['frozen'][sel] = True


def _mast_set(W, b, X, Yc, nin, H, h0, ks, cur, silence=None):
    a = forward(W, b, X, nin, H, silence=silence)
    m = ((a[:, :, h0:] > 0) == (Yc > 0)).all(1)
    return m & (ks[None, :] <= cur[:, None])


def _prune(st, gg, idx, X, Yc, nin, H, K, h0, ks):
    lvl = gg['prune'][idx]
    sel = idx[lvl > 0]
    if len(sel) == 0:
        return
    lv = gg['prune'][sel]
    st['work'][sel] += (st['alive'][sel].sum(1) + 6 * (lv >= 2)) * X.shape[0] * st['E'][sel].sum((1, 2))
    cur = st['cur'][sel]
    W, b = st['W'][sel].copy(), st['b'][sel].copy()
    E, Pw, Pb = st['E'][sel].copy(), st['Pw'][sel].copy(), st['Pb'][sel].copy()
    alive = st['alive'][sel].copy()
    Ys = Yc[sel]
    base = _mast_set(W, b, X, Ys, nin, H, h0, ks, cur)
    for j in range(H):
        s = nin + j
        cand = alive[:, j]
        if not cand.any():
            continue
        S = np.zeros(b.shape, bool)
        S[:, s] = True
        m2 = _mast_set(W, b, X, Ys, nin, H, h0, ks, cur, silence=S)
        ok = cand & (~base | m2).all(1)
        if ok.any():
            W[ok, s, :] = 0.0
            W[ok, :, s] = 0.0
            E[ok, s, :] = False
            E[ok, :, s] = False
            Pw[ok, s, :] = 0.0
            Pw[ok, :, s] = 0.0
            b[ok, s] = 0.0
            Pb[ok, s] = 0.0
            alive[ok, j] = False
    two = lv >= 2
    if two.any():
        tried = np.zeros(E.shape, bool)
        ar = np.arange(len(sel))
        for _ in range(6):
            mag = np.where(E & ~tried, np.abs(W), np.inf).reshape(len(sel), -1)
            am = mag.argmin(1)
            has = np.isfinite(mag[ar, am]) & two
            if not has.any():
                break
            i_, j_ = np.divmod(am, W.shape[1])
            W2 = W.copy()
            W2[ar[has], i_[has], j_[has]] = 0.0
            m2 = _mast_set(W2, b, X, Ys, nin, H, h0, ks, cur)
            ok = has & (~base | m2).all(1)
            tried[ar[has], i_[has], j_[has]] = True
            if ok.any():
                W[ar[ok], i_[ok], j_[ok]] = 0.0
                E[ar[ok], i_[ok], j_[ok]] = False
                Pw[ar[ok], i_[ok], j_[ok]] = 0.0
    st['W'][sel], st['b'][sel], st['E'][sel] = W, b, E
    st['Pw'][sel], st['Pb'][sel], st['alive'][sel] = Pw, Pb, alive


def _grow(st, gg, idx, gW, Zn, Zc, o, nin, H, K, h0, t, X, Yc, out):
    """Returns bool array: did the stall produce an event."""
    ok = np.zeros(len(idx), bool)
    for q, ii in enumerate(idx):
        kind = gg['grow_kind'][ii]
        n_alive = int(st['alive'][ii].sum())
        did = False
        want_conn = False
        if kind == 2 and n_alive >= 1 and st['nconn_added'][ii] < CONN_CAP:
            want_conn = True
        if kind in (1, 2) and not want_conn:
            if n_alive < gg['hmax'][ii] and st['created'][ii] < H:
                _add_node(st, gg, ii, Zn[o[ii]], nin, H, K, h0, Zc[o[ii]], X, Yc[ii], out[ii])
                did = True
        elif want_conn:
            did = _add_pulled_conn(st, ii, gW[ii], nin, H, K, h0)
            if not did and n_alive < gg['hmax'][ii] and st['created'][ii] < H:
                _add_node(st, gg, ii, Zn[o[ii]], nin, H, K, h0, Zc[o[ii]], X, Yc[ii], out[ii])
                did = True
        if not did and gg['thaw'][ii] and st['frozen'][ii]:
            st['Pw'][ii] = np.where(st['E'][ii], 1.0, 0.0)
            pb = np.zeros(st['Pb'][ii].shape)
            pb[nin:] = 1.0
            ha = np.zeros(H, bool)
            ha[:] = st['alive'][ii]
            pb[nin:nin + H] = ha
            st['Pb'][ii] = pb
            st['frozen'][ii] = False
            did = True
        if did:
            st['last'][ii] = t
        ok[q] = did
    return ok


def _add_node(st, gg, ii, Z, nin, H, K, h0, Zc=None, X=None, Yi=None, outi=None, slot=None):
    if slot is None:
        gi = st['created'][ii]
        st['created'][ii] += 1
    else:
        gi = slot
        s0 = nin + gi
        st['W'][ii, s0, :] = 0.0
        st['W'][ii, :, s0] = 0.0
        st['E'][ii, s0, :] = False
        st['E'][ii, :, s0] = False
        st['Pw'][ii, s0, :] = 0.0
        st['Pw'][ii, :, s0] = 0.0
        st['b'][ii, s0] = 0.0
        st['fz'][ii, gi] = False
    s = nin + gi
    st['born'][ii, gi] = st['last'][ii]
    st['alive'][ii, gi] = True
    st['Pb'][ii, s] = 1.0
    if gg['grow_init'][ii] == 1:
        # aligned start: of MC random directions pick the one whose output correlates most
        # with the remaining error of the current task; outgoing strength +-0.1.
        cur = st['cur'][ii]
        resid = Yi[:, cur] - outi[:, cur]
        a = np.tanh(X @ Zc[gi][:, :nin].T + 0.5 * Zc[gi][:, nin][None, :])        # [C,MC]
        ac = a - a.mean(0)
        rc = resid - resid.mean()
        corr = (ac * rc[:, None]).sum(0) / (np.sqrt((ac ** 2).sum(0)) * np.sqrt((rc ** 2).sum()) + 1e-12)
        m = int(np.abs(corr).argmax())
        for i in range(nin):
            st['W'][ii, i, s] = Zc[gi][m, i]
            st['E'][ii, i, s] = True
            st['Pw'][ii, i, s] = 1.0
        st['b'][ii, s] = 0.5 * Zc[gi][m, nin]
        st['W'][ii, s, h0 + cur] = 0.1 * (1.0 if corr[m] >= 0 else -1.0)
        st['E'][ii, s, h0 + cur] = True
        st['Pw'][ii, s, h0 + cur] = 1.0
        return
    sc = gg['grow_scale'][ii]
    srcs = list(range(nin))
    if gg['deep'][ii]:
        srcs += [nin + j for j in range(gi) if st['alive'][ii, j]]
    for i in srcs:
        st['W'][ii, i, s] = sc * Z[gi, i]
        st['E'][ii, i, s] = True
        st['Pw'][ii, i, s] = 1.0
    cur = st['cur'][ii]
    tg = range(cur + 1) if gg['tgt_all'][ii] else [cur]
    for k in tg:
        st['W'][ii, s, h0 + k] = sc * Z[gi, nin + H + k]
        st['E'][ii, s, h0 + k] = True
        st['Pw'][ii, s, h0 + k] = 1.0


def _allowed(st, ii, nin, H, K, h0):
    N = nin + H + K
    srcs = np.zeros(N, bool)
    srcs[:nin] = True
    srcs[nin:nin + H] = st['alive'][ii]
    dsts = np.zeros(N, bool)
    dsts[nin:nin + H] = st['alive'][ii]
    dsts[h0:h0 + st['cur'][ii] + 1] = True
    A = srcs[:, None] & dsts[None, :] & ~st['E'][ii]
    A &= np.triu(np.ones((N, N), bool), 1)
    return A


def _add_pulled_conn(st, ii, gW, nin, H, K, h0):
    A = _allowed(st, ii, nin, H, K, h0)
    if not A.any():
        return False
    mag = np.where(A, np.abs(gW), -1.0)
    i, j = np.unravel_index(mag.argmax(), mag.shape)
    st['E'][ii, i, j] = True
    st['W'][ii, i, j] = 0.0
    st['Pw'][ii, i, j] = 1.0
    st['nconn_added'][ii] += 1
    return True


LOC = 5   # the local rule is applied at every unit once in LOC steps


def _np_est(st, gg, idx, act, wt, Yc, X, nin, H, h0, rng, hidden_only):
    """Node perturbation: noise on the sum going into each unit; the change in each question's error, times that noise
    times the activity at the source end, estimates the pull. No error is passed back."""
    W, b = st['W'][idx], st['b'][idx]
    B, C, N = act[idx].shape
    sd = gg['noise_sd'][idx][:, None, None]
    xi = rng.standard_normal((B, C, N)) * sd
    xi[:, :, :nin] = 0.0
    if hidden_only:
        xi[:, :, h0:] = 0.0
    a2 = forward(W, b, X, nin, H, noise=xi)
    w_ = wt[idx][:, None, :]
    l0 = 0.5 * (w_ * (act[idx][:, :, h0:] - Yc[idx]) ** 2).sum(2)
    l2 = 0.5 * (w_ * (a2[:, :, h0:] - Yc[idx]) ** 2).sum(2)
    z = xi * (l2 - l0)[:, :, None]
    gWe = np.einsum('bci,bcj->bij', act[idx], z) / (C * sd ** 2)
    gbe = z.sum(1) / (C * sd[:, :, 0] ** 2)
    return gWe, gbe


def _update(st, gg, idx, gW, gb, act, wt, Yc, X, nin, H, h0, rng):
    u = gg['upd'][idx]
    rate = gg['rate'][idx]
    Pw, Pb = st['Pw'][idx], st['Pb'][idx]
    dW = np.zeros_like(Pw)
    db = np.zeros_like(Pb)
    g = gW[idx] * Pw
    gbb = gb[idx] * Pb
    m = u == 0
    dW[m] = rate[m, None, None] * g[m]
    db[m] = rate[m, None] * gbb[m]
    m = u == 1                                   # a step size for every connection, kept from step to step
    if m.any():
        sg, sb = np.sign(g[m]), np.sign(gbb[m])
        S, prv = st['S'][idx][m], st['prv'][idx][m]
        Sb, prb = st['Sb'][idx][m], st['prvb'][idx][m]
        S = np.clip(S * np.where(sg * prv > 0, 1.2, np.where(sg * prv < 0, 0.5, 1.0)), 1e-4, 1.0)
        Sb = np.clip(Sb * np.where(sb * prb > 0, 1.2, np.where(sb * prb < 0, 0.5, 1.0)), 1e-4, 1.0)
        dW[m] = S * sg * (Pw[m] > 0)
        db[m] = Sb * sb * (Pb[m] > 0)
        ii = idx[m]
        st['S'][ii], st['prv'][ii], st['Sb'][ii], st['prvb'][ii] = S, sg, Sb, sb
    m = u == 2                                   # direction of the pull only, fixed step
    dW[m] = 0.1 * rate[m, None, None] * np.sign(g[m])
    db[m] = 0.1 * rate[m, None] * np.sign(gbb[m])
    m = (u == 3) | (u == 4) | (u == 5)           # error at the output end only: delta rule on output connections
    if m.any():
        dW[m, :, h0:] = rate[m, None, None] * g[m][:, :, h0:]
        db[m, h0:] = rate[m, None] * gbb[m][:, h0:]
    m = u == 5                                   # plus: hidden connections follow half gradient, half perturbation
    if m.any():
        dW[m, :, :h0] = rate[m, None, None] * 0.5 * g[m][:, :, :h0]
        db[m, :h0] = rate[m, None] * 0.5 * gbb[m][:, :h0]
    for kind in (4, 5, 6):
        m = u == kind
        if m.any():
            ii = idx[m]
            gWe, gbe = _np_est(st, gg, ii, act, wt, Yc, X, nin, H, h0, rng, hidden_only=(kind != 6))
            gWe, gbe = gWe * Pw[m], gbe * Pb[m]
            if kind == 4:
                dW[m, :, :h0] = rate[m, None, None] * gWe[:, :, :h0]
                db[m, :h0] = rate[m, None] * gbe[:, :h0]
            elif kind == 5:
                dW[m, :, :h0] += rate[m, None, None] * 0.5 * gWe[:, :, :h0]
                db[m, :h0] += rate[m, None] * 0.5 * gbe[:, :h0]
            else:
                dW[m] = rate[m, None, None] * gWe
                db[m] = rate[m, None] * gbe
    st['W'][idx] -= dW
    st['b'][idx] -= db


def _local_rule(st, gg, due, act, mast, W, nin, H, K, h0, t, Zn, Zc, o, X, Yc, out):
    ks = np.arange(K)
    for ii in due:
        cur = st['cur'][ii]
        f = gg['freeze_f'][ii]
        dep_thr = gg['l_dep'][ii]
        old_m = mast[ii] & (ks < cur)
        alive = st['alive'][ii]
        outw = np.abs(st['W'][ii][nin:nin + H][:, h0:h0 + K])
        dep = (outw * old_m[None, :]).max(1) >= dep_thr if old_m.any() else np.zeros(H, bool)
        ostd = act[ii][:, nin:nin + H].std(0)
        age = t - st['born'][ii]
        if f < 1.0:
            for j in range(H):
                if alive[j] and dep[j] and not st['fz'][ii, j]:
                    s = nin + j
                    st['Pw'][ii, s, :] *= f
                    st['Pw'][ii, :, s] *= f
                    st['Pb'][ii, s] *= f
                    st['fz'][ii, j] = True
            for k in range(cur):
                if old_m[k] and not st['ofz'][ii, k]:
                    st['Pw'][ii, :, h0 + k] *= f
                    st['Pb'][ii, h0 + k] *= f
                    st['ofz'][ii, k] = True
        idle = alive & ~dep & ~st['fz'][ii] & (np.abs(st['W'][ii][nin:nin + H, h0 + cur]) < dep_thr)
        if gg['l_remove'][ii]:
            for j in range(H):
                if idle[j] and ostd[j] < gg['l_idle'][ii] and age[j] >= gg['l_age'][ii]:
                    s = nin + j
                    st['W'][ii, s, :] = 0.0
                    st['W'][ii, :, s] = 0.0
                    st['E'][ii, s, :] = False
                    st['E'][ii, :, s] = False
                    st['Pw'][ii, s, :] = 0.0
                    st['Pw'][ii, :, s] = 0.0
                    st['b'][ii, s] = 0.0
                    st['Pb'][ii, s] = 0.0
                    st['alive'][ii, j] = False
                    idle[j] = False
        unit_ok = mast[ii, cur]
        stalled = (not unit_ok) and (t - st['last'][ii] >= gg['l_age'][ii]) and (st['pf'][ii] >= gg['l_theta'][ii] * st['ps'][ii])
        if stalled:
            did = False
            if gg['recycle'][ii]:
                cand = np.nonzero(idle)[0]
                if len(cand):
                    _add_node(st, gg, ii, Zn[o[ii]], nin, H, K, h0, Zc[o[ii]], X, Yc[ii], out[ii], slot=int(cand[0]))
                    did = True
            if not did and st['alive'][ii].sum() < gg['hmax'][ii] and st['created'][ii] < H:
                _add_node(st, gg, ii, Zn[o[ii]], nin, H, K, h0, Zc[o[ii]], X, Yc[ii], out[ii])
                did = True
            if did:
                st['last'][ii] = t
                st['pf'][ii] = 0.0
                st['ps'][ii] = 0.0

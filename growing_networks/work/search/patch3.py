import re
s = open('engine3.py').read()
def rep(old, new, count=1):
    global s
    assert s.count(old) == count, (old, s.count(old))
    s = s.replace(old, new)

rep('"""Batched engine:', '"""ROUND THREE copy of engine2 (engine2 untouched). Adds: work (connection uses), shared-node count at the end,\nstrength-update rules (upd), and a per-node local rule (local). Original docstring follows.\n\nBatched engine:')
# forward with noise
rep('''def forward(W, b, X, nin, H, silence=None):
    B, N = b.shape''', '''def forward(W, b, X, nin, H, silence=None, noise=None):
    B, N = b.shape''')
rep('''        pre = np.matmul(act[:, :, :j], W[:, :j, j, None])[..., 0] + b[:, None, j]
''', '''        pre = np.matmul(act[:, :, :j], W[:, :j, j, None])[..., 0] + b[:, None, j]
        if noise is not None:
            pre = pre + noise[:, :, j]
''')
rep('''    act[:, :, h:] = np.tanh(np.matmul(act[:, :, :h], W[:, :h, h:]) + b[:, None, h:])
    return act''', '''    pre = np.matmul(act[:, :, :h], W[:, :h, h:]) + b[:, None, h:]
    if noise is not None:
        pre = pre + noise[:, :, h:]
    act[:, :, h:] = np.tanh(pre)
    return act''')
rep('''    gW = np.einsum('bci,bcj->bij', act, dz)
    gb = dz.sum(1)
    return gW, gb''', '''    gW = np.einsum('bci,bcj->bij', act, dz)
    gb = dz.sum(1)
    return gW, gb, dz''')
# state
rep('''        gh=np.zeros((B0, GRING)), tex=np.zeros((B0, K), np.int64),
    )''', '''        gh=np.zeros((B0, GRING)), tex=np.zeros((B0, K), np.int64),
        work=np.zeros(B0), S=np.zeros((B0, N, N)), prv=np.zeros((B0, N, N)),
        Sb=np.zeros((B0, N)), prvb=np.zeros((B0, N)),
        born=np.zeros((B0, H), np.int64), fz=np.zeros((B0, H), bool), ofz=np.zeros((B0, K), bool),
        pf=np.zeros(B0), ps=np.zeros(B0),
    )
    st['S'][:] = (g['rate'] * 0.1)[:, None, None]
    st['Sb'][:] = (g['rate'] * 0.1)[:, None]
    rng = np.random.default_rng(int(np.sum(seeds)) % (2 ** 32))''')
rep('''    res.finished = np.zeros(B0, bool)''', '''    res.finished = np.zeros(B0, bool)
    res.work = np.zeros(B0)
    res.shared = np.zeros(B0, int)
    res.ndep = np.zeros((B0, H), int)''')
rep('''        gW, gb = backward(W, act, Yc, wt, nin, H, K)
        gn =''', '''        gW, gb, dz = backward(W, act, Yc, wt, nin, H, K)
        # ---- work: questions put to the network this step (training + reading old tasks) times connections in use
        nw = (wt > 0).sum(1)
        qs = C * np.maximum(nw, 1) + C * cur * np.isin(mode, (2, 4))
        qs = qs + C * np.isin(gg['upd'], (4, 5, 6))
        nconn = st['E'].sum((1, 2))
        st['work'] += qs * nconn
        gn =''')
# freeze/prune only non-local rows
rep('''        iA = np.nonzero(curm)[0]
        if len(iA):
            _freeze(st, gg, iA, X, nin, H, K, h0)
            _prune(st, gg, iA, X, Yc, nin, H, K, h0, ks)
            ev[iA] = True''', '''        iA = np.nonzero(curm)[0]
        if len(iA):
            iG = iA[gg['local'][iA] == 0]
            _freeze(st, gg, iG, X, nin, H, K, h0)
            _prune(st, gg, iG, X, Yc, nin, H, K, h0, ks)
            ev[iA] = True''')
rep('''            if last.any():
                _prune(st, gg, iB[last], X, Yc, nin, H, K, h0, ks)''', '''            if last.any():
                lg = iB[last]
                _prune(st, gg, lg[gg['local'][lg] == 0], X, Yc, nin, H, K, h0, ks)''')
# intro: reset pull emas
rep('''            _intro(st, gg, iM, Zi, Zh, o, nin, H, h0)''', '''            _intro(st, gg, iM, Zi, Zh, o, nin, H, h0)
            st['pf'][iM] = 0.0
            st['ps'][iM] = 0.0''')
# stall: only global rows; local block
rep('''            stalled = stalled & gate_ok
            iS = rest[stalled]''', '''            stalled = stalled & gate_ok & (gg['local'][rest] == 0)
            iS = rest[stalled]''')
rep('''        # ---- D: train
        train = ~ev''', '''        # ---- C2: the one local rule, applied at every unit every LOC steps
        iL = np.nonzero((~ev) & (gg['local'] == 1))[0]
        if len(iL):
            pull = np.sqrt(((gW[iL, :, :][np.arange(len(iL)), :, h0 + cur[iL]] * st['Pw'][iL][np.arange(len(iL)), :, h0 + cur[iL]]) ** 2).sum(1))
            fresh = st['son'][iL] == 0
            st['pf'][iL] = np.where(fresh, pull, 0.8 * st['pf'][iL] + 0.2 * pull)
            st['ps'][iL] = np.where(fresh, pull, 0.98 * st['ps'][iL] + 0.02 * pull)
            due = iL[(t % LOC) == 0]
            if len(due):
                _local_rule(st, gg, due, act, mast, W, nin, H, K, h0, t, Zn, Zc, o, X, Yc, out)
                ev[due[st['last'][due] == t]] = True
        # ---- D: train
        train = ~ev''')
rep('''            rate = gg['rate'][n_tr][:, None, None]
            st['W'][n_tr] -= rate * st['Pw'][n_tr] * gW[n_tr]
            st['b'][n_tr] -= gg['rate'][n_tr][:, None] * st['Pb'][n_tr] * gb[n_tr]
''', '''            _update(st, gg, n_tr, gW, gb, act, wt, Yc, X, nin, H, h0, rng)
''')
rep('''            res.iters[oo] = t + 1''', '''            res.iters[oo] = t + 1
            res.work[oo] = st['work'][iF]
            Wf, bf = st['W'][iF], st['b'][iF]
            m0 = c2
            for j in range(H):
                S_ = np.zeros(bf.shape, bool)
                S_[:, nin + j] = True
                a3 = forward(Wf, bf, X, nin, H, silence=S_)
                flip = ((a3[:, :, h0:] > 0) != (a2[:, :, h0:] > 0)).any(1) & m0
                res.ndep[oo, j] = np.where(st['alive'][iF, j], flip.sum(1), 0)
            res.shared[oo] = (res.ndep[oo] >= 2).sum(1)''')
open('engine3.py','w').write(s)

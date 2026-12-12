s = open('engine3.py').read()


def rep(old, new, count=1):
    global s
    assert s.count(old) == count, (old, s.count(old))
    s = s.replace(old, new)


rep("            due = iL[(t % LOC) == 0]", "            due = iL if t % LOC == 0 else iL[:0]")
rep('''    k = st['cur'][sel]
    fs = gg['freeze_f'][sel]''', '''    st['work'][sel] += 2 * st['alive'][sel].sum(1) * X.shape[0] * st['E'][sel].sum((1, 2))
    k = st['cur'][sel]
    fs = gg['freeze_f'][sel]''')
rep('''    lv = gg['prune'][sel]
''', '''    lv = gg['prune'][sel]
    st['work'][sel] += (st['alive'][sel].sum(1) + 6 * (lv >= 2)) * X.shape[0] * st['E'][sel].sum((1, 2))
''')
rep('''def _add_node(st, gg, ii, Z, nin, H, K, h0, Zc=None, X=None, Yi=None, outi=None):
    gi = st['created'][ii]
    s = nin + gi
    st['created'][ii] += 1
''', '''def _add_node(st, gg, ii, Z, nin, H, K, h0, Zc=None, X=None, Yi=None, outi=None, slot=None):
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
''')
s += '''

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
    st['examples'][idx] += act.shape[1] * (wt[idx] > 0).sum(1)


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
'''
open('engine3.py', 'w').write(s)

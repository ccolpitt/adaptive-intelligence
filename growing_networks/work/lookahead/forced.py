"""Targets that teach only what the search provably knows (exp-155)."""
import numpy as np


def targets_forced(d, prior_logits, prior_v):
    """Beside the champion's own preferences (prior): where the teacher sees a forced win inside its
    horizon the target is the prior restricted to the winning moves; where some moves lose by force and
    others do not, the prior restricted to the non-losing moves; elsewhere the prior itself (the
    champion's judgement is left alone). Value target: +1 / -1 for forced results, else the champion's."""
    S = d["scores"]
    legal = ~np.isnan(S)
    Z = np.where(legal, prior_logits, -1e9)
    Z = Z - Z.max(1, keepdims=True)
    P = np.exp(Z) * legal
    P = P / P.sum(1, keepdims=True)
    Sx = np.where(legal, S, 0.0)
    W = legal & (Sx >= 50)
    L = legal & (Sx <= -50)
    T = P.copy()
    V = prior_v.copy()
    for i in range(len(S)):
        if W[i].any():
            m = W[i]
            V[i] = 1.0
        elif L[i].any():
            safe = legal[i] & ~L[i]
            if safe.any():
                m = safe
            else:
                m = legal[i] & (S[i] >= np.nanmax(S[i]) - 1e-6)
                V[i] = -1.0
        else:
            continue
        t = np.where(m, P[i], 0.0)
        T[i] = t / t.sum() if t.sum() > 1e-9 else m / m.sum()
    return T.astype(np.float32), V.astype(np.float32), legal

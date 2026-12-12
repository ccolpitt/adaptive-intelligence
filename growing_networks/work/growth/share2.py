"""Round two: pairs of skills (carry-over) and four-input skills, on the same rules as share.py."""
import numpy as np
from share import *

T = lambda name, f, n=3: boolean_task(name, n, f)
# related: B can be read off a node A builds
REL = {
    "ab->diff_ab": (SAME_AB, T("different_ab", lambda a, b, c: a != b)),
    "ab->ab_and_c": (SAME_AB, T("same_ab_and_c", lambda a, b, c: (a == b) and c)),
    "bc->diff_bc": (SAME_BC, T("different_bc", lambda a, b, c: b != c)),
    "bc->bc_or_a": (SAME_BC, T("same_bc_or_a", lambda a, b, c: (b == c) or a)),
    "ac->diff_ac": (SAME_AC, T("different_ac", lambda a, b, c: a != c)),
    "par->even": (PARITY3, T("even3", lambda a, b, c: (a + b + c) % 2 == 0)),
}
# unrelated: B needs a feature A lacks
UNREL = {
    "ab->bc": (SAME_AB, SAME_BC),
    "ab->ac": (SAME_AB, SAME_AC),
    "bc->ac": (SAME_BC, SAME_AC),
    "ac->ab": (SAME_AC, SAME_AB),
    "par->ab": (PARITY3, SAME_AB),
    "ab->ab_xor_c": (SAME_AB, T("same_ab_xor_c", lambda a, b, c: (a == b) != c)),
}


def prepare(arm, net, old, i):
    """Set up protection before skill i (same rules as share.run_sequence). Returns train kwargs."""
    kw = {}
    if arm == "freeze_read" and i > 0:
        dep = dependence_silence(net, old)
        freeze_into(net, [n for n, v in dep.items() if v > 0])
    if arm == "keep_apart":
        if i > 0:
            freeze_into(net, net.hidden_ids)
            for n in net.hidden_ids:
                o = net.output_ids[i]
                if net.has_connection(n, o):
                    net.weight[net.index(n), net.index(o)] = 0.0
                    net.plasticity[net.index(n), net.index(o)] = 0.0
        kw.update(only_inputs=True)
    return kw


def pair(arm, A, B, seed, n_in=3):
    """Learn A (column 0) then B (column 1). arm 'scratch': B alone on a fresh network."""
    for tryk in range(6):
        rng = np.random.default_rng(seed * 100 + tryk)
        net = fresh(n_in, 2, rng)
        if train(net, {0: A}, rng) is not None:
            break
    a_hidden = net.n_hidden
    if arm == "scratch":
        rng = np.random.default_rng(seed * 100 + 77)
        net = fresh(n_in, 2, rng); a_hidden = 0
        st = train(net, {1: B}, rng)
        return dict(steps=st if st is not None else 5000, mastered=int(st is not None), new_nodes=net.n_hidden - a_hidden, a_kept=1.0)
    kw = prepare(arm, net, {0: A}, 1)
    st = train(net, {1: B}, rng, **kw)
    return dict(steps=st if st is not None else 5000, mastered=int(st is not None), new_nodes=net.n_hidden - a_hidden,
                a_kept=score_col(net, A, 0))

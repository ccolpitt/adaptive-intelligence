"""One network taught the kinds in turn (easy to hard), weights left open."""
import sys
sys.path.insert(0, __file__.rsplit("/", 1)[0])
from lang import *


def sequential(h, d, rng, lr, cap, wd=0.0, order=("less", "next", "max", "sub", "add")):
    """After each kind is mastered, every earlier kind is tested (a forward pass, counted); if any has slipped, one mixed
    lesson on all kinds so far runs until every sentence so far is right (a lesson only when something slipped).
    Returns (net, steps, mastered_everything)."""
    net = Net(h, d, rng, classes_of(all_rows(list(order))))
    steps, seen, ok = 0, [], True
    for k in order:
        s = net.train(sentences(k), cap, lr, wd=wd)
        steps += s if s is not None else cap
        ok &= s is not None
        seen.append(k)
        if len(seen) > 1:
            prev = all_rows(seen[:-1])
            net.compute += len(prev) * net.per_q()
            if net.acc(prev) < 1.0:
                s = net.train(all_rows(seen), cap, lr, wd=wd)
                steps += s if s is not None else cap
                ok &= s is not None
    return net, steps, ok

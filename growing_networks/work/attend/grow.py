"""Growth helpers for attend. Rule of round eight (squeeze): start with one hidden neuron, weight decay on, wait `wait` steps at a size
before adding one, stop at the first size at which every training sentence's last symbol is right."""
import sys
sys.dont_write_bytecode = True
import numpy as np
from att import *


def grow_neurons(net, ids, y, lr, wd, wait=200, cap=12000, hmax=40, win=False):
    """Add plain neurons (win=True: window neurons reading every slot) until every training sentence is right. Returns total steps or None."""
    used = 0
    while used < cap:
        s = net.train(ids, y, min(wait, cap - used), lr, wd)
        if s is not None:
            return used + s
        used += wait
        if net.h >= hmax: break
        net.add_neuron(win=win)
    return None


def stalled(losses, blocks=3, frac=0.03):
    """losses: list of the last-symbol training loss every 25 steps. Stalled if it fell by under `frac` over the last 2 blocks (50 steps)."""
    return len(losses) >= 3 and losses[-3] - losses[-1] < frac * max(losses[-3], 1e-9)

"""Schedule harness (round two). The network rule is FIXED; a schedule decides, at every
step, how much each introduced task is practised and whether the next task comes in.

    from growing_networks.work.language import sched_harness as H
    r = H.run_trial(H.SCHEDULES["seq_pure"], seq=(8, 14, 6, 9), seed=0)

Network rule (the same for every arm; see docs/formal-language.md section 13):
  * core Network, signed representation, tanh, one output node per task.
  * a task's output starts joined to every input AND every existing hidden node,
    strengths N(0, 0.3) (this is round one's `reuse`, so earlier features can be reused).
  * one gradient step on the weighted sum of the practised tasks' errors, step size 0.5.
  * stall: total error over all introduced tasks has not fallen by 1% over 50 steps since the
    last change of shape or arrival of a task, and some introduced task is not mastered, and
    fewer than 6 hidden nodes -> add a hidden node (inputs N(0,1), output to the introduced
    task with the largest error N(0,0.5)). The stall test looks at ALL introduced tasks, not
    only the practised ones, so every schedule gets the same growth rule.
Costs: a step practising k tasks costs k * 4 examples. Looking at scores and errors of all
tasks is free (assumption, stated in the record). Every task is a function of two inputs.
"""
from __future__ import annotations

import itertools
import numpy as np

from growing_networks.core.network import Network

def inputs_for(n_in):
    rows = list(itertools.product((False, True), repeat=n_in))
    return np.array([[1.0 if v else -1.0 for v in r] for r in rows])


RATE, INIT, WIN, DROP, HMAX = 0.5, 0.3, 50, 0.01, 6
NODE_IN, NODE_OUT = 1.0, 0.5
CAP = 400          # steps a task may stay the newest before the next is brought in anyway
FINAL = 600        # steps allowed after the last task is introduced
GAIN_WIN = 20


def table(number, rows=4):
    return np.array([1.0 if (number >> k) & 1 else -1.0 for k in range(rows)])


def run_trial(schedule, seq, seed, n_in=2, cap=CAP, final=FINAL, rate=RATE, node_scale=NODE_IN, trace=False,
              intro_every=None, init=INIT):
    """One run. `schedule(obs) -> (weights[K], introduce: bool)`. `intro_every`, if given, overrides
    the schedule's own rule for introducing: the next task arrives every `intro_every` steps."""
    K = len(seq)
    X = inputs_for(n_in)
    R = len(X)
    rng = np.random.default_rng(seed)
    Y = np.stack([table(n, R) for n in seq], 1)          # [4, K]
    net = Network(n_in, K)
    intro = []                                        # indices of introduced tasks, in order
    born = {}                                         # task -> step it arrived
    ever = np.zeros(K, bool)                          # was ever mastered
    last_practised = {}
    hist = []                                         # total error of introduced tasks since last change
    loss_hist = []                                    # list of per-task loss vectors (all steps)
    mast_hist = []                                    # list of mastered vectors (all steps)
    examples = steps = 0
    last_change = 0

    def introduce(t):
        intro.append(t)
        born[t] = steps
        oid = out_id(t)
        for i in net.input_ids:
            net.add_connection(i, oid, float(rng.normal(0, init)))
        for h in net.hidden_ids:
            net.add_connection(h, oid, float(rng.normal(0, init)))

    def out_id(t):
        return net.node_id[net.n_nodes - K + t]

    introduce(0)
    tail_since = None
    while True:
        out = net.run(X)                               # [4, K]
        diff_all = out - Y
        loss = 0.5 * (diff_all ** 2).sum(0) / R        # [K]
        score = ((out > 0) == (Y > 0)).mean(0)
        mastered = score == 1.0
        for t in intro:
            if mastered[t]:
                ever[t] = True
        n = len(intro)
        done_all = n == K and all(mastered[t] for t in intro)
        if done_all or (tail_since is not None and steps - tail_since >= final):
            break
        obs = dict(t=steps, intro=list(intro), n=n, K=K, loss=loss, score=score, mastered=mastered, ever=ever,
                   age={t: steps - born[t] for t in intro}, idle={t: steps - last_practised.get(t, born[t]) for t in intro},
                   gain={t: (loss_hist[-GAIN_WIN][t] - loss[t]) if len(loss_hist) >= GAIN_WIN and loss_hist[-GAIN_WIN] is not None and born[t] <= steps - GAIN_WIN else np.inf
                         for t in intro},
                   stable={t: _stable(mast_hist, t) for t in intro}, cap=cap)
        w, go = schedule(obs)
        if intro_every is not None:
            go = (steps - born[intro[-1]]) >= intro_every
        if n < K and go:
            introduce(n)
            if n + 1 == K:
                tail_since = steps
            last_change = steps
            hist = []
            # arrival of a task: re-measure with the new task present (its output is new)
            continue
        if n == K and tail_since is None:
            tail_since = steps
        # stall -> grow (on total error over introduced tasks)
        tot = float(sum(loss[t] for t in intro))
        hist.append(tot)
        if (len(hist) > WIN and tot > (1 - DROP) * hist[-1 - WIN] and not all(mastered[t] for t in intro)
                and net.n_hidden < HMAX):
            hid = net.add_node(0.0)
            for i in net.input_ids:
                net.add_connection(i, hid, float(rng.normal(0, node_scale)))
            tgt = max(intro, key=lambda t: (loss[t], -t))
            net.add_connection(hid, out_id(tgt), float(rng.normal(0, NODE_OUT)))
            hist = []
            last_change = steps
            continue
        # one gradient step on the weighted errors
        wv = np.zeros(K)
        for t, v in w.items():
            if v > 0:
                wv[t] = v
                last_practised[t] = steps
                examples += R
        y = out - diff_all * wv                       # diff seen by the network = wv * (out - Y)
        net.gradient_step(X, y, rate)
        loss_hist.append(loss.copy())
        mast_hist.append(mastered.copy())
        steps += 1
    out = net.run(X)
    score = ((out > 0) == (Y > 0)).mean(0)
    res = dict(mastered=int((score == 1.0).sum()), K=K, ever=int(ever.sum()), examples=examples, steps=steps,
               hidden=net.n_hidden, conns=int(net.n_connections), all_mastered=bool((score == 1.0).all()))
    return res


def _stable(mast_hist, t, win=20):
    """Mastered on each of the last `win` steps."""
    return len(mast_hist) >= win and all(m[t] for m in mast_hist[-win:])


# ------------------------------------------------------------------ schedules
def _newest(o):
    return o["intro"][-1]


def _old(o):
    return o["intro"][:-1]


def _intro_when_newest_mastered(o):
    t = _newest(o)
    return bool(o["mastered"][t]) or o["age"][t] >= o["cap"]


def seq_pure(o):
    return {_newest(o): 1.0}, _intro_when_newest_mastered(o)


def seq_mix(r):
    def f(o):
        w = {t: r for t in _old(o)}
        w[_newest(o)] = 1.0
        return w, _intro_when_newest_mastered(o)
    return f


def round_robin(o):
    w = {t: 1.0 for t in o["intro"]}
    ok = all(o["mastered"][t] for t in o["intro"]) or o["age"][_newest(o)] >= o["cap"]
    return w, ok


def fixed_mix(P):
    def f(o):
        w = {_newest(o): 1.0}
        if o["t"] % P == 0:
            for t in _old(o):
                w[t] = 1.0
        return w, _intro_when_newest_mastered(o)
    return f


def fastest(o):
    """Practise the one introduced, unmastered task whose error has fallen fastest lately."""
    cand = [t for t in o["intro"] if not o["mastered"][t]]
    if not cand:
        return {_newest(o): 1.0}, _intro_when_newest_mastered(o)
    t = max(cand, key=lambda t: (o["gain"][t], t))
    return {t: 1.0}, _intro_when_newest_mastered(o)


def slipped_first(o):
    """Practise the lowest-scoring old task that has slipped; otherwise the newest."""
    slipped = [t for t in _old(o) if o["ever"][t] and not o["mastered"][t]]
    if slipped:
        t = min(slipped, key=lambda t: (o["score"][t], t))
        return {t: 1.0}, False
    return {_newest(o): 1.0}, _intro_when_newest_mastered(o)


def stable_intro(o):
    """Practise the newest and every slipped task; bring in the next only when every introduced
    task has been mastered for the last 20 steps."""
    w = {_newest(o): 1.0}
    for t in _old(o):
        if o["ever"][t] and not o["mastered"][t]:
            w[t] = 1.0
    ok = all(o["mastered"][t] for t in o["intro"]) and all(o["stable"][t] for t in o["intro"])
    return w, ok or o["age"][_newest(o)] >= o["cap"]


def unfinished_first(o):
    """Practise every introduced task that is not mastered right now (nothing, if all are mastered);
    bring in the next when the newest is mastered."""
    w = {t: 1.0 for t in o["intro"] if not o["mastered"][t]}
    return w, _intro_when_newest_mastered(o)


SCHEDULES = {
    "seq_pure": seq_pure,
    "seq_mix_0.25": seq_mix(0.25),
    "round_robin": round_robin,
    "fixed_mix_P2": fixed_mix(2),
    "fastest": fastest,
    "slipped_first": slipped_first,
    "stable_intro": stable_intro,
    "unfinished_first": unfinished_first,       # added after l007 was registered; l007 names its seven schedules explicitly
}

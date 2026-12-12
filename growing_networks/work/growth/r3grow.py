"""Round three: many skills in a row on one network, with work counted.

Representation (named in every result): signed (True=+1, False=-1, read the sign), complete question lists,
one output column per skill. Error: 'ce' (squared error without the output's own slope: pull does not fade
when the output is confidently wrong) or 'sq' (as core). Step rule: 'sgd' or 'adam' (per-connection step size).

Work = connection uses. Every question put to the network, for training or for testing, costs one use of every
connection existing at that moment. Counted: every forward pass of every step (the mastery check reads the same
pass), the dependence pass (one backward-free forward per old skill is charged as a pass over all questions),
candidate search (one pass), rethinks, and the final test of all skills (charged separately as `test_work`).
"""
import numpy as np
from r3lib import *
import share
from share import add_node, freeze_into, sensitivity


REPX = REP          # representation in use (set by run_many / run_joint)
THR = 0.0


def use_rep(name):
    global REPX, THR
    from growing_networks.core import representations
    REPX = {"signed": representations.SIGNED, "zero_one": representations.ZERO_ONE}[name]
    THR = 0.5 if name == "zero_one" else 0.0


def fresh_x(n_in, n_out, rng):
    net = Network(n_in, n_out, output_squash=REPX.output_squash)
    connect_inputs_to_outputs(net, rng)
    return net


def boolfun(n, num):
    return tasks.boolean_function(n, int(num))


def random_skills(n_in, count, rng):
    """`count` distinct random truth tables on n_in inputs (constants excluded)."""
    top = 2 ** (2 ** n_in)
    seen, out = set(), []
    while len(out) < count:
        num = int(rng.integers(1, top - 1)) if top < 2 ** 62 else int(rng.integers(1, 2 ** 62)) * 1 + int(rng.integers(0, 2 ** 62)) * 2 ** 62
        if num in seen or num <= 0 or num >= top - 1:
            continue
        seen.add(num); out.append(num)
    return out


class Ledger:
    def __init__(self):
        self.work = 0
        self.steps = 0

    def use(self, net, q, passes=1):
        self.work += q * net.n_connections * passes


def learn(net, skills, active_cols, rng, led, mode="ce", rule="sgd", rate=0.5, window=100, drop=0.01,
          max_steps=4000, max_hidden=60, grow=True, only_inputs=False, to_active_only=False, on_full_stop=False, x=None, Y=None,
          stepper=None, stall_return=False, stall="wrong"):
    """Train the active columns jointly (one forward/backward per step). Grow by the round-two stall rule when
    stalled and the gradient is not rising. Returns steps to mastery of all active columns, or None.
    With stall_return, returns ('stall', step) at the moment a node would be added."""
    st = stepper or Stepper(rule, rate)
    q = x.shape[0]
    cols = np.zeros(net.n_outputs); cols[list(active_cols)] = 1.0
    act = {c: skills[c] for c in active_cols}
    errs, gns, last = [], [], 0
    best_wrong, best_at = 10 ** 9, 0
    sgn = (Y > THR)
    for step in range(1, max_steps + 1):
        e, gw, gb = fwd_bwd(net, x, Y, mode, cols)
        led.use(net, q)
        led.steps += 1
        out = net._act[:, [j for j, k in enumerate(net.kind) if k == "out"]]
        if all(((out[:, c] > THR) == sgn[:, c]).all() for c in active_cols):
            return step - 1
        wrong = int(sum(((out[:, c] > THR) != sgn[:, c]).sum() for c in active_cols))
        if wrong < best_wrong:
            best_wrong, best_at = wrong, step
        g = float(np.sqrt((gw ** 2).sum() + (gb ** 2).sum()))
        errs.append(e); gns.append(g)
        st.step(net, gw, gb)
        if stall == "wrong":
            stalled = grow and step - max(last, best_at) >= window
            esc = False
        else:
            stalled = grow and step - last >= window and errs[-1] > (1 - drop) * errs[-window]
            esc = len(gns) > 50 and gns[-1] > 1e-8 and gns[-1] > 1.05 * gns[-51]
        if stalled:
            if not esc:
                if net.n_hidden < max_hidden:
                    if stall_return:
                        return ("stall", step)
                    ymask = masked_target(net, x, Y, active_cols)
                    add_node_cols(net, x, ymask, active_cols, rng, only_inputs, to_active_only=to_active_only)
                    led.use(net, q)
                    last = step
                    best_wrong, best_at = 10 ** 9, step
                elif on_full_stop:
                    return ("full", step)
    out = net.run(x); led.use(net, q)
    if all(((out[:, c] > THR) == sgn[:, c]).all() for c in active_cols):
        return max_steps
    return None


def masked_target(net, x, Y, active_cols):
    out = net.run(x)
    y = out.copy()
    for c in active_cols:
        y[:, c] = Y[:, c]
    return y


def add_node_cols(net, x, y, active_cols, rng, only_inputs=False, out_scale=0.1, to_active_only=False):
    feed_ids = net.input_ids if only_inputs else net.input_ids + net.hidden_ids
    W, b, sign = share.candidate(net, x, y, rng, feed_ids, restarts=24)
    new = net.add_node(bias=b)
    for nid, w in zip(feed_ids, W):
        net.add_connection(nid, new, float(w))
    for k, d in enumerate(net.output_ids):
        if k in active_cols and sign[k] != 0:
            net.add_connection(new, d, float(out_scale * sign[k]))
        elif not to_active_only:
            net.add_connection(new, d, 0.0)
    return new


def kept_all(net, x, Y, n_done):
    out = net.run(x)
    return [float(((out[:, c] > THR) == (Y[:, c] > THR)).mean()) for c in range(n_done)]


def run_many(arm, seed, n_in=4, n_skills=32, mode="ce", rule="sgd", rate=0.5, marks=(1, 2, 4, 8, 16, 32), max_hidden=60,
             max_steps=4000, nums=None, verbose=False, dep_frac=0.0, rethink_steps=600, rethink_rule="adam", rethink_rate=0.02, rep="signed", rethink_mode="warm", rethink_tries=1):
    """Learn n_skills random skills in a row. Returns per-skill rows and the curve of hidden nodes."""
    rng = np.random.default_rng(seed)
    nums = nums if nums is not None else random_skills(n_in, n_skills, np.random.default_rng(10_000 + seed))
    tk = [boolfun(n_in, k) for k in nums]
    use_rep(rep)
    x = REPX.inputs(tk[0])
    Y = np.stack([REPX.targets(t)[:, 0] for t in tk], axis=1)       # questions x skills
    net = fresh_x(n_in, n_skills, rng)
    led = Ledger()
    q = x.shape[0]
    rows, curve = [], {}
    tries = wins = 0
    for i in range(n_skills):
        w0, s0, h0 = led.work, led.steps, net.n_hidden
        if i > 0 and arm in ("freeze_read", "apart", "freeze_rethink"):
            # one pass per old skill: how strongly each old skill's output responds to each hidden node
            if net.n_hidden:
                old = {j: tk[j] for j in range(i)}
                sens = sens_cols(net, x, range(i))
                led.use(net, q, passes=2 * i)       # forward + backward over all questions per old skill
                top = max(sens.values()) if sens else 0
                dep = [n for n, v in sens.items() if v > dep_frac * top]
                if arm == "apart":
                    dep = list(net.hidden_ids)
                freeze_into(net, dep)
        kw = dict(only_inputs=(arm == "apart"), to_active_only=(arm == "apart"))
        if arm == "freeze_rethink" and i > 0:
            st = learn(net, tk, [i], rng, led, mode=mode, rule=rule, rate=rate, max_steps=max_steps, max_hidden=max_hidden,
                       x=x, Y=Y, stall_return=True, **kw)
            if isinstance(st, tuple):
                tries += 1
                saved = net.copy()
                st2 = None
                for _try in range(rethink_tries):
                    if _try > 0:
                        net = saved.copy()
                    for n in net.hidden_ids:
                        set_plasticity_into(net, n, 1.0)
                    if rethink_mode == "restart":     # fresh small strengths into and out of every hidden node, then all skills together
                        for _ in net.hidden_ids:
                            pass
                        for n in net.hidden_ids:
                            j = net.index(n)
                            for s_ in range(net.n_nodes):
                                if net.exists[s_, j]:
                                    net.weight[s_, j] = rng.normal(0, 0.3)
                                if net.exists[j, s_]:
                                    net.weight[j, s_] = rng.normal(0, 0.3)
                            net.bias[j] = 0.0
                    st2 = learn(net, tk, list(range(i + 1)), rng, led, mode=mode, rule=rethink_rule, rate=rethink_rate,
                                max_steps=rethink_steps, grow=False, x=x, Y=Y)
                    if st2 is not None:
                        break
                if st2 is not None:
                    wins += 1; st = st2
                else:
                    net = saved
                    st = learn(net, tk, [i], rng, led, mode=mode, rule=rule, rate=rate, max_steps=max_steps,
                               max_hidden=max_hidden, x=x, Y=Y, **kw)
        else:
            st = learn(net, tk, [i], rng, led, mode=mode, rule=rule, rate=rate, max_steps=max_steps, max_hidden=max_hidden,
                       x=x, Y=Y, **kw)
        rows.append(dict(skill=i + 1, steps=st, hidden=net.n_hidden, work=led.work - w0, new_nodes=net.n_hidden - h0,
                         connections=net.n_connections))
        if (i + 1) in marks:
            k = kept_all(net, x, Y, i + 1)
            curve[i + 1] = dict(hidden=net.n_hidden, kept_mean=float(np.mean(k)), kept_all=int(min(k) == 1.0),
                                connections=net.n_connections, work=led.work, steps=led.steps)
    k = kept_all(net, x, Y, n_skills)
    return dict(rows=rows, curve=curve, hidden=net.n_hidden, kept_mean=float(np.mean(k)), kept_min=float(np.min(k)),
                all_kept=int(min(k) == 1.0), mastered_each=int(all(r["steps"] is not None for r in rows)),
                work=led.work, test_work=n_skills * q * net.n_connections, connections=net.n_connections, rethinks=tries, rethink_wins=wins), net


def sens_cols(net, x, cols):
    """Per hidden node: max over old skills of sum |d output_k / d incoming weights and bias| (one backward pass per skill)."""
    out = net.run(x)
    sens = {n: 0.0 for n in net.hidden_ids}
    for k in cols:
        y = out.copy(); y[:, k] -= 1.0
        cm = np.zeros(net.n_outputs); cm[k] = 1.0
        _, gw, gb = fwd_bwd(net, x, y, "sq", cm)
        for n in net.hidden_ids:
            j = net.index(n)
            s = (np.abs(gw[:, j]) * net.exists[:, j]).sum() + abs(gb[j])
            sens[n] = max(sens[n], float(s))
    return sens


def run_joint(seed, n_in=4, n_skills=8, mode="ce", rule="adam", rate=0.02, max_hidden=60, max_steps=20000, nums=None, window=100, rep="signed"):
    """All skills at once from the start, grown by the stall rule. Same skill sequence (prefix) as run_many for the seed."""
    rng = np.random.default_rng(seed)
    nums = nums if nums is not None else random_skills(n_in, 32, np.random.default_rng(10_000 + seed))[:n_skills]
    tk = [boolfun(n_in, k) for k in nums]
    use_rep(rep)
    x = REPX.inputs(tk[0])
    Y = np.stack([REPX.targets(t)[:, 0] for t in tk], axis=1)
    net = fresh_x(n_in, n_skills, rng)
    led = Ledger()
    st = learn(net, tk, list(range(n_skills)), rng, led, mode=mode, rule=rule, rate=rate, max_steps=max_steps,
               max_hidden=max_hidden, x=x, Y=Y, window=window)
    k = kept_all(net, x, Y, n_skills)
    return dict(steps=st, hidden=net.n_hidden, kept_mean=float(np.mean(k)), all_kept=int(min(k) == 1.0),
                mastered=int(st is not None), work=led.work, connections=net.n_connections,
                test_work=n_skills * x.shape[0] * net.n_connections), net

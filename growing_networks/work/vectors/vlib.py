"""Round four, `vectors`: a small self-contained network with a node vector (a record) on every hidden node.

Self-contained on purpose (numpy only, own folder). Semantics follow round three's growth code:
 - representation: signed (True=+1, False=-1, read the sign), complete question lists, one output column per task;
 - error: squared difference without the output's own slope (the same correction as cross-entropy:
   it does not fade when an output is confidently wrong);
 - hidden activation tanh, output tanh, plain gradient steps (rate 0.5);
 - a task is taught alone (only its own output column is trained); a node is added when the number of wrong
   questions has not fallen for `window` steps.
New in this file:
 - hidden nodes may read earlier hidden nodes (a connection exists where mask[u, v] is True, u earlier than v);
 - the node vector: V[v, t] is a running average of attribution |a_v * dloss/da_v| (mean over questions)
   gathered while task t is trained (version 1 of wiki/Node vectors and steering.md, one-hot task vectors);
 - per-node plasticity (incoming weights and bias of a hidden node are scaled by plast[v]);
 - work counting: compute = multiplications actually performed (connections into outputs that are not being
   trained are not computed), memory = stored numbers.

Layout of the node index: inputs 0..n_in-1, hidden n_in..n_in+Hmax-1 (in order of creation), outputs after.
"""
import numpy as np


def truth_table_inputs(n):
    q = 2 ** n
    x = np.array([[(i >> k) & 1 for k in range(n)] for i in range(q)], dtype=float)
    return x * 2.0 - 1.0          # signed code: True = +1, False = -1


def random_tables(n, count, rng, support=None):
    """`count` distinct non-constant truth tables (as +-1 columns). support: list of input indices the function may
    read (the others are ignored), or None for all inputs."""
    x = truth_table_inputs(n) > 0
    sup = list(range(n)) if support is None else list(support)
    # index of the question restricted to the support
    idx = np.zeros(2 ** n, dtype=int)
    for k, s in enumerate(sup):
        idx += x[:, s].astype(int) << k
    m = len(sup)
    top = 2 ** (2 ** m)
    seen, cols = set(), []
    tries = 0
    while len(cols) < count and tries < 100000:
        tries += 1
        num = int(rng.integers(1, top - 1)) if top < 2 ** 62 else int(rng.integers(1, 2 ** 62))
        if num in seen or num <= 0 or num >= top - 1:
            continue
        seen.add(num)
        bits = np.array([(num >> i) & 1 for i in range(2 ** m)])
        cols.append(bits[idx] * 2.0 - 1.0)
    return np.stack(cols, axis=1)


class Net:
    def __init__(self, n_in, n_tasks, hmax, rng, init_out=0.1):
        self.n_in, self.K, self.hmax = n_in, n_tasks, hmax
        self.N = n_in + hmax + n_tasks
        self.W = np.zeros((self.N, self.N))
        self.M = np.zeros((self.N, self.N), dtype=bool)
        self.b = np.zeros(self.N)
        self.H = 0
        self.plast = np.ones(self.N)          # per-node factor on incoming weights and bias (0 = frozen)
        self.V = np.zeros((hmax, n_tasks))    # node vectors: V[h, t]
        self.has_out = np.zeros(n_tasks, dtype=bool)
        self.rng = rng
        self.init_out = init_out

    # ---- indices
    def h_idx(self, h):
        return self.n_in + h

    def o_idx(self, t):
        return self.n_in + self.hmax + t

    @property
    def n_hidden(self):
        return self.H

    def n_connections(self, outs=None):
        """Connections that exist. outs: only count connections into these output tasks (plus all hidden)."""
        lim = self.n_in + self.H
        c = int(self.M[:lim, :lim].sum())
        for t in range(self.K):
            if self.has_out[t] and (outs is None or t in outs):
                c += int(self.M[:lim, self.o_idx(t)].sum())
        return c

    def memory(self, with_vectors):
        biases = self.H + int(self.has_out.sum())
        return self.n_connections() + biases + (self.H * int(self.has_out.sum()) if with_vectors else 0)

    # ---- building
    def start_task(self, t, readers):
        """Create the output node of task t reading the inputs and the hidden nodes in `readers` (list of h)."""
        o = self.o_idx(t)
        self.has_out[t] = True
        for i in range(self.n_in):
            self.M[i, o] = True
            self.W[i, o] = self.rng.normal(0, 0.1)
        for h in readers:
            self.M[self.h_idx(h), o] = True
            self.W[self.h_idx(h), o] = 0.0

    def add_hidden(self, sources, t, x, resid, restarts=24, scale=0.5):
        """Add a hidden node reading `sources` (node indices), connected to the output of task t only. Incoming
        strengths are the best of `restarts` random draws, judged by correlation with the residual (as share.candidate)."""
        h = self.H
        j = self.h_idx(h)
        src = list(sources)
        best, bw, bb = -1.0, None, 0.0
        a = self._acts_cache
        for _ in range(restarts):
            w = self.rng.normal(0, scale, len(src))
            bb_ = self.rng.normal(0, 0.1)
            z = np.tanh(a[:, src] @ w + bb_)
            c = abs(float(z @ resid)) / np.sqrt(float(z @ z) + 1e-9)
            if c > best:
                best, bw, bb = c, w, bb_
        z = np.tanh(a[:, src] @ bw + bb)
        sign = 1.0 if float(z @ resid) >= 0 else -1.0
        self.H += 1
        for s, w in zip(src, bw):
            self.M[s, j] = True
            self.W[s, j] = w
        self.b[j] = bb
        o = self.o_idx(t)
        self.M[j, o] = True
        self.W[j, o] = self.init_out * sign
        self.plast[j] = 1.0
        return h

    # ---- passes
    def forward(self, x, outs=None, ablate=None, gate=None):
        Q = x.shape[0]
        a = np.zeros((Q, self.N))
        a[:, :self.n_in] = x
        u = np.zeros((Q, self.N))
        W = self.W * self.M
        for h in range(self.H):
            j = self.n_in + h
            u[:, j] = np.tanh(a[:, :j] @ W[:j, j] + self.b[j])
            a[:, j] = u[:, j] if gate is None else gate[h] * u[:, j]
            if ablate is not None and h == ablate:
                a[:, j] = 0.0
        self._u = u
        lim = self.n_in + self.H
        for t in (range(self.K) if outs is None else outs):
            if self.has_out[t]:
                o = self.o_idx(t)
                a[:, o] = np.tanh(a[:, :lim] @ W[:lim, o] + self.b[o])
        self._acts_cache = a
        return a

    def fwd_bwd(self, x, y, t, want_attr=False, gate=None):
        """Forward and backward for the single task t. Returns (gW, gb, attr, out, e). attr[h] = mean over questions of
        |a_h * dloss/da_h| (the attribution)."""
        Q = x.shape[0]
        a = self.forward(x, outs=[t], gate=gate)
        u = self._u
        o = self.o_idx(t)
        lim = self.n_in + self.H
        out = a[:, o]
        diff = out - y
        e = float(0.5 * (diff ** 2).sum() / Q)
        W = self.W * self.M
        gW = np.zeros_like(self.W)
        gb = np.zeros_like(self.b)
        d_z = diff / Q                                      # output slope left out (cross-entropy-like)
        gb[o] = d_z.sum()
        gW[:lim, o] = a[:, :lim].T @ d_z
        d_act = np.zeros((Q, self.N))
        d_act[:, :lim] = np.outer(d_z, W[:lim, o])
        attr = np.zeros(self.H)
        self._gate_grad = np.zeros(self.H)
        for h in range(self.H - 1, -1, -1):
            j = self.n_in + h
            if want_attr:
                attr[h] = float(np.abs(a[:, j] * d_act[:, j]).mean())
            if gate is None:
                dz = d_act[:, j] * (1.0 - a[:, j] ** 2)
            else:
                self._gate_grad[h] = float((d_act[:, j] * u[:, j]).sum())
                dz = d_act[:, j] * gate[h] * (1.0 - u[:, j] ** 2)
            gb[j] = dz.sum()
            gW[:j, j] = a[:, :j].T @ dz
            d_act[:, :j] += np.outer(dz, W[:j, j])
        gW *= self.M
        return gW, gb, attr, out, e

    def apply(self, gW, gb, rate, scale=None):
        """Gradient step. Incoming weights/bias of hidden node j are scaled by plast[j] (and `scale[h]` if given)."""
        f = self.plast.copy()
        if scale is not None:
            f[self.n_in:self.n_in + self.H] *= scale
        self.W -= rate * gW * f[None, :]
        self.b -= rate * gb * f

    # ---- measurements
    def accuracy(self, x, Y, t, ablate=None):
        a = self.forward(x, outs=[t], ablate=ablate)
        return float(((a[:, self.o_idx(t)] > 0) == (Y[:, t] > 0)).mean())

    def depends(self):
        """Hidden nodes with a nonzero-strength path to the output of any task that has an output (what freezing protects)."""
        W = np.abs(self.W * self.M) > 1e-12
        dep = np.zeros(self.H, dtype=bool)
        for t in range(self.K):
            if self.has_out[t]:
                for h in range(self.H):
                    if W[self.h_idx(h), self.o_idx(t)]:
                        dep[h] = True
        for h in range(self.H - 1, -1, -1):          # propagate backwards through hidden-to-hidden connections
            if dep[h]:
                for g in range(h):
                    if W[self.h_idx(g), self.h_idx(h)]:
                        dep[g] = True
        return dep


class Ledger:
    """Compute (multiplications actually performed) and memory."""
    def __init__(self):
        self.compute = 0.0
        self.steps = 0

    def train_step(self, net, Q, t):
        # forward over the connections that are computed (all but the other tasks' outputs) and a backward pass of about twice that
        self.compute += 3.0 * Q * net.n_connections(outs={t})
        self.steps += 1

    def test(self, net, Q, tasks):
        self.compute += Q * net.n_connections(outs=set(tasks))

    def other(self, flops):
        self.compute += flops


def learn_task(net, x, Y, t, readers, wiring, led, rate=0.5, window=100, max_steps=3000, max_hidden=None,
               protect=None, eta=0.05, grow=True, rng=None):
    """Teach task t. wiring(net, t, attr_now) -> list of node indices a new node reads. protect(net, t, attr_est)
    -> per-hidden-node scale on step sizes (or None). Records the node vector column t. Returns steps (None: not learned)."""
    Q = x.shape[0]
    net.start_task(t, readers)
    best_wrong, best_at, last = 10 ** 9, 0, 0
    est = None                                   # running attribution for task t (per hidden node)
    sgn = Y[:, t] > 0
    max_hidden = net.hmax if max_hidden is None else max_hidden
    for step in range(1, max_steps + 1):
        gW, gb, attr, out, e = net.fwd_bwd(x, Y[:, t], t, want_attr=True)
        led.train_step(net, Q, t)
        wrong = int(((out > 0) != sgn).sum())
        if est is None or len(est) != len(attr):
            old = est
            est = attr.copy()
            if old is not None:
                est[:len(old)] = (1 - eta) * old + eta * attr[:len(old)]
        else:
            est = (1 - eta) * est + eta * attr
        net.V[:net.H, t] = est
        if wrong == 0:
            return step - 1
        if wrong < best_wrong:
            best_wrong, best_at = wrong, step
        scale = protect(net, t, est) if protect is not None else None
        net.apply(gW, gb, rate, scale)
        if grow and step - max(last, best_at) >= window and net.H < max_hidden:
            src = wiring(net, t, est)
            resid = Y[:, t] - out
            net.add_hidden(src, t, x, resid)
            led.other(24 * Q * len(src))
            last = step
            best_wrong, best_at = 10 ** 9, step
            est = np.append(est, 0.0)
            est[-1] = 0.0
    a = net.forward(x, outs=[t])
    led.test(net, Q, [t])
    return max_steps if ((a[:, net.o_idx(t)] > 0) == sgn).all() else None


# ---- wiring rules (what a new node reads) -------------------------------------------------
def wire_inputs(net, t, est):
    return list(range(net.n_in))


def wire_all(net, t, est):
    return list(range(net.n_in)) + [net.h_idx(h) for h in range(net.H)]


def make_wire_vec(k=3, m=3):
    """Inputs plus the k hidden nodes most involved in the m learned tasks most related to the stuck task.
    Related: tasks whose column of node vectors points the same way (cosine) as the stuck task's current attributions
    over the nodes that exist. A node's involvement is the sum of its vector entries over those tasks."""
    def wire(net, t, est):
        base = list(range(net.n_in))
        if net.H == 0:
            return base
        done = [u for u in range(net.K) if u != t and net.has_out[u] and u < t]
        if not done:
            return base
        Vh = net.V[:net.H][:, done]
        cur = est[:net.H]
        num = Vh.T @ cur
        den = np.linalg.norm(Vh, axis=0) * (np.linalg.norm(cur) + 1e-12) + 1e-12
        cos = num / den
        order = np.argsort(-cos)[:m]
        score = Vh[:, order].sum(axis=1)
        top = np.argsort(-score)[:k]
        return base + [net.h_idx(int(h)) for h in top if score[h] > 0]
    return wire


# ---- protection rules -----------------------------------------------------------------------
def prot_none(net, t, est):
    return None


def make_prot_freeze():
    """Freeze, once, every hidden node that something already depends on; set at the start of each task by the caller."""
    return None


def freeze_dependents(net):
    dep = net.depends()
    for h in range(net.H):
        net.plast[net.h_idx(h)] = 0.0 if dep[h] else 1.0


def thaw_all(net):
    net.plast[:] = 1.0


def other_reliance(net, t):
    """r[h] in [0,1]: the largest, over the other tasks already learned, of node h's vector entry for that task divided by the
    largest entry any node has for it."""
    done = [u for u in range(net.K) if u != t and net.has_out[u] and u < t]
    if not done or net.H == 0:
        return np.zeros(net.H)
    Vh = net.V[:net.H][:, done]
    mx = Vh.max(axis=0, keepdims=True) + 1e-12
    return (Vh / mx).max(axis=1)


def make_prot_vec(lam=10.0, floor=None):
    """Plasticity of hidden node h = 1 / (1 + lam * r_h) with r_h its reliance by other tasks (fixed at the start of the task so that
    nodes added during the task are fully open). With `floor` a number in [0,1], each step also scales the node by
    floor + (1-floor) * (its current attribution for this task / the largest)."""
    state = {}

    def prot(net, t, est):
        if state.get("t") != t or state.get("H0") is None:
            state["t"] = t
            state["r"] = other_reliance(net, t)
            state["H0"] = net.H
        r = state["r"]
        s = np.ones(net.H)
        s[:len(r)] = 1.0 / (1.0 + lam * r)
        if floor is not None and len(est):
            rel = est / (est.max() + 1e-12)
            s = s * (floor + (1.0 - floor) * rel)
        return s
    return prot


# ---- a structured task set: three clearly different skills on 6 inputs (a = x0..x2, b = x3..x5, as 3-bit numbers) --------
def structured_tasks(rng, per_skill=(11, 11, 10)):
    """Skill 0: random logic on the inputs of a only. Skill 1: random logic on the inputs of b only.
    Skill 2: arithmetic and comparison of the two 3-bit numbers a and b. Returns (Y, skill_of_task) with the tasks in a
    random order (the same order for the same rng)."""
    x = truth_table_inputs(6) > 0
    a = (x[:, 0] * 1 + x[:, 1] * 2 + x[:, 2] * 4).astype(int)
    b = (x[:, 3] * 1 + x[:, 4] * 2 + x[:, 5] * 4).astype(int)
    A = random_tables(6, per_skill[0], rng, support=[0, 1, 2])
    B = random_tables(6, per_skill[1], rng, support=[3, 4, 5])
    c = [a > b, a < b, a >= b, a <= b, a == b, a != b]
    c += [((a + b) >> j) & 1 == 1 for j in range(4)]
    c += [a + b >= k for k in (3, 6, 9, 12)]
    c += [((a * b) >> j) & 1 == 1 for j in range(1, 6)]
    C = np.stack([cc.astype(float) * 2 - 1 for cc in c], axis=1)
    keep = [j for j in range(C.shape[1]) if 0 < (C[:, j] > 0).sum() < 64]
    C = C[:, keep]
    C = C[:, rng.permutation(C.shape[1])[:per_skill[2]]]
    Y = np.concatenate([A, B, C], axis=1)
    skill = np.array([0] * A.shape[1] + [1] * B.shape[1] + [2] * C.shape[1])
    order = rng.permutation(Y.shape[1])
    return Y[:, order], skill[order]


# ---- pruning an output's reads (remove connections from hidden nodes to the output of a learned task) ---------------
def prune_output(net, x, Y, t, led, order="record", rng=None):
    """Remove the largest prefix of the task's hidden-to-output connections, taken in ascending order of `order`
    (record: the node's vector entry for t; magnitude: |outgoing strength|; random), that keeps task t at accuracy 1.
    Found by bisection: each trial is one forward pass (counted). Returns the number of connections removed."""
    o = net.o_idx(t)
    cand = [h for h in range(net.H) if net.M[net.h_idx(h), o]]
    if not cand:
        return 0
    if order == "record":
        key = [net.V[h, t] for h in cand]
    elif order == "magnitude":
        key = [abs(net.W[net.h_idx(h), o]) for h in cand]
    else:
        key = list(rng.random(len(cand)))
    cand = [c for _, c in sorted(zip(key, cand))]
    saved = {h: net.W[net.h_idx(h), o] for h in cand}
    Q = x.shape[0]

    def trial(k):
        for i, h in enumerate(cand):
            net.M[net.h_idx(h), o] = i >= k
            net.W[net.h_idx(h), o] = 0.0 if i < k else saved[h]
        led.test(net, Q, [t])
        return net.accuracy(x, Y, t) == 1.0

    lo, hi = 0, len(cand)
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if trial(mid):
            lo = mid
        else:
            hi = mid - 1
    trial(lo)
    return lo

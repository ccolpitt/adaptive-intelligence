"""Extension of the core network (growing_networks/core/network.py, version 0.2) with the two things the core does not have yet:
  operation 11, set a node's activation function (a per-node choice from the menu tanh, relu, sigmoid, identity), and
  a delay on every connection (0: arrives in the same step; d >= 1: the value the source node had d steps ago).
It subclasses the core network, so operations 1 to 10 are the core's own. Nothing in growing_networks/core/ is edited; the proposal
for putting this into the core is on the message board and in docs/formal-language.md section 5.8.

A connection from i to j with delay 0 must run from an earlier node to a later one (so the delay-0 connections can have no loop);
a connection with delay >= 1 may run between any two nodes, including from a node to itself or from an output back to a hidden node.
There is at most one connection for a pair (i, j). At step 0 every delayed value is 0.

Training uses backpropagation through time: the network is unrolled over the steps of a stream and the gradient is the exact
gradient of the loss summed over the steps that carry an answer (checked against finite differences in test_ext.py).
"""
import numpy as np
from growing_networks.core.network import Network, SQUASH

MENU = ("tanh", "relu", "sigmoid", "identity")
LOSSES = ("squared", "cross_entropy")


class ExtNetwork(Network):
    def __init__(self, n_inputs, n_outputs, hidden_squash="tanh", output_squash="identity", **kw):
        super().__init__(n_inputs, n_outputs, hidden_squash, output_squash, **kw)
        n = self.n_nodes
        self.delay = np.zeros((n, n), int)
        self.act_name = [None] * n_inputs + [output_squash] * n_outputs      # per node; None for an input

    # --- the structure arrays follow every node insertion and removal
    def add_node(self, bias=0.0, before=None, activation=None):
        pos = self.kind.index("out") if before is None else self.index(before)
        new = super().add_node(bias, before)
        self.delay = np.insert(np.insert(self.delay, pos, 0, axis=0), pos, 0, axis=1)
        self.act_name.insert(pos, activation or self.hidden_squash)
        return new

    def remove_node(self, node):
        pos = self.index(node)
        super().remove_node(node)
        self.delay = np.delete(np.delete(self.delay, pos, axis=0), pos, axis=1)
        del self.act_name[pos]

    def add_connection(self, src, dst, weight=0.0, delay=0):
        """Operation 3 with a delay. Delay 0 needs src earlier than dst, as in the core."""
        i, j = self.index(src), self.index(dst)
        if delay < 0 or int(delay) != delay:
            raise ValueError("a delay is a whole number of steps, 0 or more")
        if delay == 0:
            super().add_connection(src, dst, weight)
        else:
            if self.kind[j] == "in":
                raise ValueError("an input node cannot receive a connection")
            if self.exists[i, j]:
                raise ValueError(f"{src} -> {dst} already exists")
            self.exists[i, j] = True
            self.weight[i, j] = weight
            self.plasticity[i, j] = 1.0
            self._record("add_connection", src=src, dst=dst, weight=float(weight), delay=int(delay))
        self.delay[i, j] = int(delay)

    def remove_connection(self, src, dst):
        super().remove_connection(src, dst)
        self.delay[self.index(src), self.index(dst)] = 0

    def set_activation(self, node, name):
        """Operation 11: node's activation function becomes `name` (one of MENU). An input node has none."""
        if name not in MENU:
            raise ValueError(f"unknown activation function {name!r}; choose from {MENU}")
        j = self.index(node)
        if self.kind[j] == "in":
            raise ValueError("an input node has no activation function")
        self.act_name[j] = name
        self._record("set_activation", node=node, name=name)

    # --- the static (one-step) view the interpreter uses: a question is a single step; delayed connections read zeros
    def run(self, x, silence=()):
        x = np.asarray(x, float)
        if x.ndim == 1:
            x = x[None, :]
        out = self.run_stream(x[None], silence)[0]
        self._act = self._acts[0]
        return out

    def error_and_slopes(self, x, y):
        """As the core's, with each node's own activation function; delay-0 connections only. Slopes are given for every pair."""
        y = np.asarray(y, float)
        if y.ndim == 1:
            y = y[:, None]
        out = self.run(x)
        act = self._act
        n_cases = act.shape[0]
        diff = out - y
        error = float(0.5 * (diff ** 2).sum() / n_cases)
        d_act = np.zeros_like(act)
        out_pos = [j for j, k in enumerate(self.kind) if k == "out"]
        d_act[:, out_pos] = diff / n_cases
        w = self.weight * self.exists * (self.delay == 0)
        g_w, g_b = np.zeros_like(self.weight), np.zeros_like(self.bias)
        for j in range(self.n_nodes - 1, -1, -1):
            if self.kind[j] == "in":
                continue
            d_z = d_act[:, j] * SQUASH[self.act_name[j]][1](act[:, j])
            g_b[j] = d_z.sum()
            g_w[:j, j] = act[:, :j].T @ d_z
            d_act[:, :j] += np.outer(d_z, w[:j, j])
        for i in out_pos:
            g_w[i, :] = 0.0
        return error, g_w, g_b

    def copy(self):
        other = super().copy()
        other.__class__ = type(self)
        return other

    def to_dict(self):
        d = super().to_dict()
        d["extended"] = True
        for node, name in zip(d["nodes"], self.act_name):
            node["activation"] = name
        for c in d["connections"]:
            c["delay"] = int(self.delay[self.index(c["from"]), self.index(c["to"])])
        return d

    @classmethod
    def from_dict(cls, d):
        base = Network.from_dict(d)
        net = cls.__new__(cls)
        net.__dict__.update(base.__dict__)
        n = net.n_nodes
        net.delay = np.zeros((n, n), int)
        net.act_name = [None] * n
        for node in d["nodes"]:
            default = None if node["kind"] == "in" else (d["hidden_squash"] if node["kind"] == "hid" else d["output_squash"])
            net.act_name[net.index(node["id"])] = node.get("activation", default)
        for c in d["connections"]:
            net.delay[net.index(c["from"]), net.index(c["to"])] = c.get("delay", 0)
        return net

    # --- running a stream
    def run_stream(self, xs, silence=()):
        """xs: steps x questions x inputs. Returns (outputs steps x questions x outputs); keeps every activation in self._acts."""
        xs = np.asarray(xs, float)
        T, Q, _ = xs.shape
        N = self.n_nodes
        silent = {self.index(s) for s in silence}
        acts = np.zeros((T, Q, N))
        w = self.weight * self.exists
        for t in range(T):
            col = 0
            for j in range(N):
                if self.kind[j] == "in":
                    acts[t, :, j] = xs[t, :, col]
                    col += 1
                    continue
                z = np.full(Q, self.bias[j])
                for i in np.nonzero(self.exists[:, j])[0]:
                    d = self.delay[i, j]
                    if t - d >= 0:
                        z = z + w[i, j] * acts[t - d, :, i]
                acts[t, :, j] = 0.0 if j in silent else SQUASH[self.act_name[j]][0](z)
        self._acts = acts
        return acts[:, :, [j for j, k in enumerate(self.kind) if k == "out"]]

    def loss_and_gradient(self, xs, ys, mask, loss="cross_entropy"):
        """Mean loss over the answered (step, question) pairs and its exact gradient by backpropagation through time.
        ys: steps x questions x outputs (targets +1 / -1); mask: steps x questions, true where the step carries an answer.
        Returns (loss, weight gradient (same shape as weight), bias gradient)."""
        out = self.run_stream(xs)
        acts = self._acts
        T, Q, N = acts.shape
        n_ans = max(int(mask.sum()), 1)
        out_pos = [j for j, k in enumerate(self.kind) if k == "out"]
        d_act = np.zeros_like(acts)
        m = mask[:, :, None]
        if loss == "squared":
            L = 0.5 * float(((out - ys) ** 2 * m).sum()) / n_ans
            d_act[:, :, out_pos] = (out - ys) * m / n_ans
        elif loss == "cross_entropy":          # the output's own value is read as a score, answer +1 or -1: log(1 + exp(-y a))
            L = float((np.logaddexp(0, -ys * out) * m).sum()) / n_ans
            d_act[:, :, out_pos] = -ys / (1.0 + np.exp(ys * out)) * m / n_ans
        else:
            raise ValueError(loss)
        w = self.weight * self.exists
        gw, gb = np.zeros_like(self.weight), np.zeros_like(self.bias)
        for t in range(T - 1, -1, -1):
            for j in range(N - 1, -1, -1):
                if self.kind[j] == "in":
                    continue
                dz = d_act[t, :, j] * SQUASH[self.act_name[j]][1](acts[t, :, j])
                gb[j] += dz.sum()
                for i in np.nonzero(self.exists[:, j])[0]:
                    d = self.delay[i, j]
                    if t - d >= 0:
                        gw[i, j] += acts[t - d, :, i] @ dz
                        d_act[t - d, :, i] += dz * w[i, j]
        return L, gw, gb

    def accuracy(self, xs, ys, mask):
        out = self.run_stream(xs)
        ok = (np.sign(out) == np.sign(ys)) | ~mask[:, :, None]
        return float(ok.all(axis=(0, 2)).mean())

    def step_accuracy(self, xs, ys, mask):
        """Share of answered (step, question) pairs the network gets right."""
        out = self.run_stream(xs)
        ok = (np.sign(out) == np.sign(ys))[mask[:, :, None].repeat(out.shape[2], 2)]
        return float(ok.mean())

    def memory_numbers(self):
        """Stored numbers for the work count: weights, biases, delays (one per connection)."""
        return {"weights": int(self.exists.sum()), "biases": int(sum(k != "in" for k in self.kind)),
                "delays": int(self.exists.sum())}


def adam_train(net, xs, ys, mask, steps, rate=0.02, loss="cross_entropy", b1=0.9, b2=0.999, eps=1e-8):
    """Adam on every connection and bias, exactly the strategy opt-adam.json's update (section 7 of the definitions page)."""
    mw, vw, mb, vb = (np.zeros_like(net.weight), np.zeros_like(net.weight), np.zeros_like(net.bias), np.zeros_like(net.bias))
    hist = []
    for t in range(1, steps + 1):
        L, gw, gb = net.loss_and_gradient(xs, ys, mask, loss)
        mw = b1 * mw + (1 - b1) * gw
        vw = b2 * vw + (1 - b2) * gw ** 2
        mb = b1 * mb + (1 - b1) * gb
        vb = b2 * vb + (1 - b2) * gb ** 2
        dw = -rate * (mw / (1 - b1 ** t)) / (np.sqrt(vw / (1 - b2 ** t)) + eps)
        db = -rate * (mb / (1 - b1 ** t)) / (np.sqrt(vb / (1 - b2 ** t)) + eps)
        net.weight += net.plasticity * dw * net.exists
        net.bias += net.bias_plasticity * db * np.array([k != "in" for k in net.kind])
        hist.append(L)
    return hist


def same_as_last(length=4):
    """The first task that needs memory: 'is this input the same as the one before it?'. A question is a whole stream of `length`
    inputs, each +1 or -1; the answer at every step but the first is +1 if the input equals the one before and -1 if it differs.
    The task is complete: all 2**length streams. Returns (xs, ys, mask) in the shapes loss_and_gradient takes."""
    streams = np.array([[1.0 if (s >> k) & 1 else -1.0 for k in range(length)] for s in range(2 ** length)])
    xs = streams.T[:, :, None]                                   # steps x questions x 1
    ys = np.zeros_like(xs)
    ys[1:] = np.where(xs[1:] == xs[:-1], 1.0, -1.0)
    mask = np.ones(xs.shape[:2], bool)
    mask[0] = False
    return xs, ys, mask


def memory_network(rng, delayed=True, hidden=2, scale=0.5):
    """The smallest network that can do it with one delayed connection: input x; a reads x now; b reads x one step ago (the one delayed
    connection); `hidden` nodes read a and b (a hidden node reading hidden nodes); the output reads those. With delayed=False
    node b is left out of reach (no delayed connection), which is the control: the network sees only the present input."""
    net = ExtNetwork(1, 1, hidden_squash="tanh", output_squash="identity")
    x, o = net.input_ids[0], net.output_ids[0]
    a, b = net.add_node(), net.add_node()
    cs = [net.add_node() for _ in range(hidden)]
    net.add_connection(x, a, float(rng.normal(0, scale)))
    net.add_connection(x, b, float(rng.normal(0, scale)), delay=1 if delayed else 0)
    for c in cs:
        net.add_connection(a, c, float(rng.normal(0, scale)))
        net.add_connection(b, c, float(rng.normal(0, scale)))
        net.add_connection(c, o, float(rng.normal(0, scale)))
    return net

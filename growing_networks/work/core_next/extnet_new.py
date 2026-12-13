"""Extension of the core network, now a thin layer over it (round five).

Until core network 0.3 the per-node activation function (operation 11) and the delay on a connection lived only here. They are in
growing_networks/core/network.py now, and this file keeps the old names working on top of it: ExtNetwork is the core Network with
output_squash defaulting to identity, every node's activation function stored by name (act_name never None), `to_dict` marking
"extended": true, `loss_and_gradient(xs, ys, mask, loss)` (cross-entropy by default) returning (loss, weight gradient, bias gradient),
and the stream helpers accuracy, step_accuracy and memory_numbers. The round-four file is kept as extnet_v05_backup.py.
"""
import numpy as np
from growing_networks.core.network import Network, SQUASH

MENU = ("tanh", "relu", "sigmoid", "identity")
LOSSES = ("squared", "cross_entropy")


class ExtNetwork(Network):
    def __init__(self, n_inputs, n_outputs, hidden_squash="tanh", output_squash="identity", **kw):
        super().__init__(n_inputs, n_outputs, hidden_squash, output_squash, **kw)
        self.act_name = [None] * n_inputs + [self.output_squash] * n_outputs      # per node; None for an input

    def add_node(self, bias=0.0, before=None, activation=None):
        return super().add_node(bias, before, activation or self.hidden_squash)

    def set_activation(self, node, name, gate=False):
        """Operation 11: node's activation function becomes `name` (one of MENU). An input node has none."""
        if not gate and name not in MENU:
            raise ValueError(f"unknown activation function {name!r}; choose from {MENU}")
        super().set_activation(node, name, gate)

    def to_dict(self):
        d = super().to_dict()
        d["extended"] = True
        for node, name in zip(d["nodes"], self.act_name):
            if name is not None:
                node["activation"] = name
        return d

    @classmethod
    def from_dict(cls, d):
        base = Network.from_dict(d)
        net = cls.__new__(cls)
        net.__dict__.update(base.__dict__)
        for k, nm in enumerate(net.act_name):
            if net.kind[k] != "in" and nm is None:
                net.act_name[k] = net.hidden_squash if net.kind[k] == "hid" else net.output_squash
        return net

    def loss_and_gradient(self, xs, ys, mask, loss="cross_entropy"):
        """Mean loss over the answered (step, question) pairs and its exact gradient by backpropagation through time.
        Returns (loss, weight gradient (same shape as weight), bias gradient)."""
        L, gw, gb, _ = self.loss_and_gradients(xs, ys, mask, loss)
        return L, gw, gb

    def accuracy(self, xs, ys, mask):
        return self.stream_accuracy(xs, ys, mask)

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

"""A small network that can be changed one piece at a time.

This file is the "network" component (see components.json for its version).

A network here is a set of nodes and the connections between them. Signals
flow one way: from the input nodes, through any hidden nodes, to the output
nodes. Each node adds up what arrives on its incoming connections, adds its
own bias, and passes the total through an activation function.

The network can only be changed through the ten basic operations below. That
restriction is the point of this file: every way of teaching the network,
including ordinary gradient descent, has to be written as a sequence of these
operations, so two teaching strategies can be compared step for step.

The ten basic operations
    1. add_node              create a hidden node
    2. remove_node           delete a hidden node and its connections
    3. add_connection        connect one node to a later one
    4. remove_connection     delete a connection
    5. change_weight(+)      strengthen a connection
    6. change_weight(-)      weaken a connection (the strength may go negative)
    7. change_bias(+)        raise a node's bias
    8. change_bias(-)        lower a node's bias
    9. change_plasticity(+)  make a connection or a bias easier to change
    10. change_plasticity(-) make it harder to change (0 means frozen)

Plasticity is a number from 0 to 1 attached to every connection and every
bias. Any change to a strength or a bias is multiplied by it. A new network
has plasticity 1 everywhere, so plasticity does nothing until a rule uses it.

Gradient descent is NOT a basic operation. It is a recipe that works out, for
one task, how much each strength and bias should move, and then calls
operations 5 to 8. It never calls 1 to 4, which is why a network trained by
gradient descent alone can never change its own shape.

What this version does not have: connections that loop back (memory), and
signals that act on a whole region at once. Both are expected to become
operations when a task needs them. Adding an operation is a recorded change
with a new version number.
"""

from __future__ import annotations

from collections import Counter

import numpy as np

VERSION = "0.2"


def _sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))


# The activation functions. name -> (function, slope written in terms of the
# function's own output). ACTIVATIONS is the plain name; SQUASH is the old one.
SQUASH = {
    "tanh": (np.tanh, lambda a: 1.0 - a * a),
    "sigmoid": (_sigmoid, lambda a: a * (1.0 - a)),
    "relu": (lambda z: np.maximum(z, 0.0), lambda a: (a > 0).astype(float)),
    "identity": (lambda z: z, lambda a: np.ones_like(a)),
}
ACTIVATIONS = SQUASH


class Network:
    """Nodes are held in the order signals pass through them: inputs first,
    hidden nodes in the middle, outputs last. A connection may only run from
    an earlier node to a later one, so there are no loops.

    Every node has an id that never changes, even when other nodes are added
    or removed. All operations take ids, never positions.
    """

    def __init__(self, n_inputs, n_outputs, hidden_squash="tanh", output_squash="tanh",
                 hidden_activation=None, output_activation=None):
        # "Activation function" is the name used in all reports. The older
        # names hidden_squash and output_squash are kept so existing code and
        # saved networks keep working.
        hidden_squash = hidden_activation or hidden_squash
        output_squash = output_activation or output_squash
        if hidden_squash not in SQUASH or output_squash not in SQUASH:
            raise ValueError(f"unknown activation function; choose from {sorted(SQUASH)}")
        n = n_inputs + n_outputs
        self.n_inputs = n_inputs
        self.n_outputs = n_outputs
        self.hidden_squash = hidden_squash
        self.output_squash = output_squash
        self.kind = ["in"] * n_inputs + ["out"] * n_outputs
        self.node_id = list(range(n))
        self._next_id = n
        self.bias = np.zeros(n)
        self.bias_plasticity = np.ones(n)
        self.weight = np.zeros((n, n))          # weight[i, j]: strength from i to j
        self.exists = np.zeros((n, n), bool)    # exists[i, j]: is there a connection
        self.plasticity = np.ones((n, n))
        self.op_counts = Counter()              # how many times each operation ran
        self.log = []                           # every change of shape, in order
        self.step = 0                           # advanced by the caller, for the log

    # ------------------------------------------------------------ looking
    @property
    def hidden_activation(self):
        return self.hidden_squash

    @property
    def output_activation(self):
        return self.output_squash

    def index(self, node):
        try:
            return self.node_id.index(node)
        except ValueError:
            raise KeyError(f"no node with id {node}") from None

    @property
    def input_ids(self):
        return [i for i, k in zip(self.node_id, self.kind) if k == "in"]

    @property
    def hidden_ids(self):
        return [i for i, k in zip(self.node_id, self.kind) if k == "hid"]

    @property
    def output_ids(self):
        return [i for i, k in zip(self.node_id, self.kind) if k == "out"]

    @property
    def n_nodes(self):
        return len(self.kind)

    @property
    def n_hidden(self):
        return self.kind.count("hid")

    @property
    def n_connections(self):
        return int(self.exists.sum())

    def connections(self):
        """Every connection as (from id, to id, strength, plasticity)."""
        out = []
        for i, j in zip(*np.nonzero(self.exists)):
            out.append((self.node_id[i], self.node_id[j],
                        float(self.weight[i, j]), float(self.plasticity[i, j])))
        return out

    def has_connection(self, src, dst):
        return bool(self.exists[self.index(src), self.index(dst)])

    def size(self):
        return {"nodes": self.n_nodes, "hidden": self.n_hidden,
                "connections": self.n_connections}

    # ------------------------------------------- the ten basic operations
    def add_node(self, bias=0.0, before=None):
        """Operation 1. Create a hidden node with no connections.

        It is placed just before the first output node, or just before the
        node `before` (which must not be an input). Returns the new id.
        """
        pos = self.kind.index("out") if before is None else self.index(before)
        if self.kind[pos] == "in":
            raise ValueError("a hidden node cannot be placed before an input")
        new = self._next_id
        self._next_id += 1
        self.kind.insert(pos, "hid")
        self.node_id.insert(pos, new)
        self.bias = np.insert(self.bias, pos, bias)
        self.bias_plasticity = np.insert(self.bias_plasticity, pos, 1.0)
        for name, fill in (("weight", 0.0), ("exists", False), ("plasticity", 1.0)):
            a = getattr(self, name)
            a = np.insert(np.insert(a, pos, fill, axis=0), pos, fill, axis=1)
            setattr(self, name, a)
        self._record("add_node", node=new, bias=float(bias))
        return new

    def remove_node(self, node):
        """Operation 2. Delete a hidden node and every connection touching it."""
        pos = self.index(node)
        if self.kind[pos] != "hid":
            raise ValueError("only hidden nodes can be removed")
        lost = int(self.exists[pos, :].sum() + self.exists[:, pos].sum())
        del self.kind[pos]
        del self.node_id[pos]
        self.bias = np.delete(self.bias, pos)
        self.bias_plasticity = np.delete(self.bias_plasticity, pos)
        for name in ("weight", "exists", "plasticity"):
            a = getattr(self, name)
            setattr(self, name, np.delete(np.delete(a, pos, axis=0), pos, axis=1))
        self._record("remove_node", node=node, connections_lost=lost)

    def add_connection(self, src, dst, weight=0.0):
        """Operation 3. Connect `src` to a later node `dst`."""
        i, j = self.index(src), self.index(dst)
        if i >= j:
            raise ValueError("a connection must run from an earlier node to a later one")
        if self.kind[j] == "in":
            raise ValueError("an input node cannot receive a connection")
        if self.kind[i] == "out":
            raise ValueError("an output node cannot send a connection")
        if self.exists[i, j]:
            raise ValueError(f"{src} -> {dst} already exists")
        self.exists[i, j] = True
        self.weight[i, j] = weight
        self.plasticity[i, j] = 1.0
        self._record("add_connection", src=src, dst=dst, weight=float(weight))

    def remove_connection(self, src, dst):
        """Operation 4. Delete a connection."""
        i, j = self.index(src), self.index(dst)
        if not self.exists[i, j]:
            raise ValueError(f"{src} -> {dst} does not exist")
        old = float(self.weight[i, j])
        self.exists[i, j] = False
        self.weight[i, j] = 0.0
        self.plasticity[i, j] = 1.0
        self._record("remove_connection", src=src, dst=dst, weight_was=old)

    def change_weight(self, src, dst, delta):
        """Operations 5 and 6. Move a connection's strength by delta times its
        plasticity. A positive delta strengthens, a negative delta weakens."""
        i, j = self.index(src), self.index(dst)
        if not self.exists[i, j]:
            raise ValueError(f"{src} -> {dst} does not exist")
        self.weight[i, j] += self.plasticity[i, j] * delta
        self.op_counts["change_weight"] += 1

    def change_bias(self, node, delta):
        """Operations 7 and 8. Move a node's bias by delta times its plasticity."""
        j = self.index(node)
        if self.kind[j] == "in":
            raise ValueError("an input node has no bias")
        self.bias[j] += self.bias_plasticity[j] * delta
        self.op_counts["change_bias"] += 1

    def change_plasticity(self, delta, src=None, dst=None, node=None):
        """Operations 9 and 10. Move the plasticity of one connection (give
        src and dst) or of one bias (give node). The result stays in 0 to 1."""
        if node is not None:
            j = self.index(node)
            self.bias_plasticity[j] = float(np.clip(self.bias_plasticity[j] + delta, 0, 1))
            self._record("change_plasticity", node=node, now=float(self.bias_plasticity[j]))
        else:
            i, j = self.index(src), self.index(dst)
            if not self.exists[i, j]:
                raise ValueError(f"{src} -> {dst} does not exist")
            self.plasticity[i, j] = float(np.clip(self.plasticity[i, j] + delta, 0, 1))
            self._record("change_plasticity", src=src, dst=dst, now=float(self.plasticity[i, j]))

    # ------------------------------ many basic operations in one call
    def change_all(self, weight_delta, bias_delta):
        """The same as calling change_weight on every existing connection and
        change_bias on every node, with the deltas given as whole arrays.
        It exists only for speed. It cannot change the network's shape."""
        self.weight += self.plasticity * weight_delta * self.exists
        not_input = np.array([k != "in" for k in self.kind])
        self.bias += self.bias_plasticity * bias_delta * not_input
        self.op_counts["change_weight"] += self.n_connections
        self.op_counts["change_bias"] += int(not_input.sum())

    # ------------------------------------------------------------ running
    def run(self, x, silence=()):
        """Feed a batch of inputs through the network.

        x has one row per case and one column per input node. Returns one row
        per case and one column per output node. Nodes listed in `silence`
        are forced to output zero, which is how we ask "what breaks if this
        node is taken away?" without changing the network.
        """
        x = np.asarray(x, float)
        if x.ndim == 1:
            x = x[None, :]
        if x.shape[1] != self.n_inputs:
            raise ValueError(f"expected {self.n_inputs} input columns, got {x.shape[1]}")
        silent = {self.index(s) for s in silence}
        act = np.zeros((x.shape[0], self.n_nodes))
        w = self.weight * self.exists
        col = 0
        for j, kind in enumerate(self.kind):
            if kind == "in":
                act[:, j] = x[:, col]
                col += 1
            else:
                f = SQUASH[self.hidden_squash if kind == "hid" else self.output_squash][0]
                act[:, j] = f(act[:, :j] @ w[:j, j] + self.bias[j])
            if j in silent:
                act[:, j] = 0.0
        self._act = act
        return act[:, [j for j, k in enumerate(self.kind) if k == "out"]]

    def error_and_slopes(self, x, y):
        """How wrong the network is on a batch, and which way each strength
        and bias would have to move to be less wrong.

        The error is half the squared difference between output and target,
        averaged over the cases. Returns (error, weight slopes, bias slopes).
        A slope is reported for every pair of nodes, including pairs with no
        connection: for those it says how much a NEW connection would help,
        which is the signal a growth rule can read.
        """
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
        w = self.weight * self.exists
        g_w = np.zeros_like(self.weight)
        g_b = np.zeros_like(self.bias)
        for j in range(self.n_nodes - 1, -1, -1):
            kind = self.kind[j]
            if kind == "in":
                continue
            slope = SQUASH[self.hidden_squash if kind == "hid" else self.output_squash][1]
            d_z = d_act[:, j] * slope(act[:, j])
            g_b[j] = d_z.sum()
            g_w[:j, j] = act[:, :j].T @ d_z
            d_act[:, :j] += np.outer(d_z, w[:j, j])
        # an output node cannot send a connection, so no slope is offered there
        for i in out_pos:
            g_w[i, :] = 0.0
        return error, g_w, g_b

    def gradient_step(self, x, y, rate):
        """One step of ordinary gradient descent, written as basic operations:
        move every existing strength and every bias a little way downhill.
        Returns the error measured before the move."""
        error, g_w, g_b = self.error_and_slopes(x, y)
        self.change_all(-rate * g_w, -rate * g_b)
        self.op_counts["gradient_step"] += 1
        return error

    # ------------------------------------------------------ saving, copying
    def copy(self):
        other = Network.__new__(Network)
        for k, v in self.__dict__.items():
            if isinstance(v, np.ndarray):
                setattr(other, k, v.copy())
            elif isinstance(v, (list, Counter)):
                setattr(other, k, type(v)(v))
            else:
                setattr(other, k, v)
        other.__dict__.pop("_act", None)
        return other

    def to_dict(self):
        """Everything needed to rebuild this exact network."""
        return {
            "network_version": VERSION,
            "n_inputs": self.n_inputs, "n_outputs": self.n_outputs,
            "hidden_squash": self.hidden_squash, "output_squash": self.output_squash,
            "nodes": [{"id": i, "kind": k, "bias": float(b), "bias_plasticity": float(p)}
                      for i, k, b, p in zip(self.node_id, self.kind, self.bias, self.bias_plasticity)],
            "connections": [{"from": s, "to": d, "weight": w, "plasticity": p}
                            for s, d, w, p in self.connections()],
        }

    @classmethod
    def from_dict(cls, d):
        net = cls(d["n_inputs"], d["n_outputs"], d["hidden_squash"], d["output_squash"])
        outs = [n for n in d["nodes"] if n["kind"] == "out"]
        ins = [n for n in d["nodes"] if n["kind"] == "in"]
        net.node_id = [n["id"] for n in ins] + [n["id"] for n in outs]
        net._next_id = max(n["id"] for n in d["nodes"]) + 1
        for n in d["nodes"]:
            if n["kind"] == "hid":
                pos = net.kind.index("out")
                net.kind.insert(pos, "hid")
                net.node_id.insert(pos, n["id"])
                net.bias = np.insert(net.bias, pos, 0.0)
                net.bias_plasticity = np.insert(net.bias_plasticity, pos, 1.0)
                for name, fill in (("weight", 0.0), ("exists", False), ("plasticity", 1.0)):
                    a = getattr(net, name)
                    setattr(net, name, np.insert(np.insert(a, pos, fill, axis=0), pos, fill, axis=1))
        for n in d["nodes"]:
            j = net.index(n["id"])
            net.bias[j] = n["bias"]
            net.bias_plasticity[j] = n["bias_plasticity"]
        for c in d["connections"]:
            i, j = net.index(c["from"]), net.index(c["to"])
            net.exists[i, j] = True
            net.weight[i, j] = c["weight"]
            net.plasticity[i, j] = c["plasticity"]
        net.op_counts = Counter()
        net.log = []
        return net

    # ------------------------------------------------------------ internal
    def _record(self, op, **details):
        self.op_counts[op] += 1
        self.log.append({"step": self.step, "op": op, **details})


# ---------------------------------------------------------------- recipes
# Convenience recipes. Each is built ONLY from the basic operations above, so
# anything they do could be written out by hand.

def connect_inputs_to_outputs(net, rng, scale=0.1):
    """Connect every input to every output with a small random strength."""
    for s in net.input_ids:
        for d in net.output_ids:
            if not net.has_connection(s, d):
                net.add_connection(s, d, float(rng.normal(0, scale)))


def add_connected_node(net, rng, scale=0.1, sources=None, targets=None):
    """Add one hidden node, fed by `sources` (default: every input) and
    feeding `targets` (default: every output), with small random strengths."""
    new = net.add_node()
    for s in (net.input_ids if sources is None else sources):
        net.add_connection(s, new, float(rng.normal(0, scale)))
    for d in (net.output_ids if targets is None else targets):
        net.add_connection(new, d, float(rng.normal(0, scale)))
    return new

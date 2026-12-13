"""A small network that can be changed one piece at a time.

This file is the "network" component (see components.json for its version).

VERSION 0.3 (round five, written by the agent `core`). What changed since 0.2
(nothing that 0.2 could do behaves differently, apart from rounding of about
1e-16 in the batch path; saved 0.2 networks load; every old name still works):
  * Each node has its own activation function (operation 11, set_activation).
    hidden_squash / output_squash remain the defaults for nodes that were not
    given one.
  * A connection has a delay (add_connection(..., delay=d)). A connection with
    delay 0 must run from an earlier node to a later one, as before. A
    connection with delay d >= 1 reads the value its source had d steps ago and
    may run between any two nodes (a node to itself, an output back to a hidden
    node), except into an input. So a loop is allowed only through a delay.
    Questions that are streams (steps x questions x inputs) are run with
    run_stream and trained by backpropagation through time.
  * A second kind of connection, the signed gate (add_connection(..., kind="gate")).
    The source's value multiplies the target's OUTPUT instead of adding to its
    total. See "The gate" below.
  * Cross-entropy loss beside squared error (loss="cross_entropy").
  * The count of work: compute (multiplications and additions actually
    performed: forward, backward, update) and memory (stored numbers); set
    net.track_work = True and read net.work, net.memory().
  * A matrix path for whole batches. run and error_and_slopes group the nodes
    into levels (a node's level is one more than the highest level of what it
    reads) and do one matrix product per level. run(x, fast=False) is the
    node-by-node form and gives the same numbers up to rounding.

The gate
    A gate connection (u ~> v) has a weight h_uv, a plasticity, and is delay 0.
    A node v with at least one gate connection arriving has
        s_v = sum over gate connections (u ~> v) of  h_uv * a_u
        m_v = psi_v(s_v)                         (psi_v: tanh, sigmoid or hard_signed)
        a_v = m_v * phi_v(z_v)                   (z_v as usual, phi_v its activation)
    A node with no gate connection has m_v = 1. tanh gives a signed multiplier
    from -1 to +1; sigmoid gives 0 to 1; hard_signed is -1, 0 or +1 in the
    forward pass with the gradient of tanh passed straight through, so that a
    gated-off node is exactly zero and costs nothing.
    Gradient: with d_a the error signal arriving at a_v,
        d(loss)/d z_v   = d_a * m_v * phi'(z_v)
        d(loss)/d s_v   = d_a * phi_v(z_v) * psi'(s_v)
        d(loss)/d h_uv  = a_u * d(loss)/d s_v        (and d_a_u += h_uv * d(loss)/d s_v)
    Operations: add / remove a gate connection is operation 3 / 4 with kind="gate";
    strengthening or weakening its weight is operations 5 / 6 with kind="gate";
    its plasticity is operations 9 / 10 with kind="gate"; psi_v is set by operation 11
    with gate=True. A gate source is any earlier non-output node (so a task-name
    input node is the usual source).

The basic operations
    1. add_node              create a hidden node
    2. remove_node           delete a hidden node and its connections
    3. add_connection        connect one node to another (kind add or gate; a delay)
    4. remove_connection     delete a connection
    5. change_weight(+)      strengthen a connection
    6. change_weight(-)      weaken a connection (the strength may go negative)
    7. change_bias(+)        raise a node's bias
    8. change_bias(-)        lower a node's bias
    9. change_plasticity(+)  make a connection or a bias easier to change
    10. change_plasticity(-) make it harder to change (0 means frozen)
    11. set_activation       choose a node's activation function (or its gate's)

Plasticity is a number from 0 to 1 attached to every connection and every
bias. Any change to a strength or a bias is multiplied by it. A new network
has plasticity 1 everywhere, so plasticity does nothing until a rule uses it.

Gradient descent is NOT a basic operation. It is a recipe that works out, for
one task, how much each strength and bias should move, and then calls
operations 5 to 8. It never calls 1 to 4.

Not here yet: an operation that changes a node vector (operation 12), delays on
gates, and signals that act on a whole region at once.
"""

from __future__ import annotations

from collections import Counter

import numpy as np

VERSION = "0.3"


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

# The gate's own function psi, written as name -> (function of s, slope as a function of s).
GATE_FUNCTIONS = {
    "tanh": (np.tanh, lambda s: 1.0 - np.tanh(s) ** 2),
    "sigmoid": (_sigmoid, lambda s: _sigmoid(s) * (1.0 - _sigmoid(s))),
    "hard_signed": (lambda s: np.where(np.abs(np.tanh(s)) > 0.5, np.sign(s), 0.0),
                    lambda s: 1.0 - np.tanh(s) ** 2),
    # 0 or 1 in the forward pass (1 when sigmoid(s) > 0.5), with the gradient of the sigmoid passed straight through
    "hard_unsigned": (lambda s: (s > 0).astype(float), lambda s: _sigmoid(s) * (1.0 - _sigmoid(s))),
}
LOSSES = ("squared", "cross_entropy")


def _hi(cols):
    return (cols.stop if isinstance(cols, slice) else int(cols[-1]) + 1)


def _softplus(x):
    return np.logaddexp(0.0, x)


class Network:
    """Nodes are held in the order signals pass through them: inputs first,
    hidden nodes in the middle, outputs last. A connection with delay 0 may
    only run from an earlier node to a later one, so there are no loops
    without a delay.

    Every node has an id that never changes, even when other nodes are added
    or removed. All operations take ids, never positions.
    """

    def __init__(self, n_inputs, n_outputs, hidden_squash="tanh", output_squash="tanh",
                 hidden_activation=None, output_activation=None):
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
        self.delay = np.zeros((n, n), int)      # delay[i, j]: steps a value takes along i -> j
        self.act_name = [None] * n              # None: the default for the node's kind
        self.gate_weight = np.zeros((n, n))     # gate_weight[i, j]: gate strength from i to j
        self.gate_exists = np.zeros((n, n), bool)
        self.gate_plasticity = np.ones((n, n))
        self.gate_name = [None] * n             # None: tanh
        self.op_counts = Counter()              # how many times each operation ran
        self.log = []                           # every change of shape, in order
        self.step = 0                           # advanced by the caller, for the log
        self.track_work = False                 # when True, run / gradients add to self.work
        self.work = Counter()

    # ------------------------------------------------------------ looking
    @property
    def hidden_activation(self):
        return self.hidden_squash

    @property
    def output_activation(self):
        return self.output_squash

    def activation_of(self, node):
        """The activation function name in force for a node (None for an input)."""
        j = self.index(node) if node in self.node_id else node
        return self._act_names()[j]

    def _act_names(self):
        out = []
        for k, a in zip(self.kind, self.act_name):
            if k == "in":
                out.append(None)
            elif a is not None:
                out.append(a)
            else:
                out.append(self.hidden_squash if k == "hid" else self.output_squash)
        return out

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

    @property
    def n_gates(self):
        return int(self.gate_exists.sum())

    def connections(self):
        """Every ordinary connection as (from id, to id, strength, plasticity)."""
        out = []
        for i, j in zip(*np.nonzero(self.exists)):
            out.append((self.node_id[i], self.node_id[j],
                        float(self.weight[i, j]), float(self.plasticity[i, j])))
        return out

    def gates(self):
        """Every gate connection as (from id, to id, strength, plasticity)."""
        out = []
        for i, j in zip(*np.nonzero(self.gate_exists)):
            out.append((self.node_id[i], self.node_id[j],
                        float(self.gate_weight[i, j]), float(self.gate_plasticity[i, j])))
        return out

    def has_connection(self, src, dst, kind="add"):
        e = self.gate_exists if kind == "gate" else self.exists
        return bool(e[self.index(src), self.index(dst)])

    def size(self):
        return {"nodes": self.n_nodes, "hidden": self.n_hidden,
                "connections": self.n_connections}

    def memory(self, rule_state=0, vector_size=0):
        """Stored numbers (wiki/Formal definitions.md section 4): one per weight, one per
        bias of a non-input node, one per gate weight, vector_size per node, plus rule state.
        Plasticities and delays are counted beside, not inside."""
        weights, biases, gates = self.n_connections, sum(k != "in" for k in self.kind), self.n_gates
        vec = vector_size * self.n_nodes
        return {"weights": weights, "biases": int(biases), "gate_weights": gates, "node_vectors": vec,
                "rule_state": int(rule_state), "total": weights + int(biases) + gates + vec + int(rule_state),
                "plasticity_numbers": weights + int(biases) + gates, "delay_numbers": weights}

    # ------------------------------------------- the basic operations
    def add_node(self, bias=0.0, before=None, activation=None):
        """Operation 1. Create a hidden node with no connections.

        It is placed just before the first output node, or just before the
        node `before` (which must not be an input). Returns the new id.
        """
        pos = self.kind.index("out") if before is None else self.index(before)
        if self.kind[pos] == "in":
            raise ValueError("a hidden node cannot be placed before an input")
        if activation is not None and activation not in SQUASH:
            raise ValueError(f"unknown activation function {activation!r}; choose from {sorted(SQUASH)}")
        new = self._next_id
        self._next_id += 1
        self.kind.insert(pos, "hid")
        self.node_id.insert(pos, new)
        self.act_name.insert(pos, activation)
        self.gate_name.insert(pos, None)
        self.bias = np.insert(self.bias, pos, bias)
        self.bias_plasticity = np.insert(self.bias_plasticity, pos, 1.0)
        for name, fill in (("weight", 0.0), ("exists", False), ("plasticity", 1.0), ("delay", 0),
                           ("gate_weight", 0.0), ("gate_exists", False), ("gate_plasticity", 1.0)):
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
        lost = int(self.exists[pos, :].sum() + self.exists[:, pos].sum()
                   + self.gate_exists[pos, :].sum() + self.gate_exists[:, pos].sum())
        del self.kind[pos]
        del self.node_id[pos]
        del self.act_name[pos]
        del self.gate_name[pos]
        self.bias = np.delete(self.bias, pos)
        self.bias_plasticity = np.delete(self.bias_plasticity, pos)
        for name in ("weight", "exists", "plasticity", "delay", "gate_weight", "gate_exists", "gate_plasticity"):
            a = getattr(self, name)
            setattr(self, name, np.delete(np.delete(a, pos, axis=0), pos, axis=1))
        self._record("remove_node", node=node, connections_lost=lost)

    def add_connection(self, src, dst, weight=0.0, delay=0, kind="add"):
        """Operation 3. Connect `src` to `dst`. kind "add" is the ordinary connection (its
        source adds to the target's total); kind "gate" is the signed gate (its source
        multiplies the target's output). With delay 0, `src` must come before `dst`; with
        a delay of 1 or more the connection may run between any two nodes (not into an input)."""
        if kind not in ("add", "gate"):
            raise ValueError("kind is 'add' or 'gate'")
        if delay < 0 or int(delay) != delay:
            raise ValueError("a delay is a whole number of steps, 0 or more")
        i, j = self.index(src), self.index(dst)
        if self.kind[j] == "in":
            raise ValueError("an input node cannot receive a connection")
        if kind == "gate":
            if delay != 0:
                raise ValueError("a gate has no delay in this version")
            if i >= j:
                raise ValueError("a connection must run from an earlier node to a later one")
            if self.kind[i] == "out":
                raise ValueError("an output node cannot send a connection")
            if self.gate_exists[i, j]:
                raise ValueError(f"gate {src} -> {dst} already exists")
            self.gate_exists[i, j] = True
            self.gate_weight[i, j] = weight
            self.gate_plasticity[i, j] = 1.0
            self._record("add_connection", src=src, dst=dst, weight=float(weight), kind="gate")
            return
        if delay == 0:
            if i >= j:
                raise ValueError("a connection must run from an earlier node to a later one")
            if self.kind[i] == "out":
                raise ValueError("an output node cannot send a connection")
        if self.exists[i, j]:
            raise ValueError(f"{src} -> {dst} already exists")
        self.exists[i, j] = True
        self.weight[i, j] = weight
        self.plasticity[i, j] = 1.0
        self.delay[i, j] = int(delay)
        if delay:
            self._record("add_connection", src=src, dst=dst, weight=float(weight), delay=int(delay))
        else:
            self._record("add_connection", src=src, dst=dst, weight=float(weight))

    def remove_connection(self, src, dst, kind="add"):
        """Operation 4. Delete a connection."""
        i, j = self.index(src), self.index(dst)
        if kind == "gate":
            if not self.gate_exists[i, j]:
                raise ValueError(f"gate {src} -> {dst} does not exist")
            old = float(self.gate_weight[i, j])
            self.gate_exists[i, j] = False
            self.gate_weight[i, j] = 0.0
            self.gate_plasticity[i, j] = 1.0
            self._record("remove_connection", src=src, dst=dst, weight_was=old, kind="gate")
            return
        if not self.exists[i, j]:
            raise ValueError(f"{src} -> {dst} does not exist")
        old = float(self.weight[i, j])
        self.exists[i, j] = False
        self.weight[i, j] = 0.0
        self.plasticity[i, j] = 1.0
        self.delay[i, j] = 0
        self._record("remove_connection", src=src, dst=dst, weight_was=old)

    def change_weight(self, src, dst, delta, kind="add"):
        """Operations 5 and 6. Move a connection's strength by delta times its
        plasticity. A positive delta strengthens, a negative delta weakens."""
        i, j = self.index(src), self.index(dst)
        if kind == "gate":
            if not self.gate_exists[i, j]:
                raise ValueError(f"gate {src} -> {dst} does not exist")
            self.gate_weight[i, j] += self.gate_plasticity[i, j] * delta
            self.op_counts["change_weight"] += 1
            self._count_update(1)
            return
        if not self.exists[i, j]:
            raise ValueError(f"{src} -> {dst} does not exist")
        self.weight[i, j] += self.plasticity[i, j] * delta
        self.op_counts["change_weight"] += 1
        self._count_update(1)

    def change_bias(self, node, delta):
        """Operations 7 and 8. Move a node's bias by delta times its plasticity."""
        j = self.index(node)
        if self.kind[j] == "in":
            raise ValueError("an input node has no bias")
        self.bias[j] += self.bias_plasticity[j] * delta
        self.op_counts["change_bias"] += 1
        self._count_update(1)

    def change_plasticity(self, delta, src=None, dst=None, node=None, kind="add"):
        """Operations 9 and 10. Move the plasticity of one connection (give
        src and dst) or of one bias (give node). The result stays in 0 to 1."""
        if node is not None:
            j = self.index(node)
            self.bias_plasticity[j] = float(np.clip(self.bias_plasticity[j] + delta, 0, 1))
            self._record("change_plasticity", node=node, now=float(self.bias_plasticity[j]))
        elif kind == "gate":
            i, j = self.index(src), self.index(dst)
            if not self.gate_exists[i, j]:
                raise ValueError(f"gate {src} -> {dst} does not exist")
            self.gate_plasticity[i, j] = float(np.clip(self.gate_plasticity[i, j] + delta, 0, 1))
            self._record("change_plasticity", src=src, dst=dst, now=float(self.gate_plasticity[i, j]), kind="gate")
        else:
            i, j = self.index(src), self.index(dst)
            if not self.exists[i, j]:
                raise ValueError(f"{src} -> {dst} does not exist")
            self.plasticity[i, j] = float(np.clip(self.plasticity[i, j] + delta, 0, 1))
            self._record("change_plasticity", src=src, dst=dst, now=float(self.plasticity[i, j]))

    def set_activation(self, node, name, gate=False):
        """Operation 11. Choose a node's activation function (one of SQUASH), or, with
        gate=True, the function psi of the gate on that node (one of GATE_FUNCTIONS)."""
        j = self.index(node)
        if self.kind[j] == "in":
            raise ValueError("an input node has no activation function")
        if gate:
            if name not in GATE_FUNCTIONS:
                raise ValueError(f"unknown gate function {name!r}; choose from {sorted(GATE_FUNCTIONS)}")
            self.gate_name[j] = name
        else:
            if name not in SQUASH:
                raise ValueError(f"unknown activation function {name!r}; choose from {sorted(SQUASH)}")
            self.act_name[j] = name
        self._record("set_activation", node=node, name=name, gate=bool(gate))

    # ------------------------------ many basic operations in one call
    def change_all(self, weight_delta, bias_delta, gate_delta=None):
        """The same as calling change_weight on every existing connection and
        change_bias on every node, with the deltas given as whole arrays
        (and change_weight on every gate, when gate_delta is given).
        It exists only for speed. It cannot change the network's shape."""
        self.weight += self.plasticity * weight_delta * self.exists
        not_input = np.array([k != "in" for k in self.kind])
        self.bias += self.bias_plasticity * bias_delta * not_input
        self.op_counts["change_weight"] += self.n_connections
        self.op_counts["change_bias"] += int(not_input.sum())
        n_upd = self.n_connections + int(not_input.sum())
        if gate_delta is not None:
            self.gate_weight += self.gate_plasticity * gate_delta * self.gate_exists
            self.op_counts["change_weight"] += self.n_gates
            n_upd += self.n_gates
        self._count_update(n_upd)

    def _count_update(self, n):
        if self.track_work:
            self.work["update_mult"] += n        # the plasticity factor
            self.work["update_add"] += n         # applying the change

    # ------------------------------------------------------------ the plan
    def _plan(self):
        """Group the nodes into levels. Cached; rebuilt whenever the shape or an activation changes."""
        e0 = self.exists & (self.delay == 0)
        key = (e0.tobytes(), self.gate_exists.tobytes(), tuple(self._act_names()),
               tuple(self.gate_name), tuple(self.kind), self.exists.shape[0])
        cached = getattr(self, "_plan_cache", None)
        if cached is not None and cached[0] == key:
            return cached[1]
        n = self.n_nodes
        src = e0 | self.gate_exists
        level = np.zeros(n, int)
        for j in range(n):
            if self.kind[j] == "in":
                continue
            idx = np.nonzero(src[:, j])[0]
            level[j] = (level[idx].max() + 1) if len(idx) else 1
        names = self._act_names()
        gnames = [g or "tanh" for g in self.gate_name]
        gated = self.gate_exists.any(axis=0)
        levels = []
        for L in range(1, int(level.max()) + 1 if n else 1):
            cols = np.nonzero(level == L)[0]
            if not len(cols):
                continue
            groups = {}
            for p, j in enumerate(cols):
                groups.setdefault(names[j], []).append(p)
            ggroups = {}
            for p, j in enumerate(cols):
                if gated[j]:
                    ggroups.setdefault(gnames[j], []).append(p)
            if cols[-1] - cols[0] + 1 == len(cols):          # a run of neighbouring nodes: slice instead of gathering
                cols = slice(int(cols[0]), int(cols[-1]) + 1)
            else:
                pass
            levels.append((cols, [(nm, np.array(ps)) for nm, ps in groups.items()],
                           [(nm, np.array(ps)) for nm, ps in ggroups.items()], gated[cols]))
        delays = sorted({int(d) for d in np.unique(self.delay[self.exists]) if d > 0})
        plan = {"levels": levels, "delays": delays, "in_cols": [j for j, k in enumerate(self.kind) if k == "in"],
                "out_cols": [j for j, k in enumerate(self.kind) if k == "out"]}
        self._plan_cache = (key, plan)
        return plan

    # ------------------------------------------------------------ running
    def run(self, x, silence=(), fast=True):
        """Feed a batch of inputs through the network (one step; a delayed
        connection reads zeros).

        x has one row per case and one column per input node. Returns one row
        per case and one column per output node. Nodes listed in `silence`
        are forced to output zero, which is how we ask "what breaks if this
        node is taken away?" without changing the network.

        fast=True does one matrix product per level; fast=False goes node by
        node. They agree to about 1e-15.
        """
        x = np.asarray(x, float)
        if x.ndim == 1:
            x = x[None, :]
        if x.shape[1] != self.n_inputs:
            raise ValueError(f"expected {self.n_inputs} input columns, got {x.shape[1]}")
        if not fast or self._deep_and_narrow():
            return self._run_nodewise(x, silence)
        out = self._forward(x[None], silence)
        self._act = self._tape["acts"][0]
        return out[0]

    def _deep_and_narrow(self):
        """True when the levels are about one node wide (a long chain of hidden nodes reading hidden nodes); there the
        node-by-node form has less overhead than one matrix product per level, and it is used for a single step with no delays."""
        if self.delay[self.exists].any():
            return False
        plan = self._plan()
        n_nonin = self.n_nodes - self.n_inputs
        return len(plan["levels"]) * 2 > n_nonin and n_nonin > 8

    def _run_nodewise(self, x, silence):
        """The reference form: one node at a time. Delay-0 connections and gates only."""
        silent = {self.index(s) for s in silence}
        names = self._act_names()
        act = np.zeros((x.shape[0], self.n_nodes))
        w = self.weight * self.exists * (self.delay == 0)
        gw = self.gate_weight * self.gate_exists
        gated = self.gate_exists.any(axis=0)
        col = 0
        for j, kind in enumerate(self.kind):
            if kind == "in":
                act[:, j] = x[:, col]
                col += 1
            else:
                a = SQUASH[names[j]][0](act[:, :j] @ w[:j, j] + self.bias[j])
                if gated[j]:
                    a = a * GATE_FUNCTIONS[self.gate_name[j] or "tanh"][0](act[:, :j] @ gw[:j, j])
                act[:, j] = a
            if j in silent:
                act[:, j] = 0.0
        self._act = act
        if self.track_work:
            self._count_forward(act[None])
        return act[:, [j for j, k in enumerate(self.kind) if k == "out"]]

    def run_stream(self, xs, silence=()):
        """xs: steps x questions x inputs. Returns steps x questions x outputs. Every
        activation is kept in self._acts (steps x questions x nodes). A delayed
        connection reads the value its source had d steps earlier, and 0 before step d."""
        xs = np.asarray(xs, float)
        if xs.ndim != 3 or xs.shape[2] != self.n_inputs:
            raise ValueError("xs must be steps x questions x inputs")
        out = self._forward(xs, silence)
        self._acts = self._tape["acts"]
        self._act = self._acts[-1]
        return out

    def _forward(self, xs, silence=()):
        T, Q, _ = xs.shape
        N = self.n_nodes
        plan = self._plan()
        silent = [self.index(s) for s in silence]
        W0 = self.weight * (self.exists & (self.delay == 0))
        GW = self.gate_weight * self.gate_exists
        Wd = [(d, self.weight * (self.exists & (self.delay == d))) for d in plan["delays"]]
        acts = np.zeros((T, Q, N))
        phi = np.zeros((T, Q, N))
        mult = np.ones((T, Q, N))
        spre = np.zeros((T, Q, N))
        for t in range(T):
            a_t = acts[t]
            a_t[:, plan["in_cols"]] = xs[t]
            for cols, groups, ggroups, gated in plan["levels"]:
                hi = _hi(cols)                      # only earlier nodes can be read at delay 0
                z = a_t[:, :hi] @ W0[:hi, cols] + self.bias[cols]
                for d, M in Wd:
                    if t - d >= 0:
                        z = z + acts[t - d] @ M[:, cols]
                p = np.empty_like(z)
                for nm, ps in groups:
                    p[:, ps] = SQUASH[nm][0](z[:, ps])
                phi[t][:, cols] = p
                if ggroups:
                    s = a_t[:, :hi] @ GW[:hi, cols]
                    m = np.ones_like(z)
                    for nm, ps in ggroups:
                        m[:, ps] = GATE_FUNCTIONS[nm][0](s[:, ps])
                    spre[t][:, cols] = s
                    mult[t][:, cols] = m
                    p = p * m
                a_t[:, cols] = p
                for j in silent:
                    a_t[:, j] = 0.0
        self._tape = {"acts": acts, "phi": phi, "mult": mult, "spre": spre, "xs": xs}
        if self.track_work:
            self._count_forward(acts, mult)
        return acts[:, :, plan["out_cols"]]

    # ------------------------------------------------------------ the loss
    def _loss_and_signal(self, out, y, mask, loss):
        """Mean loss over answered (step, question) pairs and d loss / d output."""
        n_ans = max(int(mask.sum()), 1)
        m = mask[:, :, None]
        if loss == "squared":
            diff = out - y
            return 0.5 * float((diff ** 2 * m).sum()) / n_ans, diff * m / n_ans
        if loss == "cross_entropy":
            s = np.where(y > 0, 1.0, -1.0)         # the output's value is a score (logit); the target's sign is the answer
            L = float((_softplus(-s * out) * m).sum()) / n_ans
            return L, -s * _sigmoid(-s * out) * m / n_ans
        raise ValueError(f"unknown loss {loss!r}; choose from {LOSSES}")

    def loss_value(self, x, y, loss="squared"):
        """The loss on a batch, without gradients."""
        y = np.asarray(y, float)
        if y.ndim == 1:
            y = y[:, None]
        out = self.run(x)
        return self._loss_and_signal(out[None], y[None], np.ones((1, len(y)), bool), loss)[0]

    def error_and_slopes(self, x, y, loss="squared"):
        """How wrong the network is on a batch, and which way each strength
        and bias would have to move to be less wrong.

        The error is half the squared difference between output and target,
        averaged over the cases (loss="squared"), or the cross-entropy of the
        output read as a score (loss="cross_entropy"). Returns (error, weight
        slopes, bias slopes). A slope is reported for every pair of nodes,
        including pairs with no connection: for those it says how much a NEW
        connection would help, which is the signal a growth rule can read.
        The slopes of the gates are left in self.gate_slopes.
        """
        y = np.asarray(y, float)
        if y.ndim == 1:
            y = y[:, None]
        x = np.asarray(x, float)
        if x.ndim == 1:
            x = x[None, :]
        if self._deep_and_narrow() and not self.gate_exists.any() and not self.track_work:
            return self._slopes_nodewise(x, y, loss)
        err, g_w, g_b, g_g = self.loss_and_gradients(x[None], y[None], np.ones((1, len(y)), bool), loss)
        self._act = self._tape["acts"][0]
        self.gate_slopes = g_g
        return err, g_w, g_b

    def _slopes_nodewise(self, x, y, loss):
        out = self._run_nodewise(x, ())
        act = self._act
        err, d_out = self._loss_and_signal(out[None], y[None], np.ones((1, len(y)), bool), loss)
        names = self._act_names()
        d_act = np.zeros_like(act)
        d_act[:, [j for j, k in enumerate(self.kind) if k == "out"]] = d_out[0]
        w = self.weight * self.exists
        g_w = np.zeros_like(self.weight)
        g_b = np.zeros_like(self.bias)
        for j in range(self.n_nodes - 1, -1, -1):
            if self.kind[j] == "in":
                continue
            d_z = d_act[:, j] * SQUASH[names[j]][1](act[:, j])
            g_b[j] = d_z.sum()
            g_w[:j, j] = act[:, :j].T @ d_z
            d_act[:, :j] += np.outer(d_z, w[:j, j])
        for i, k in enumerate(self.kind):
            if k == "out":
                g_w[i, :] = 0.0
        self.gate_slopes = np.zeros_like(self.gate_weight)
        return err, g_w, g_b

    def stream_error_and_slopes(self, xs, ys, mask, loss="squared"):
        """As loss_and_gradients, with the gate slopes left in self.gate_slopes; returns (loss, g_w, g_b)."""
        err, g_w, g_b, g_g = self.loss_and_gradients(xs, ys, mask, loss)
        self.gate_slopes = g_g
        return err, g_w, g_b

    def loss_and_gradients(self, xs, ys, mask, loss="squared"):
        """Loss over steps x questions (xs: steps x questions x inputs, ys: steps x questions x
        outputs, mask: steps x questions, true where the step carries an answer) and its exact
        gradient by backpropagation (through time when there are delays).
        Returns (loss, weight gradient, bias gradient, gate gradient), each the shape of its array."""
        xs, ys = np.asarray(xs, float), np.asarray(ys, float)
        mask = np.asarray(mask, bool)
        out = self._forward(xs)
        err, d_out = self._loss_and_signal(out, ys, mask, loss)
        T, Q, N = self._tape["acts"].shape
        plan = self._plan()
        tape = self._tape
        acts, phi, mult, spre = tape["acts"], tape["phi"], tape["mult"], tape["spre"]
        names = self._act_names()
        W0 = self.weight * (self.exists & (self.delay == 0))
        GW = self.gate_weight * self.gate_exists
        Wd = [(d, self.weight * (self.exists & (self.delay == d))) for d in plan["delays"]]
        delay_pairs = {d: (self.exists & (self.delay == d)) for d in plan["delays"]}
        d_act = np.zeros_like(acts)
        d_act[:, :, plan["out_cols"]] = d_out
        g_w0 = np.zeros_like(self.weight)
        g_wd = np.zeros_like(self.weight)
        g_g = np.zeros_like(self.gate_weight)
        g_b = np.zeros_like(self.bias)
        if self.track_work:
            self._tape_work = Counter()
        for t in range(T - 1, -1, -1):
            a_t = acts[t]
            for cols, groups, ggroups, gated in reversed(plan["levels"]):
                hi = _hi(cols)
                da = d_act[t][:, cols]
                dphi = da
                if ggroups:
                    dm = da * phi[t][:, cols]
                    dphi = np.where(gated[None, :], da * mult[t][:, cols], da)
                    ds = np.zeros_like(da)
                    for nm, ps in ggroups:
                        ds[:, ps] = dm[:, ps] * GATE_FUNCTIONS[nm][1](spre[t][:, cols][:, ps])
                    g_g[:hi, cols] += a_t[:, :hi].T @ ds
                    d_act[t][:, :hi] += ds @ GW[:hi, cols].T
                    if self.track_work:
                        self._count_gate_backward(a_t, da, phi[t][:, cols], ds, cols)
                slope = np.empty_like(da)
                ph = phi[t][:, cols]
                for nm, ps in groups:
                    slope[:, ps] = SQUASH[nm][1](ph[:, ps])
                dz = dphi * slope
                g_b[cols] += dz.sum(axis=0)
                g_w0[:hi, cols] += a_t[:, :hi].T @ dz
                d_act[t][:, :hi] += dz @ W0[:hi, cols].T
                for d, M in Wd:
                    if t - d >= 0:
                        g_wd[:, cols] += (acts[t - d].T @ dz) * delay_pairs[d][:, cols]
                        d_act[t - d] += dz @ M[:, cols].T
                if self.track_work:
                    self._count_backward(a_t, dphi, dz, cols, acts, t, plan)
        n = self.n_nodes
        upper = np.triu(np.ones((n, n), bool), 1) & ~(self.exists & (self.delay > 0))
        g_w = g_w0 * upper
        for i in plan["out_cols"]:
            g_w[i, :] = 0.0
        g_w = g_w + g_wd
        g_g = g_g * self.gate_exists
        if self.track_work:
            for k, v in self._tape_work.items():
                self.work[k] += v
            mask_n = int(mask.sum())
            self.work["backward_add"] += mask_n * self.n_outputs
            if loss == "cross_entropy":
                self.work["backward_mult"] += mask_n * self.n_outputs
        return err, g_w, g_b, g_g

    def gradient_step(self, x, y, rate, loss="squared"):
        """One step of ordinary gradient descent, written as basic operations:
        move every existing strength, gate and bias a little way downhill.
        Returns the loss measured before the move."""
        error, g_w, g_b = self.error_and_slopes(x, y, loss)
        g_g = self.gate_slopes
        self.change_all(-rate * g_w, -rate * g_b, -rate * g_g if self.n_gates else None)
        self.op_counts["gradient_step"] += 1
        return error

    def stream_gradient_step(self, xs, ys, mask, rate, loss="squared"):
        error, g_w, g_b = self.stream_error_and_slopes(xs, ys, mask, loss)
        self.change_all(-rate * g_w, -rate * g_b, -rate * self.gate_slopes if self.n_gates else None)
        self.op_counts["gradient_step"] += 1
        return error

    def stream_accuracy(self, xs, ys, mask):
        """Share of streams in which every answered step is right (the sign of each output is the answer)."""
        out = self.run_stream(xs)
        ok = (np.sign(out) == np.sign(ys)) | ~np.asarray(mask, bool)[:, :, None]
        return float(ok.all(axis=(0, 2)).mean())

    # ------------------------------------------------------------ the work
    def _live(self, acts, mult):
        nonin = np.array([k != "in" for k in self.kind])
        live = (mult != 0) & nonin[None, None, :]
        return live

    def _count_forward(self, acts, mult=None):
        """Multiplications and additions of the forward pass actually performed (Formal definitions section 4):
        a connection costs 1 multiplication and 1 addition on a question only if its source's value is not
        exactly zero and its target is not switched off (a gate multiplier of exactly 0, or silenced);
        a bias costs 1 addition on a question; a gate connection costs the same when its source is not zero,
        and the multiplication of a gated node's output by its multiplier costs 1 multiplication."""
        if mult is None:
            mult = np.ones_like(acts)
        T, Q, N = acts.shape
        live = self._live(acts, mult)
        nz = (acts != 0).astype(float)
        e0 = self.exists & (self.delay == 0)
        gated = self.gate_exists.any(axis=0)
        conn = gate_conn = by_multiplier = 0.0
        for t in range(T):
            lv = live[t].astype(float)
            conn += float(((nz[t].T @ lv) * e0).sum())
            for d in self._plan()["delays"]:
                if t - d >= 0:
                    conn += float(((nz[t - d].T @ lv) * (self.exists & (self.delay == d))).sum())
            gate_conn += float((nz[t].sum(axis=0)[:, None] * self.gate_exists).sum())
            if gated.any():
                by_multiplier += float(live[t][:, gated].sum())
        self.work["forward_mult"] += int(round(conn + gate_conn + by_multiplier))
        self.work["forward_add"] += int(round(conn + gate_conn + float(live.sum())))

    def _count_backward(self, a_t, dphi, dz, cols, acts, t, plan):
        w = self._tape_work
        k_dphi = (dphi != 0)
        w["backward_mult"] += int(k_dphi.sum())                                 # times the activation function's slope
        nzdz = (dz != 0).astype(float)
        w["backward_add"] += int(nzdz.sum())                                    # bias gradient
        nza = (a_t != 0).astype(float)
        e0 = (self.exists & (self.delay == 0))[:, cols]
        both = (nza.T @ nzdz) * e0                                              # weight gradient where both nonzero
        n_both = float(both.sum())
        pass_back = (self.exists & (self.delay == 0))[:, cols] & np.array([k != "in" for k in self.kind])[:, None]
        n_pass = float((np.ones((a_t.shape[0], 1)).T @ nzdz * pass_back).sum())
        w["backward_mult"] += int(round(n_both + n_pass))
        w["backward_add"] += int(round(n_both + n_pass))

    def _count_gate_backward(self, a_t, da, phi_cols, ds, cols):
        w = self._tape_work
        w["backward_mult"] += int(((da != 0) & (phi_cols != 0)).sum()) + int((ds != 0).sum())
        nza = (a_t != 0).astype(float)
        nzds = (ds != 0).astype(float)
        g = self.gate_exists[:, cols]
        both = float(((nza.T @ nzds) * g).sum())
        back = float((nzds.sum(axis=0)[None, :] * g * np.array([k != "in" for k in self.kind])[:, None]).sum())
        w["backward_mult"] += int(round(both + back))
        w["backward_add"] += int(round(both + back))

    def compute(self):
        """(multiplications, additions) counted so far with track_work on, over forward, backward and update."""
        m = self.work["forward_mult"] + self.work["backward_mult"] + self.work["update_mult"]
        a = self.work["forward_add"] + self.work["backward_add"] + self.work["update_add"]
        return int(m), int(a)

    # ------------------------------------------------------ saving, copying
    def copy(self):
        other = self.__class__.__new__(self.__class__)
        for k, v in self.__dict__.items():
            if k in ("_tape", "_tape_work", "_plan_cache", "_act", "_acts"):
                continue
            if isinstance(v, np.ndarray):
                setattr(other, k, v.copy())
            elif isinstance(v, (list, Counter)):
                setattr(other, k, type(v)(v))
            else:
                setattr(other, k, v)
        return other

    def to_dict(self):
        """Everything needed to rebuild this exact network."""
        d = {
            "network_version": VERSION,
            "n_inputs": self.n_inputs, "n_outputs": self.n_outputs,
            "hidden_squash": self.hidden_squash, "output_squash": self.output_squash,
            "nodes": [{"id": i, "kind": k, "bias": float(b), "bias_plasticity": float(p)}
                      for i, k, b, p in zip(self.node_id, self.kind, self.bias, self.bias_plasticity)],
            "connections": [{"from": s, "to": dd, "weight": w, "plasticity": p}
                            for s, dd, w, p in self.connections()],
        }
        for node, a, g in zip(d["nodes"], self.act_name, self.gate_name):
            if a is not None:
                node["activation"] = a
            if g is not None:
                node["gate_activation"] = g
        for c in d["connections"]:
            dl = int(self.delay[self.index(c["from"]), self.index(c["to"])])
            if dl:
                c["delay"] = dl
        if self.n_gates:
            d["gates"] = [{"from": s, "to": dd, "weight": w, "plasticity": p} for s, dd, w, p in self.gates()]
        return d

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
                net.act_name.insert(pos, None)
                net.gate_name.insert(pos, None)
                net.bias = np.insert(net.bias, pos, 0.0)
                net.bias_plasticity = np.insert(net.bias_plasticity, pos, 1.0)
                for name, fill in (("weight", 0.0), ("exists", False), ("plasticity", 1.0), ("delay", 0),
                                   ("gate_weight", 0.0), ("gate_exists", False), ("gate_plasticity", 1.0)):
                    a = getattr(net, name)
                    setattr(net, name, np.insert(np.insert(a, pos, fill, axis=0), pos, fill, axis=1))
        for n in d["nodes"]:
            j = net.index(n["id"])
            net.bias[j] = n["bias"]
            net.bias_plasticity[j] = n["bias_plasticity"]
            if n.get("activation") is not None and n["kind"] != "in":
                net.act_name[j] = n["activation"]
            if n.get("gate_activation") is not None:
                net.gate_name[j] = n["gate_activation"]
        for c in d["connections"]:
            i, j = net.index(c["from"]), net.index(c["to"])
            net.exists[i, j] = True
            net.weight[i, j] = c["weight"]
            net.plasticity[i, j] = c["plasticity"]
            net.delay[i, j] = c.get("delay", 0)
        for c in d.get("gates", []):
            i, j = net.index(c["from"]), net.index(c["to"])
            net.gate_exists[i, j] = True
            net.gate_weight[i, j] = c["weight"]
            net.gate_plasticity[i, j] = c["plasticity"]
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

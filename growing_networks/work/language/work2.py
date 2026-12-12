"""Work as compute and memory (wiki/Formal definitions.md, section 4; docs/formal-language.md 0.5, section 5.7).

Compute C counts the multiplications and additions actually performed:
  forward   a connection u -> v costs 1 multiplication and 1 addition on a question only if the activation of u on that question is not
            exactly zero; a node with a bias costs 1 addition per question; a node switched off (its activation forced to zero, as in
            an ablation) is not computed at all, so its incoming connections and bias cost nothing.
  backward  (gradient of the loss with respect to every weight and bias, by backpropagation)
            output error: 1 subtraction per output per question;
            node v with an error signal d_a(v) != 0 on a question: 1 multiplication by the activation function's slope, giving d_z(v);
            for every connection u -> v where d_z(v) != 0: the weight's gradient needs a(u) * d_z(v) (1 multiplication, 1 addition) when
            a(u) != 0, and the error is passed back to u, d_a(u) += w * d_z(v) (1 multiplication, 1 addition) when u is not an input;
            the bias gradient costs 1 addition where d_z(v) != 0.
  update    (counted by gnlang.py, not in this file) the arithmetic of a rule's own expressions, evaluated at every place the rule is
            applied (see expr_ops), plus 1 multiplication (by the plasticity) and 1 addition for every weight or bias changed.
  Not counted: evaluating the activation function itself, the final division by the number of questions, comparisons, sign flips
  and memory traffic.
Memory M counts stored numbers: one per connection (weight), one per non-input node (bias), `vector_size` per node vector, one per
number of rule state. Plasticities and delays are reported separately (`plasticity_numbers`), because the page's list leaves them out.
Work = 0.6 C / C_ref + 0.4 M / M_ref (`combined`).
"""
import numpy as np
from growing_networks.core.network import SQUASH

W_COMPUTE, W_MEMORY = 0.6, 0.4


def forward_cost(net, act, off=()):
    """(multiplications, additions) of one forward pass whose activations on every question are `act` (questions x nodes)."""
    act = np.asarray(act)
    q = act.shape[0]
    nz = (act != 0).sum(0)                                      # questions on which each node's output is not zero
    live = np.array([k != "in" and i not in off for i, k in enumerate(net.kind)])      # nodes that are computed
    ex = net.exists & live[None, :]
    mult = int((ex * nz[:, None]).sum())
    return mult, mult + q * int(live.sum())


def backward_cost(net, act, target, off=(), loss="squared"):
    """(multiplications, additions) of one backward pass for the loss against `target` (questions x outputs)."""
    act = np.asarray(act)
    q, n = act.shape
    out_pos = [j for j, k in enumerate(net.kind) if k == "out"]
    d_act = np.zeros_like(act)
    d_act[:, out_pos] = act[:, out_pos] - np.asarray(target, float).reshape(q, -1)
    mult, add = 0, q * len(out_pos)
    w = net.weight * net.exists
    for j in range(n - 1, -1, -1):
        kind = net.kind[j]
        if kind == "in" or j in off:
            continue
        slope = SQUASH[net.hidden_squash if kind == "hid" else net.output_squash][1]
        live = d_act[:, j] != 0
        mult += int(live.sum())
        d_z = d_act[:, j] * slope(act[:, j])
        dz_nz = d_z != 0
        k = int(dz_nz.sum())
        add += k                                                      # bias gradient
        src = np.nonzero(net.exists[:j, j])[0]
        for i in src:
            both = int((dz_nz & (act[:, i] != 0)).sum())
            mult += both
            add += both                                               # weight gradient
            if net.kind[i] != "in":
                mult += k
                add += k                                              # error passed back
                d_act[:, i] += d_z * w[i, j]
    return mult, add


def expr_ops(e):
    """(multiplications, additions) to evaluate a rule's expression once. Counted: times (k-1 multiplications for k factors),
    plus (k-1 additions), div, sqrt, pow (1 multiplication each). Free: reading a quantity, a number or a parameter, neg, abs, sign,
    maximum, minimum (a sign flip or a comparison, not arithmetic), and the sums over neighbours of local rules (not counted)."""
    if isinstance(e, list):
        tm = ta = 0
        for x in e:
            m, a = expr_ops(x)
            tm, ta = tm + m, ta + a
        return tm, ta
    if not isinstance(e, dict):
        return 0, 0
    tm = ta = 0
    for k, v in e.items():
        if k in ("param", "memory", "slope", "pull", "at", "sum_in", "sum_out", "max_in", "max_out", "size", "error", "score", "count"):
            continue
        m, a = expr_ops(v)
        tm, ta = tm + m, ta + a
        n = len(v) if isinstance(v, list) else 1
        if k == "times":
            tm += n - 1
        elif k == "plus":
            ta += n - 1
        elif k in ("div", "sqrt", "pow"):
            tm += 1
    return tm, ta


def memory_cost(net, rule_state=0, vector_size=0):
    """Stored numbers: weights, biases, node vectors, rule state (plasticities counted separately)."""
    weights, biases = int(net.exists.sum()), sum(k != "in" for k in net.kind)
    vec = vector_size * len(net.kind)
    return {"weights": weights, "biases": int(biases), "node_vectors": vec, "rule_state": int(rule_state),
            "total": weights + int(biases) + vec + int(rule_state), "plasticity_numbers": weights + int(biases)}


def combined(compute, memory, compute_ref, memory_ref, wc=W_COMPUTE, wm=W_MEMORY):
    """Work against a reference arm of the same experiment."""
    return wc * compute / compute_ref + wm * memory / memory_ref

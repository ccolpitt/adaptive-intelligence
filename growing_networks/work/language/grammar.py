"""A generator of random valid strategies, and a count of how many there are.

    from growing_networks.work.language import grammar
    s = grammar.draw(seed=123, max_rules=3, frame="single")     # one strategy (a dict)
    grammar.count(max_rules=3, frame="single")                  # how many exist
    grammar.table(5, "sequence")                                # count at each size

The grammar is deliberately small. A strategy is
    a fixed frame      (start with every input joined to every output; stop when
                        the task or tasks are mastered)
  + a header           (learning rate, size of the starting strengths, and for
                        a sequence of tasks how much old tasks are mixed back in)
  + 0 to max_rules optional rules, each from a different family, in a fixed order.
Families (each is one sentence of plain English, see FAMILIES below).
Every draw is a plain dict that gnlang.run accepts and that is stored whole in
the experiment record, so a result can always be rerun from the record.
"""

from __future__ import annotations

import itertools
import json
from math import prod

import numpy as np

GRAMMAR_VERSION = "0.4"

RATES = [0.1, 0.25, 0.5, 1.0, 2.0]
INIT_SCALES = [0.1, 0.5, 1.0]
OLD_MIX = [0.0, 0.25, 1.0]            # weight of old tasks' pull next to the new task's (sequence frame)
WINDOWS = [50, 100, 200, 400]
DROPS = [0.001, 0.01, 0.05]
HIDDEN_CAPS = [1, 2, 3, 6]
NODE_SCALES = [0.1, 0.5, 1.0]
EVERY = [50, 100, 200]
SMALL = [0.01, 0.05]
FREEZE = [-0.5, -1.0]


def _stalled(w, d):
    return {"stalled": {"window": w, "drop": d}}


NOT_DONE = {"not": {"mastered": "current"}}
GATES = [False, True]
# "do not add while the gradient is still growing": slope size now above 1.05 times its value 50 steps ago
GATE_COND = {"not": {"all": [
    {">": [{"slope_norm_allowed": "current"}, 1e-8]},
    {">": [{"slope_norm_allowed": "current"},
           {"times": [1.05, {"ago": {"of": "slope_norm_allowed", "steps": 50}}]}]}]}}
TRIAL_STEPS = [100, 300]
# "the current task is mastered and no task is still to come": where removal rules wait for
LAST_MASTERED = {"all": [{"mastered": "current"}, {"==": [{"tasks_left": None}, 0]}]}


def _grow_when(w, d, cap, gate):
    c = [_stalled(w, d), NOT_DONE, {"<": [{"size": "hidden"}, cap]}]
    return {"all": c + ([GATE_COND] if gate else [])}

# Each family: (name, plain sentence, list of the choices it has, builder).
# A family's number of variants is the product of its choice list lengths.
FAMILIES = [
    ("grow_node",
     "When learning has stalled (and, if gated, the gradient is not still growing) and the task is not mastered, add one hidden node joined to every input and every output (up to a limit).",
     [WINDOWS, DROPS, HIDDEN_CAPS, NODE_SCALES, GATES],
     lambda ctx, w, d, cap, sc, gate: {"when": _grow_when(w, d, cap, gate),
                                      "do": [{"add_node": {"bias": 0.0, "connect_from": "inputs",
                                                           "connect_to": {"outputs_of": "seen"},
                                                           "strength": {"normal": sc}}}]}),
    ("grow_aligned_node",
     "As grow_node, but the new node's incoming strengths are chosen to line up with the error that is left (candidate training).",
     [WINDOWS, DROPS, HIDDEN_CAPS, GATES],
     lambda ctx, w, d, cap, gate: {"when": _grow_when(w, d, cap, gate),
                                   "do": [{"add_node": {"aligned": {"restarts": 24, "steps": 80, "rate": 0.5,
                                                                    "out_scale": 0.1}}}]}),
    ("grow_connection",
     "When learning has stalled and the task is not mastered, add the one missing connection the error pulls on hardest.",
     [WINDOWS, DROPS, [0.0, 0.1]],
     lambda ctx, w, d, sc: {"when": {"all": [_stalled(w, d), NOT_DONE]},
                            "do": [{"add_connection": {"on": {"of": {"pairs": {"from": "all", "to": {"union": ["hidden", {"outputs_of": "seen"}]}}, "which": "missing"},
                                                              "top": 1, "by": "abs_slope"},
                                                       "strength": sc}}]}),
    ("prune_node",
     "Once the task is mastered, remove the hidden node it depends on least, if silencing it costs no more than the threshold.",
     [[0.0, 0.05]],
     lambda ctx, thr: {"when": LAST_MASTERED,
                       "do": [{"remove_node": {"on": {"of": "hidden", "where": [{"dependence": "seen"}, "<=", thr],
                                                      "bottom": 1, "by": {"dependence": "seen"}}}}]}),
    ("prune_by_trial",
     "Once the task is mastered, try removing each hidden node (or each connection, weakest first) on a copy, retrain the copy for up to so many steps, and keep the copy if the task is mastered again; repeat.",
     [TRIAL_STEPS, ["node", "connection"]],
     lambda ctx, n, what: {"when": LAST_MASTERED,
                           "do": [{"attempt": {
                               "over": ({"of": "hidden", "sorted": {"dependence": "seen"}} if what == "node"
                                        else {"of": "existing", "sorted": "abs_weight"}),
                               "try": [{"remove_node": {"on": "item"}} if what == "node"
                                       else {"remove_connection": {"on": "item"}}],
                               "rules": [ctx["learner"]], "steps": n, "repeat": True,
                               "keep_if": {"mastered": "seen"}}}]}),
    ("prune_connection",
     "Every so many steps, remove the weakest connection if its strength is below the threshold.",
     [EVERY, SMALL],
     lambda ctx, n, eps: {"when": {"every": n},
                          "do": [{"remove_connection": {"on": {"of": {"of": "existing", "where": ["abs_weight", "<", eps]},
                                                               "bottom": 1, "by": "abs_weight"}}}]}),
    ("freeze_after_mastery",
     "Once the current task is mastered, make every connection harder to change (lower its plasticity).",
     [FREEZE],
     lambda ctx, f: {"when": {"mastered": "current"},
                     "do": [{"change_plasticity": {"on": "existing", "by": f}}]}),
    ("thaw_when_stalled",
     "When learning has stalled and the task is not mastered, make every connection fully changeable again.",
     [[50, 200], [0.01]],
     lambda ctx, w, d: {"when": {"all": [_stalled(w, d), NOT_DONE]},
                        "do": [{"change_plasticity": {"on": "existing", "by": 1.0}}]}),
    ("freeze_what_old_tasks_use",
     "When a new task arrives, set to zero (or halve) the plasticity of every connection into a hidden node an old task depends on.",
     [[-1.0, -0.5]],
     lambda ctx, f: {"when": {"==": [{"steps_on_task": None}, 0]},
                     "do": [{"change_plasticity": {"on": {"pairs": {"from": "all",
                                                                    "to": {"of": "hidden", "where": [{"dependence": "old"}, ">", 0.0]}},
                                                         "which": "existing"}, "by": f}}]}),
    ("protect_then_align",
     "When a new task arrives (and an old one exists), set to zero (or halve) the plasticity of every connection into a hidden node an old task depends on, and at once add one node lined up with the error that is left, feeding the new task's output only.",
     [[-1.0, -0.5]],
     lambda ctx, f: {"when": {"all": [{"==": [{"steps_on_task": None}, 0]}, {">": [{"tasks_seen": None}, 1]}]},
                     "do": [{"change_plasticity": {"on": {"pairs": {"from": "all",
                                                                    "to": {"of": "hidden", "where": [{"dependence": "old"}, ">", 0.0]}},
                                                         "which": "existing"}, "by": f}},
                            {"add_node": {"aligned": {"restarts": 24, "steps": 80, "rate": 0.5, "out_scale": 0.1}}}]}),
    ("revisit_slipped",
     "When an old task's score has slipped, practise the task that scores lowest.",
     [[0]],
     lambda ctx, _: {"when": {"all": [{"<": [{"score": "lowest_seen"}, 1.0]}, {"mastered": "current"}]},
                     "do": [{"set_current": "lowest_seen"}]}),
]
SEQUENCE_ONLY = {"revisit_slipped", "freeze_what_old_tasks_use", "protect_then_align"}


def _families(frame):
    return [f for f in FAMILIES if frame == "sequence" or f[0] not in SEQUENCE_ONLY]


def n_variants(fam):
    return prod(len(c) for c in fam[2])


def header_count(frame):
    return len(RATES) * len(INIT_SCALES) * (len(OLD_MIX) if frame == "sequence" else 1)


def count(max_rules, frame="single"):
    """How many distinct strategies have at most `max_rules` optional rules."""
    return sum(count_exact(k, frame) for k in range(max_rules + 1))


def count_exact(k, frame="single"):
    """How many have exactly k optional rules: headers times the number of ways
    to choose k different families and one variant of each (the k-th elementary
    symmetric polynomial of the families' variant counts)."""
    sizes = [n_variants(f) for f in _families(frame)]
    poly = [1]
    for s in sizes:
        poly = [(poly[i] if i < len(poly) else 0) + (s * poly[i - 1] if i > 0 else 0) for i in range(len(poly) + 1)]
    return header_count(frame) * (poly[k] if k < len(poly) else 0)


def table(max_rules, frame="single"):
    rows = [(k, count_exact(k, frame)) for k in range(max_rules + 1)]
    out, tot = [], 0
    for k, c in rows:
        tot += c
        out.append({"rules": k, "exactly": c, "at_most": tot})
    return out


def _frame(frame, rate, init, mix):
    setup = [{"when": "always",
              "do": [{"add_connection": {"on": {"pairs": {"from": "inputs", "to": {"outputs_of": "current"}}},
                                         "strength": {"normal": init}}}]}]
    pull = ("slope" if mix == 0.0 or frame == "single"
            else {"slope": {"mix": [["current", 1.0], ["old", mix]]}})
    learner = {"when": "always",
               "do": [{"change_weight": {"on": "existing", "by": {"times": [-rate, pull]}}},
                      {"change_bias": {"on": "computing", "by": {"times": [-rate, pull]}}}]}
    if frame == "single":
        stop = {"when": {"mastered": "current"}, "do": [{"stop": "mastered"}]}
        return setup, [learner], [stop], {"layout": "single"}, learner
    advance = {"when": {"mastered": "current"},
               "do": [{"introduce_next_task": {}},
                      {"add_connection": {"on": {"pairs": {"from": "inputs", "to": {"outputs_of": "newest"}}},
                                          "strength": {"normal": init}}}]}
    stop = {"when": {"all": [{"==": [{"tasks_left": None}, 0]}, {"mastered": "seen"}]},
            "do": [{"stop": "mastered"}]}
    return setup, [learner, advance], [stop], {"layout": "per_task_outputs"}, learner


def build(frame, header, choices):
    """Build a strategy from a header (rate, init, mix) and a list of
    (family name, [choice values]) in canonical order."""
    rate, init, mix = header
    setup, rules, tail, net, learner = _frame(frame, rate, init, mix)
    fams = {f[0]: f for f in FAMILIES}
    for name, vals in choices:
        rules.append(fams[name][3]({"learner": learner}, *vals))
    rules += tail
    label = "g%s-r%g-i%g-m%g" % (GRAMMAR_VERSION, rate, init, mix) + "".join(
        "+" + n + "(" + ",".join(str(v) for v in vals) + ")" for n, vals in choices)
    return {"language": "0.2", "name": label, "version": GRAMMAR_VERSION,
            "network": {**net, "hidden_squash": "tanh"}, "setup": setup, "rules": rules,
            "genome": {"frame": frame, "header": list(header), "choices": [[n, list(v)] for n, v in choices]}}


def draw(seed, max_rules=3, frame="single"):
    """One strategy drawn at random. The number of optional rules is chosen
    uniformly from 0 to max_rules (capped by the number of families); the
    families are chosen without repeats; each choice is uniform. The same
    seed always gives the same strategy."""
    rng = np.random.default_rng(seed)
    fams = _families(frame)
    header = (RATES[rng.integers(len(RATES))], INIT_SCALES[rng.integers(len(INIT_SCALES))],
              OLD_MIX[rng.integers(len(OLD_MIX))] if frame == "sequence" else 0.0)
    k = int(rng.integers(0, min(max_rules, len(fams)) + 1))
    picks = sorted(rng.choice(len(fams), k, replace=False).tolist())
    choices = []
    for p in picks:
        f = fams[p]
        choices.append((f[0], [c[rng.integers(len(c))] for c in f[2]]))
    return build(frame, header, choices)


def from_genome(genome):
    """Rebuild a strategy from the genome stored inside it (for breeding by search)."""
    return build(genome["frame"], tuple(genome["header"]), [(n, v) for n, v in genome["choices"]])


def describe(strategy):
    """The strategy in plain words."""
    g = strategy["genome"]
    rate, init, mix = g["header"]
    out = [f"Learn by gradient steps of size {rate}; every input starts joined to every output with strengths about {init}."]
    if g["frame"] == "sequence":
        out.append("Teach the tasks in order, bringing the next in when the current is mastered; "
                   + (f"old tasks pull with weight {mix}." if mix else "old tasks are not practised."))
    fams = {f[0]: f for f in FAMILIES}
    for n, v in g["choices"]:
        out.append(f"{fams[n][1]} Settings: {v}.")
    return " ".join(out)


if __name__ == "__main__":
    for frame in ("single", "sequence"):
        print(frame, "variants per family:", {f[0]: n_variants(f) for f in _families(frame)})
        for row in table(len(_families(frame)), frame):
            print("  ", row)
    print(json.dumps(draw(1, 3), indent=1)[:600])

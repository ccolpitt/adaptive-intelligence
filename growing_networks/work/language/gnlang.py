"""The interpreter for the strategy language (design: docs/formal-language.md).

A strategy is plain data (JSON). `run(strategy, tasks, rep, seed, budget)`
teaches one network and returns the outcome plus a trace: the list of basic
operations applied, in order. `replay(trace)` rebuilds the final network from
the trace alone. The network is changed ONLY through the methods of
growing_networks/core/network.py (the ten basic operations) and read ONLY
through the observations listed in the design.

Nothing in here may edit growing_networks/core/.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from growing_networks.core import evaluator  # noqa: E402
from growing_networks.core.network import Network  # noqa: E402
from growing_networks.work.language import work2, regions  # noqa: E402

LANGUAGE_VERSION = "0.6"


class StrategyError(ValueError):
    """The strategy is not valid in the language."""


# ----------------------------------------------------------------- layouts
class StreamTask:
    """A task whose questions are streams (0.6): xs is steps x questions x inputs, ys steps x questions x outputs, mask steps x
    questions (true where the step carries an answer). It is learned when every answered step of every stream is right (the sign of
    each output is the answer). `cases` has one entry per stream, so the question counts of the work harness still work."""

    def __init__(self, name, xs, ys, mask):
        self.name, self.key = name, name
        self.stream = (np.asarray(xs, float), np.asarray(ys, float), np.asarray(mask, bool))
        self.cases = [(None, None)] * self.stream[0].shape[1]
        self.n_inputs, self.n_outputs = self.stream[0].shape[2], self.stream[1].shape[2]


class GatePair(tuple):
    """A (from, to) pair that names a gate connection (the second kind of connection, network 0.3), so that a set of
    gates can be told apart from a set of ordinary connections that happen to join the same two nodes."""
    __slots__ = ()

    def __eq__(self, other):
        return isinstance(other, GatePair) and tuple.__eq__(self, other)

    def __ne__(self, other):
        return not self.__eq__(other)

    def __hash__(self):
        return hash((tuple(self), "gate"))


class Layout:
    """How one or several tasks share one network (design section 7.5).

    single            the network is exactly the size of the one task.
    per_task_outputs  inputs = widest task; one block of outputs per task.
    task_signal       inputs = widest task + one signal input per task
                      (that task's signal is +1, the others 0); outputs =
                      widest task.
    """

    def __init__(self, kind, tasks, rep):
        if kind not in ("single", "per_task_outputs", "task_signal"):
            raise StrategyError(f"unknown layout {kind!r}")
        if kind == "single" and len(tasks) != 1:
            raise StrategyError("layout 'single' needs exactly one task")
        self.kind, self.tasks, self.rep = kind, list(tasks), rep
        # widths come from the representation, so a representation that uses
        # two input lines per question value (dual rail) works unchanged
        wi = {t.key: (t.n_inputs if isinstance(t, StreamTask) else rep.inputs(t).shape[1]) for t in tasks}
        wo = {t.key: (t.n_outputs if isinstance(t, StreamTask) else rep.targets(t).shape[1]) for t in tasks}
        self.w_in = max(wi.values())
        if kind == "single":
            self.n_in, self.n_out = wi[tasks[0].key], wo[tasks[0].key]
        elif kind == "per_task_outputs":
            self.n_in, self.n_out = self.w_in, sum(wo.values())
        else:
            self.n_in = self.w_in + len(tasks)
            self.n_out = max(wo.values())
        self.cols = {}
        c = 0
        for t in tasks:
            if kind == "per_task_outputs":
                self.cols[t.key] = list(range(c, c + wo[t.key]))
                c += wo[t.key]
            else:
                self.cols[t.key] = list(range(wo[t.key]))

    def inputs(self, task):
        x = self.rep.inputs(task)
        if self.kind == "single":
            return x
        out = np.zeros((x.shape[0], self.n_in))
        out[:, :x.shape[1]] = x
        if self.kind == "task_signal":
            out[:, self.w_in + [t.key for t in self.tasks].index(task.key)] = 1.0
        return out

    def targets(self, net, task):
        """Target array over ALL output columns. Columns the task does not own
        get the network's own answer, so they add nothing to the error."""
        y = self.rep.targets(task)
        if self.kind == "single":
            return y
        full = net.run(self.inputs(task)).copy()
        full[:, self.cols[task.key]] = y
        return full

    def score(self, net, task, silence=()):
        if isinstance(task, StreamTask):
            xs, ys, mask = task.stream
            out = net.run_stream(xs, silence=silence)
            ok = ((np.sign(out) == np.sign(ys)) | ~mask[:, :, None]).all(axis=(0, 2))
            return {"score": float(ok.mean()), "mastered": bool(ok.all()), "correct": int(ok.sum()), "questions": len(ok)}
        if self.kind == "single":
            return evaluator.score(net, task, self.rep, silence=silence)
        out = net.run(self.inputs(task), silence=silence)[:, self.cols[task.key]]
        answers = self.rep.read(out)
        correct = sum(a == want for a, (_, want) in zip(answers, task.cases))
        n = len(task.cases)
        return {"score": correct / n, "mastered": correct == n, "correct": correct, "questions": n}


# --------------------------------------------------------------- the run
CMP = {"<": lambda a, b: a < b, "<=": lambda a, b: a <= b, ">": lambda a, b: a > b,
       ">=": lambda a, b: a >= b, "==": lambda a, b: a == b, "!=": lambda a, b: a != b}


class TableRNG:
    """Random numbers taken from tables supplied by the caller instead of from
    a seeded generator, so that another engine can be checked against this
    interpreter on the same numbers. Pass `seed=TableRNG(normals, uniforms)` to
    `run`. Every draw the interpreter makes is served in the order it is made
    (section 4 of the design): `normal(0, s)` returns s x the next standard
    normal; `choice(n, k, replace=False)` takes the next n uniforms and returns
    the indices of the k smallest, ordered by uniform; `integers(m)`
    returns floor(next uniform x m). Running out of a table is an error.
    `used` counts what was consumed, so a caller can see the draw order."""

    def __init__(self, normals, uniforms=()):
        self.z, self.u = [float(v) for v in normals], [float(v) for v in uniforms]
        self.iz = self.iu = 0

    @property
    def used(self):
        return {"normals": self.iz, "uniforms": self.iu}

    def _z(self, n):
        if self.iz + n > len(self.z):
            raise StrategyError("the table of normals ran out")
        v = self.z[self.iz:self.iz + n]
        self.iz += n
        return np.array(v)

    def _u(self, n):
        if self.iu + n > len(self.u):
            raise StrategyError("the table of uniforms ran out")
        v = self.u[self.iu:self.iu + n]
        self.iu += n
        return np.array(v)

    def normal(self, loc=0.0, scale=1.0, size=None):
        n = 1 if size is None else int(np.prod(size))
        v = loc + scale * self._z(n)
        return float(v[0]) if size is None else v.reshape(size)

    def integers(self, m):
        return int(np.floor(self._u(1)[0] * m))

    def choice(self, n, k, replace=False):
        if replace:
            raise StrategyError("TableRNG.choice supports replace=False only")
        order = np.argsort(self._u(int(n)), kind="stable")
        return order[:int(k)]


class Run:
    def __init__(self, strategy, tasks, rep, seed, budget):
        strategy = normalise(strategy)
        check(strategy)
        self.s = strategy
        self.tasks = list(tasks)
        self.rep = rep
        self.budget = dict(budget or {})
        self.rng = seed if isinstance(seed, TableRNG) else np.random.default_rng(seed)
        net_cfg = strategy.get("network", {})
        self.layout = Layout(net_cfg.get("layout", "single"), self.tasks, rep)
        from growing_networks.work.language.extnet import ExtNetwork
        self.net = (ExtNetwork if net_cfg.get("extended") else Network)(self.layout.n_in, self.layout.n_out,
                           hidden_squash=net_cfg.get("hidden_squash", "tanh"),
                           output_squash=net_cfg.get("output_activation", rep.output_squash))
        self.loss = net_cfg.get("loss_function", "squared")       # 0.6: "squared" (half the squared difference) or "cross_entropy"
        self.start_spec = {"n_inputs": self.layout.n_in, "n_outputs": self.layout.n_out,
                           "hidden_squash": self.net.hidden_squash,
                           "output_squash": self.net.output_squash, "extended": bool(net_cfg.get("extended"))}
        self.trace = []
        self.step = 0
        self.passes = 0
        self.questions = 0
        self.count = self.budget.get("count", True)     # 0.5: count multiplications and additions actually performed (work2.py)
        self.mults = {"fwd": 0, "bwd": 0, "upd": 0}     # upd: the arithmetic of rules' own expressions and of applying a change (0.5)
        self.adds = {"fwd": 0, "bwd": 0, "upd": 0}
        self.work = 0               # connection uses: every question costs one use of every connection there is at that moment
        self.introduced = [0]
        self.current = 0
        self.series = []            # errors of the current task since the last phase start
        self.norms = []             # gradient sizes (existing connections) over the same steps
        self.norms_all = []         # gradient sizes (every allowed pair, missing ones too)
        self.cache = {}
        self.born_node = {i: 0 for i in self.net.node_id}
        self.born_conn = {}
        self.stop_reason = None
        self.task_since = 0         # the step at which the current task became current
        self.bound = None           # the node or connection a trial is about
        self.shaped_step = -1       # the last step in which a shape or plasticity operation ran
        self.mastered_at = None
        self.ever = set()                       # tasks that have been seen mastered at some look
        self.born_task = {0: 1}                 # step at which each task came in (the first counts as step 1)
        self.loss_hist, self.mast_hist = [], []  # per-step, per-task error and mastery, kept only if the strategy asks for gain / mastered_for
        self.pending = None
        self.keep_hist = any(k in json.dumps(strategy) for k in ('"gain"', '"mastered_for"', '"fastest"'))
        self.watch = strategy.get("watch", "current")     # whose error the stall test follows: "current" or "seen"
        self.again_flag = False
        self.end_flag = False
        self.mem = {name: {} for name in strategy.get("memory", {})}     # memory kept per node or per connection (design 0.4, section 5.5)
        self.trace_weights = self.budget.get("trace", True)            # False: do not list weight changes in the trace (big networks)
        self.vector = self.budget.get("vector", True)                  # False: apply kernels one item at a time (the reference)
        self.uses_error = any(k in json.dumps(strategy) for k in ('"stalled"', '"error"', '"slope"', '"pull"'))

    def reset_phase(self):
        self.series, self.norms, self.norms_all = [], [], []

    def slope_norm(self, ref="current", over="existing"):
        """Size (root of the sum of squares) of all slopes: those of the
        existing connections and biases ("existing"), or also those of every
        connection that could be added ("allowed")."""
        _, gw, gb, ids = self.measure(ref)
        n = self.net
        if gw.shape[0] != n.n_nodes:
            raise StrategyError("slope_norm after a shape change in the same rule")
        keep_b = np.array([k != "in" for k in n.kind])
        g = gw[n.exists] if over == "existing" else gw
        return float(np.sqrt((g ** 2).sum() + (gb[keep_b] ** 2).sum()))

    # ------------------------------------------------ task references
    def refs(self, ref):
        """A task reference as a list of task indices."""
        n = len(self.tasks)
        if isinstance(ref, dict) and "lowest_old" in ref:
            return self.lowest_old(int(ref["lowest_old"].get("k", 2)), int(ref["lowest_old"].get("every", 10)))
        if isinstance(ref, str) and ref not in ("current", "seen", "all", "old", "slipped", "newest", "lowest_seen", "unmastered",
                                                  "slipped_ever", "lowest_slipped", "highest_error", "fastest"):
            for i, t in enumerate(self.tasks):
                if ref in (t.name, t.key):
                    return [i]
            raise StrategyError(f"unknown task {ref!r}")
        if ref == "current":
            return [self.current]
        if ref == "seen":
            return list(self.introduced)
        if ref == "all":
            return list(range(n))
        if ref == "old":
            return [i for i in self.introduced if i != self.current]
        if ref == "slipped":
            return [i for i in self.introduced if i != self.current and not self.mastered_of([i])]
        if ref == "newest":
            return [self.introduced[-1]]
        if ref == "unmastered":
            return [i for i in self.introduced if not self.mastered_of([i])]
        if ref == "slipped_ever":
            # an older task that has been seen mastered and is not mastered now (the ones that slipped)
            return [i for i in self.introduced if i != self.introduced[-1] and not self.mastered_of([i]) and i in self.ever]
        if ref == "lowest_slipped":
            sl = self.refs("slipped_ever")
            return [min(sl, key=lambda i: (self.score_of([i]), i))] if sl else []
        if ref == "highest_error":
            return [max(self.introduced, key=lambda i: (self.measure(self.tasks[i].key)[0], -i))]
        if ref == "fastest":
            cand = [i for i in self.introduced if not self.mastered_of([i])]
            if not cand:
                return [self.introduced[-1]]
            return [max(cand, key=lambda i: (self.gain(i), i))]
        if ref == "lowest_seen":
            sc = [(self.score_of([i]), k) for k, i in enumerate(self.introduced)]
            return [self.introduced[min(sc)[1]]]
        raise StrategyError(f"bad task reference {ref!r}")

    def lowest_old(self, k, every):
        """The k older tasks (not the newest introduced) with the lowest accuracy at the most recent TEST. A test is a look at every
        older task, taken when the step number first reaches a new multiple of `every` (and when the set of older tasks changes);
        between tests the ranking is not read again, so it costs nothing (0.6; this is the test interval of ow007)."""
        old = [i for i in self.introduced if i != self.introduced[-1]]
        st = getattr(self, "_lowest_old", None)
        if st is None or st["block"] != self.step // every or st["old"] != old:
            ranking = sorted(old, key=lambda i: (self.score_of([i]), i))
            st = {"block": self.step // every, "old": old, "ranking": ranking}
            self._lowest_old = st
        return st["ranking"][:k]

    def tally(self, net, kind, target=None, off=()):
        """Add the multiplications and additions of one pass over the activations the network last computed (net._act)."""
        if not self.count:
            return
        a = net._act
        m, ad = work2.forward_cost(net, a, off)
        self.mults["fwd"] += m; self.adds["fwd"] += ad
        if "bwd" in kind:
            m, ad = work2.backward_cost(net, a, target, off)
            self.mults["bwd"] += m; self.adds["bwd"] += ad

    def tally_update(self, expr, n_items, applied):
        """Arithmetic of a rule's expression, evaluated at n_items places, plus `applied` changes to a weight or bias
        (each: 1 multiplication by the plasticity, 1 addition)."""
        if not self.count:
            return
        m, a = work2.expr_ops(expr)
        self.mults["upd"] += (m + applied) * n_items
        self.adds["upd"] += (a + applied) * n_items

    def rule_state_numbers(self):
        return sum(len(m) for m in self.mem.values())

    def _count(self, idx, mult=1):
        for i in idx:
            self.passes += mult
            self.questions += mult * len(self.tasks[i].cases)
            self.work += mult * len(self.tasks[i].cases) * int(self.net.n_connections)

    # ------------------------------------------------ observations (cached
    # until the network changes; every uncached look costs passes)
    def measure(self, ref="current"):
        key = ("measure", json.dumps(ref))
        if key not in self.cache and isinstance(ref, dict) and "mix" in ref:
            # {"mix": [[task ref, weight], ...]}: the weighted sum of the parts
            err, gw, gb = 0.0, np.zeros_like(self.net.weight), np.zeros_like(self.net.bias)
            for r, w in ref["mix"]:
                e, a, b, _ = self.measure(r)
                err, gw, gb = err + w * e, gw + w * a, gb + w * b
            self.cache[key] = (err, gw, gb, list(self.net.node_id))
            self.cache[("gate",) + key] = sum(w * self.gate_slopes_of(r) for r, w in ref["mix"])
        if key not in self.cache:
            idx = self.refs(ref)
            err, gw, gb = 0.0, np.zeros_like(self.net.weight), np.zeros_like(self.net.bias)
            gate_total = None
            for i in idx:
                t = self.tasks[i]
                yt = None if isinstance(t, StreamTask) else self.layout.targets(self.net, t)
                if isinstance(t, StreamTask):
                    e, w, b = self.net.stream_error_and_slopes(*t.stream, loss=self.loss)
                else:
                    e, w, b = self.net.error_and_slopes(self.layout.inputs(t), yt, loss=self.loss)
                    self.tally(self.net, "fwd+bwd", yt)
                gg = self.net.gate_slopes
                gate_total = gg if gate_total is None else gate_total + gg
                err, gw, gb = err + e, gw + w, gb + b
            self._count(idx)
            self.cache[key] = (err, gw, gb, list(self.net.node_id))
            self.cache[("gate",) + key] = gate_total if gate_total is not None else np.zeros_like(self.net.gate_weight)
        return self.cache[key]

    def gate_slopes_of(self, ref):
        """The slope of the loss with respect to every gate weight, for the task(s) `ref` (0.6)."""
        self.measure(ref)
        return self.cache[("gate", "measure", json.dumps(ref))]

    def score_of(self, idx, silence=()):
        key = ("score", tuple(idx), tuple(silence))
        if key not in self.cache:
            res = []
            for i in idx:
                res.append(self.layout.score(self.net, self.tasks[i], silence))
                self.tally(self.net, "fwd", off=tuple(self.net.index(s) for s in silence))
            self._count(idx)
            if not silence:
                for i, r in zip(idx, res):
                    if r["mastered"]:
                        self.ever.add(i)
            self.cache[key] = ((sum(r["score"] for r in res) / len(res), all(r["mastered"] for r in res))
                               if res else (1.0, True))
        return self.cache[key][0]

    GAIN_WINDOW = 20

    def gain(self, i, window=None):
        """How far a task's error has fallen over the last `window` completed steps (inf if the task is younger than that)."""
        w = window or self.GAIN_WINDOW
        if len(self.loss_hist) < w or self.born_task.get(i, 10 ** 9) > self.step - w:
            return float("inf")
        return float(self.loss_hist[-w].get(i, 0.0) - self.measure(self.tasks[i].key)[0])

    def mastered_for(self, idx, steps):
        if len(self.mast_hist) < steps:
            return False
        return all(self.mast_hist[-k].get(i, False) for i in idx for k in range(1, steps + 1))

    def mastered_of(self, idx):
        self.score_of(idx)
        return self.cache[("score", tuple(idx), ())][1]

    def dependence(self, node, ref="current"):
        idx = self.refs(ref)
        return self.score_of(idx) - self.score_of(idx, (node,))

    def breaks(self, item, ref="seen"):
        """How many of the tasks in `ref` are mastered now but would not be if
        this node were silenced, or this connection were removed. A connection
        is tried on a copy of the network; the run's network is not touched."""
        idx = self.refs(ref)
        if isinstance(item, tuple):
            key = ("breaks-c", tuple(idx), item)
            if key not in self.cache:
                trial = self.net.copy()
                trial.remove_connection(*item)
                def _trial_score(i):
                    r = self.layout.score(trial, self.tasks[i])
                    self.tally(trial, "fwd")
                    return r["mastered"]
                self.cache[key] = sum(self.mastered_of([i]) and not _trial_score(i) for i in idx)
                self._count(idx)
            return self.cache[key]
        return sum(self.mastered_of([i]) and not self.mastered_after_silence(i, item) for i in idx)

    def trial(self, spec, item):
        """Try something on a COPY of the network and report what happened.

        spec: {"try": [actions], "rules": [rules], "steps": n, "report": "mastered"|"steps"|"score"}
        On the copy, the `try` actions run once with 'item' standing for the node
        or connection asked about, then `rules` run every step for up to n steps,
        stopping early once the current task is mastered. Reports 1.0 or 0.0
        (mastered by the end), the number of steps used (n+1 if never mastered),
        or the final score. The run's own network is not touched. The cost of the
        trial is added to the run's cost. The copy gets its own random stream,
        started from one draw of the run's."""
        child = self.fork()
        child.uses_error = any(k in json.dumps(spec["rules"]) for k in ('"stalled"', '"error"', '"slope"', '"pull"'))
        child.bound = item
        child.fire([{"when": "always", "do": spec["try"]}])
        child.cache = {}
        steps = int(spec["steps"])
        used = steps + 1
        for k in range(1, steps + 1):
            child.step = k
            if self.over_budget(child):
                break
            if child.mastered_of([child.current]):
                used = k - 1
                break
            if child.uses_error:
                child.series.append(child.measure("current")[0])
                child.norms.append(child.slope_norm("current"))
                child.norms_all.append(child.slope_norm("current", "allowed"))
            child.fire(spec["rules"])
        else:
            if child.mastered_of([child.current]):
                used = steps
        self.passes += child.passes
        self.questions += child.questions
        self.work += child.work
        rep = spec.get("report", "mastered")
        if rep == "mastered":
            return 1.0 if used <= steps else 0.0
        if rep == "steps":
            return float(used)
        return float(child.score_of([child.current]))

    def attempt(self, spec):
        """Try changes on a copy; keep the copy only if it works.

        spec: {"over": set, "try": [actions using 'item'], "rules": [rules],
               "steps": n, "repeat": bool, "keep_if": condition (default: the current task is mastered)}
        Goes through the items of the set in the order given. For each, a copy
        of the network gets the `try` actions, then `rules` for up to n steps.
        The first copy that ends with the current task mastered REPLACES the
        network (its operations are added to the trace, so replay still
        works) and the search stops, or starts again from the new network if
        `repeat` is true. If no item works the network is unchanged."""
        while True:
            won = False
            for item in self.items(spec["over"], None):
                child = self.fork()
                child.uses_error = any(k in json.dumps(spec["rules"]) for k in ('"stalled"', '"error"', '"slope"', '"pull"'))
                child.bound = item
                child.fire([{"when": "always", "do": spec["try"]}])
                child.cache = {}
                keep = spec.get("keep_if", {"mastered": "current"})
                ok = child.cond(keep)
                for kk in range(1, int(spec["steps"]) + 1):
                    if ok or self.over_budget(child):
                        break
                    child.step = kk
                    if child.uses_error:
                        child.series.append(child.measure("current")[0])
                        child.norms.append(child.slope_norm("current"))
                        child.norms_all.append(child.slope_norm("current", "allowed"))
                    child.fire(spec["rules"])
                    ok = child.cond(keep)
                self.passes += child.passes
                self.questions += child.questions
                self.work += child.work
                if ok:
                    self.net = child.net
                    self.born_node, self.born_conn = child.born_node, child.born_conn
                    for t in child.trace:
                        self.trace.append({**t, "step": self.step})
                    self.dirty = True
                    self.cache = {}
                    self.reset_phase()
                    won = True
                    break
            if not (won and spec.get("repeat")):
                return

    def over_budget(self, child):
        """A trial or attempt stops (and counts as not working) once the run's
        budget in passes or questions would be exceeded by it."""
        b = self.budget
        return (("passes" in b and self.passes + child.passes >= b["passes"])
                or ("questions" in b and self.questions + child.questions >= b["questions"]))

    def fork(self):
        c = object.__new__(Run)
        c.__dict__.update(self.__dict__)
        c.net = self.net.copy()
        c.trace, c.cache, c.born_node, c.born_conn = [], {}, dict(self.born_node), dict(self.born_conn)
        c.introduced, c.series, c.norms, c.norms_all = list(self.introduced), [], [], []
        c.rng = np.random.default_rng(int(self.rng.integers(2 ** 32)))
        c.passes = c.questions = c.step = 0
        c.work = 0
        c.stop_reason = None
        c.dirty = False
        return c

    def mastered_after_silence(self, i, node):
        self.score_of([i], (node,))
        return self.cache[("score", (i,), (node,))][1]

    def acts(self):
        """Every node's output on every question of the current task (one pass, cached)."""
        key = ("acts", self.current)
        if key not in self.cache:
            t = self.tasks[self.current]
            self.net.run(self.layout.inputs(t))
            self.cache[key] = self.net._act.copy()
            self.tally(self.net, "fwd")
            self._count([self.current])
        return self.cache[key]

    def activity(self, node):
        return float(np.abs(self.acts()).mean(axis=0)[self.net.index(node)])

    def mean_act(self, node):
        return float(self.acts().mean(axis=0)[self.net.index(node)])

    def mean_sq(self, node):
        return float((self.acts() ** 2).mean(axis=0)[self.net.index(node)])

    def coactivity(self, conn):
        a = self.acts()
        return float((a[:, self.net.index(conn[0])] * a[:, self.net.index(conn[1])]).mean())

    def mem_get(self, name, item):
        if name not in self.mem:
            raise StrategyError(f"no memory {name!r} in 'memory'")
        return self.mem[name].get(item, float(self.s["memory"][name].get("init", 0.0)))

    def incident(self, node, direction):
        n = self.net
        j = n.index(node)
        if direction == "in":
            return [(n.node_id[i], node) for i in range(n.n_nodes) if n.exists[i, j]]
        return [(node, n.node_id[k]) for k in range(n.n_nodes) if n.exists[j, k]]

    # ------------------------------------------------ expressions
    def num(self, e, item=None):
        if isinstance(e, bool):
            raise StrategyError("a number was expected")
        if isinstance(e, (int, float)):
            return float(e)
        if e == "step":
            return float(self.step)
        if isinstance(e, str):
            return self.quantity(e, item)
        if not isinstance(e, dict) or len(e) != 1:
            raise StrategyError(f"cannot read expression {e!r}")
        (k, v), = e.items()
        if k == "times":
            out = 1.0
            first = True
            for a in v:
                x = self.num(a, item)
                out = x if first else out * x
                first = False
            return out
        if k == "plus":
            out = 0.0
            for a in v:
                out += self.num(a, item)
            return out
        if k == "neg":
            return -self.num(v, item)
        if k == "param":
            try:
                return float(self.s["params"][v])
            except KeyError:
                raise StrategyError(f"no parameter {v!r} in 'params'") from None
        if k == "div":
            return self.num(v[0], item) / self.num(v[1], item)
        if k == "abs":
            return abs(self.num(v, item))
        if k == "sqrt":
            return float(np.sqrt(self.num(v, item)))
        if k == "pow":
            return float(np.power(self.num(v[0], item), self.num(v[1], item)))
        if k == "sign":
            return float(np.sign(self.num(v, item)))
        if k == "maximum":
            return max(self.num(v[0], item), self.num(v[1], item))
        if k == "minimum":
            return min(self.num(v[0], item), self.num(v[1], item))
        if k == "memory":
            if item is None:
                raise StrategyError("memory needs a node or connection to talk about")
            return self.mem_get(v, item)
        if k == "at":
            # {"at": ["src"|"dst", expression about a node]}: the expression, read at one end of the connection
            if not isinstance(item, tuple):
                raise StrategyError("'at' is about a connection")
            return self.num(v[1], item[0] if v[0] == "src" else item[1])
        if k in ("sum_in", "sum_out", "max_in", "max_out"):
            if isinstance(item, tuple) or item is None:
                raise StrategyError(f"{k!r} is about a node")
            vals = [self.num(v, c) for c in self.incident(item, "in" if k.endswith("in") else "out")]
            if not vals:
                return 0.0
            return float(sum(vals)) if k.startswith("sum") else float(max(vals))
        if k == "round":
            return float(round(self.num(v, item)))
        if k == "floor":
            return float(np.floor(self.num(v, item)))
        if k == "normal":
            return float(self.rng.normal(0, self.num(v, item)))
        if k == "error":
            return float(self.measure(v)[0])
        if k == "score":
            return float(self.score_of(self.refs(v)))
        if k == "size":
            n = self.net
            return float({"hidden": n.n_hidden, "nodes": n.n_nodes, "connections": n.n_connections}[v])
        if k == "n_tasks":
            return float(len(self.refs(v)))
        if k == "gain":
            return self.gain(self.refs(v["task"] if isinstance(v, dict) else v)[0], v.get("steps") if isinstance(v, dict) else None)
        if k == "tasks_left":
            return float(len(self.tasks) - len(self.introduced))
        if k == "tasks_seen":
            return float(len(self.introduced))
        if k == "slope_norm":
            return self.slope_norm(v)
        if k == "slope_norm_allowed":
            return self.slope_norm(v, "allowed")
        if k == "ago":
            # a value measured `steps` steps ago in the current phase; nan if the phase is younger
            src = {"error": self.series, "slope_norm": self.norms,
                   "slope_norm_allowed": self.norms_all}[v["of"]]
            m = int(self.num(v["steps"]))
            return float(src[-1 - m]) if len(src) > m else float("nan")
        if k == "steps_on_task":
            return float(self.step - self.task_since)
        if k == "steps_since_change":
            return float(len(self.series))
        if k in ("slope", "pull"):
            return self.quantity("slope", item, task=v)
        if k in ("max", "min"):
            vals = [self.quantity(v["q"], it) for it in self.items(v["of"], v.get("kind"))]
            if not vals:
                return float("-inf") if k == "max" else float("inf")
            return float(max(vals) if k == "max" else min(vals))
        if k == "count":
            return float(len(self.items(v, None)))
        raise StrategyError(f"unknown expression {k!r}")

    def quantity(self, name, item, task=None):
        """A number about one node or one connection (`item`)."""
        if isinstance(name, dict) and next(iter(name)) == "trial":
            return self.trial(name["trial"], item)
        if isinstance(name, dict):                      # {"slope": task ref} and the like
            (name, task), = name.items()
        if task is None:
            task = "seen" if name == "breaks" else "current"
        if item is None:
            raise StrategyError(f"{name!r} needs a node or connection to talk about")
        is_conn = isinstance(item, tuple)
        if isinstance(item, GatePair) and name in ("slope", "abs_slope", "weight", "abs_weight", "plasticity", "age"):
            i, j = self.net.index(item[0]), self.net.index(item[1])
            if name in ("slope", "abs_slope"):
                v = float(self.gate_slopes_of(task)[i, j])
                return abs(v) if name == "abs_slope" else v
            if name == "plasticity":
                return float(self.net.gate_plasticity[i, j])
            if name == "age":
                return float(self.step - self.born_conn.get(item, 0))
            w = float(self.net.gate_weight[i, j])
            return abs(w) if name == "abs_weight" else w
        if name in ("slope", "abs_slope"):
            _, gw, gb, ids = self.measure(task)
            if is_conn:
                v = gw[ids.index(item[0]), ids.index(item[1])]
            else:
                v = gb[ids.index(item)]
            return float(abs(v) if name == "abs_slope" else v)
        if name == "plasticity" and not is_conn:
            return float(self.net.bias_plasticity[self.net.index(item)])
        if name == "breaks":
            return float(self.breaks(item, task))
        if name in ("weight", "abs_weight", "plasticity"):
            if not is_conn:
                raise StrategyError(f"{name!r} is about a connection")
            i, j = self.net.index(item[0]), self.net.index(item[1])
            if name == "plasticity":
                return float(self.net.plasticity[i, j])
            w = float(self.net.weight[i, j])
            return abs(w) if name == "abs_weight" else w
        if name == "bias":
            return float(self.net.bias[self.net.index(item)])
        if name == "age":
            born = self.born_conn.get(item, 0) if is_conn else self.born_node.get(item, 0)
            return float(self.step - born)
        if name in ("dependence", "ablation"):           # 0.5: "ablation" is the standard name for "dependence"
            return float(self.dependence(item, task))
        if name == "attribution":
            return self.attribution_of(item, task)
        if name == "depth":
            return float(regions.depth(self.net.exists)[self.net.index(item)])
        if name == "activity":
            return self.activity(item)
        if name == "mean_act":
            return self.mean_act(item)
        if name == "mean_sq":
            return self.mean_sq(item)
        if name == "coactivity":
            if not is_conn:
                raise StrategyError("'coactivity' is about a connection")
            return self.coactivity(item)
        raise StrategyError(f"unknown quantity {name!r}")

    def cond(self, c):
        if c == "always":
            return True
        if not isinstance(c, dict) or len(c) != 1:
            raise StrategyError(f"cannot read condition {c!r}")
        (k, v), = c.items()
        if k == "all":
            return all(self.cond(x) for x in v)
        if k == "any":
            return any(self.cond(x) for x in v)
        if k == "not":
            return not self.cond(v)
        if k == "mastered":
            return self.mastered_of(self.refs(v))
        if k == "stalled":
            w, d = int(self.num(v["window"])), float(self.num(v["drop"]))
            if v.get("task", self.watch) != self.watch:
                raise StrategyError("stalled follows the error named by the strategy's 'watch' ('current' or 'seen')")
            return len(self.series) >= w and self.series[-1] > (1 - d) * self.series[-w]
        if k == "mastered_for":
            return self.mastered_for(self.refs(v["task"]), int(v["steps"]))
        if k == "every":
            return self.step % int(v) == 0
        if k == "shape_changed":
            if v != "this_step":
                raise StrategyError("shape_changed only knows 'this_step'")
            return self.shaped_step == self.step
        if k in CMP:
            return bool(CMP[k](self.num(v[0]), self.num(v[1])))
        raise StrategyError(f"unknown condition {k!r}")

    # ------------------------------------------------ sets of nodes / connections
    def node_base(self, name):
        n = self.net
        if name == "inputs":
            return n.input_ids
        if name == "hidden":
            return n.hidden_ids
        if name == "outputs":
            return n.output_ids
        if name == "newest_hidden":
            return n.hidden_ids[-1:]
        if name == "computing":
            return n.hidden_ids + n.output_ids
        if name == "all":
            return list(n.node_id)
        raise StrategyError(f"unknown node set {name!r}")

    def conn_base(self, spec):
        n = self.net
        if isinstance(spec, dict) and "gates" in spec:               # 0.6: the gate connections
            g = spec["gates"]
            if g == "existing":
                return [GatePair((s, d)) for s, d, _, _ in n.gates()]
            out = []
            for s in self.items(g["pairs"]["from"], "node"):
                for d in self.items(g["pairs"]["to"], "node"):
                    i, j = n.index(s), n.index(d)
                    if i < j and n.kind[j] != "in" and n.kind[i] != "out" and not n.gate_exists[i, j]:
                        out.append(GatePair((s, d)))
            return out
        if spec == "existing":
            return [(s, d) for s, d, _, _ in n.connections()]
        if isinstance(spec, dict) and "pairs" in spec:
            p = spec["pairs"]
            which = spec.get("which", "missing")
            out = []
            for s in self.items(p["from"], "node"):
                for d in self.items(p["to"], "node"):
                    i, j = n.index(s), n.index(d)
                    if i >= j or n.kind[j] == "in" or n.kind[i] == "out":
                        continue
                    if (which == "missing") == (not n.exists[i, j]):
                        out.append((s, d))
            return out
        raise StrategyError(f"unknown connection set {spec!r}")

    def items(self, spec, kind):
        """Evaluate a set expression to a list of node ids or (from, to) pairs."""
        if isinstance(spec, dict) and "list" in spec:          # used inside the interpreter by kernels
            return list(spec["list"])
        if spec == "item":
            if self.bound is None:
                raise StrategyError("'item' is only meaningful inside a trial")
            return [self.bound]
        if isinstance(spec, str) and spec != "existing":
            return list(self.node_base(spec))
        if spec == "existing" or (isinstance(spec, dict) and ("pairs" in spec or "gates" in spec)):
            return self.conn_base(spec)
        if isinstance(spec, dict) and "union" in spec:
            got = []
            for part in spec["union"]:
                got += [x for x in self.items(part, kind) if x not in got]
            order = self.net.node_id
            return sorted(got, key=order.index) if kind == "node" else got
        if isinstance(spec, dict) and "outputs_of" in spec:
            outs = self.net.output_ids
            cols = sorted({c for i in self.refs(spec["outputs_of"]) for c in self.layout.cols[self.tasks[i].key]})
            return [outs[c] for c in cols]
        if isinstance(spec, dict) and (set(spec) & REGION_FORMS):
            return self.region(spec)
        if isinstance(spec, dict) and "of" in spec:
            base = self.items(spec["of"], kind)
            if "where" in spec:
                q, op, val = spec["where"]
                base = [b for b in base if CMP[op](self.quantity(q, b), float(val))]
            if "sorted" in spec:
                vals = [self.quantity(spec["sorted"], b) for b in base]
                order = sorted(range(len(base)), key=lambda z: vals[z], reverse=bool(spec.get("descending")))
                base = [base[z] for z in order]
            if "top" in spec or "bottom" in spec:
                k = int(spec.get("top", spec.get("bottom")))
                vals = [self.quantity(spec["by"], b) for b in base]
                order = sorted(range(len(base)), key=lambda z: vals[z], reverse="top" in spec)
                keep = sorted(order[:k])
                base = [base[z] for z in keep]
            if "random" in spec:
                k = min(int(spec["random"]), len(base))
                if k:
                    keep = sorted(self.rng.choice(len(base), k, replace=False).tolist())
                    base = [base[z] for z in keep]
                else:
                    base = []
            return base
        raise StrategyError(f"cannot read set {spec!r}")

    # ------------------------------------------------ addresses and regions (0.5, design section 5.1)
    def region(self, spec):
        """A set of nodes written in graph terms: depth, cones, balls, channels, intersections, differences."""
        n = self.net
        ids = n.node_id
        pos = lambda S: [n.index(v) for v in self.items(S, "node")]
        back = lambda P: [ids[i] for i in sorted(P)]
        if "depth" in spec:
            d = regions.depth(n.exists)
            lo, hi = (spec["depth"], spec["depth"]) if isinstance(spec["depth"], int) else spec["depth"]
            return [ids[i] for i in range(len(ids)) if lo <= d[i] <= hi]
        if "input_cone" in spec:
            return back(regions.input_cone(n.exists, pos(spec["input_cone"]), bool(spec.get("inclusive"))))
        if "output_cone" in spec:
            return back(regions.output_cone(n.exists, pos(spec["output_cone"]), bool(spec.get("inclusive"))))
        if "ball" in spec:
            b = spec["ball"]
            return back(regions.ball(n.exists, pos(b["of"]), int(b["k"])))
        if "channel" in spec:
            c = spec["channel"]
            if c == "in":
                return list(n.input_ids)
            if c == "out":
                return list(n.output_ids)
            return self.items({"outputs_of": c}, "node")
        if "intersection" in spec:
            got = None
            for part in spec["intersection"]:
                cur = set(self.items(part, "node"))
                got = cur if got is None else got & cur
            return [v for v in ids if v in got]
        if "difference" in spec:
            a, b = spec["difference"]
            drop = set(self.items(b, "node"))
            return [v for v in self.items(a, "node") if v not in drop]
        raise StrategyError(f"cannot read region {spec!r}")

    def attribution_of(self, node, ref="current"):
        """A(v, T), averaged over the tasks of `ref`. One backward pass per task."""
        key = ("attribution", json.dumps(ref))
        if key not in self.cache:
            idx = self.refs(ref)
            tot = np.zeros(self.net.n_nodes)
            for i in idx:
                t = self.tasks[i]
                yt = self.layout.targets(self.net, t)
                tot += regions.attribution(self.net, self.layout.inputs(t), yt)
                self.tally(self.net, "fwd+bwd", yt)
            self._count(idx)
            self.cache[key] = (tot / max(len(idx), 1), list(self.net.node_id))
        a, ids = self.cache[key]
        return float(a[ids.index(node)])

    # ------------------------------------------------ the basic operations
    # Every change of the network goes through apply(); it writes the trace.
    def apply(self, op, **kw):
        n = self.net
        n.step = self.step
        if op == "add_node":
            nid = n.add_node(kw["bias"])
            self.born_node[nid] = self.step
            kw["node"] = nid
        elif op == "remove_node":
            n.remove_node(kw["node"])
            self.born_conn = {k: v for k, v in self.born_conn.items() if kw["node"] not in k}
            for m in self.mem.values():
                for key in [q for q in m if q == kw["node"] or (isinstance(q, tuple) and kw["node"] in q)]:
                    del m[key]
        elif op == "add_connection":
            n.add_connection(kw["src"], kw["dst"], kw["weight"], delay=kw.get("delay", 0), kind=kw.get("kind", "add"))
            self.born_conn[self._ck(kw)] = self.step
        elif op == "remove_connection":
            n.remove_connection(kw["src"], kw["dst"], kind=kw.get("kind", "add"))
            self.born_conn.pop(self._ck(kw), None)
            for m in self.mem.values():
                m.pop(self._ck(kw), None)
        elif op == "change_weight":
            n.change_weight(kw["src"], kw["dst"], kw["delta"], kind=kw.get("kind", "add"))
        elif op == "change_bias":
            n.change_bias(kw["node"], kw["delta"])
        elif op == "set_activation":                         # operation 11 (0.6: in every network; "gate": true sets the gate's function)
            n.set_activation(kw["node"], kw["name"], gate=bool(kw.get("gate")))
        elif op == "change_plasticity":
            if "node" in kw:
                n.change_plasticity(kw["delta"], node=kw["node"])
            else:
                n.change_plasticity(kw["delta"], src=kw["src"], dst=kw["dst"], kind=kw.get("kind", "add"))
        else:
            raise StrategyError(f"unknown operation {op}")
        self.trace.append({"step": self.step, "op": op, **kw})
        self.dirty = True
        if op in ("add_node", "remove_node", "add_connection", "remove_connection", "change_plasticity"):
            self.shaped_step = self.step
        if op in ("add_node", "remove_node", "add_connection", "remove_connection"):
            self.reset_phase()

    @staticmethod
    def _kind(pair):
        return {"kind": "gate"} if isinstance(pair, GatePair) else {}

    @staticmethod
    def _ck(kw):
        """The key under which a connection's age and rule state are kept: a gate is told apart from an ordinary connection."""
        return GatePair((kw["src"], kw["dst"])) if kw.get("kind") == "gate" else (kw["src"], kw["dst"])

    def add_aligned_node(self, spec):
        """Add one hidden node whose incoming strengths and bias come from
        candidate training, as in cascade correlation: `restarts` candidate
        nodes, each fed by every non-output node, are trained for `steps`
        steps (step size `rate`) to line up with the error that is left
        (covariance of the candidate's output with the residual); the best
        candidate wins. Its connections to each output get strength
        +-out_scale, signed to reduce that output's residual. Costs
        restarts x steps passes over the current task.
        This is the one recipe in the language that is not built from the
        listed observations; it is named, costed and written out here."""
        restarts, steps = int(spec.get("restarts", 24)), int(spec.get("steps", 80))
        lr, out_scale = float(spec.get("rate", 0.5)), float(spec.get("out_scale", 0.1))
        net = self.net
        t = self.tasks[self.current]
        x = self.layout.inputs(t)
        y = self.layout.targets(net, t)
        out = net.run(x)
        act = net._act
        feed = [j for j, kd in enumerate(net.kind) if kd != "out"]
        Z = act[:, feed]
        r = y.reshape(len(y), -1) - out
        rc = r - r.mean(0)
        denom = np.abs(rc).sum() + 1e-12
        W = self.rng.normal(0, 0.5, (restarts, Z.shape[1]))
        b = self.rng.normal(0, 0.3, restarts)
        for _ in range(steps):
            V = np.tanh(Z @ W.T + b)
            Vc = V - V.mean(0)
            sg = np.sign(Vc.T @ rc)
            dZ = (rc @ sg.T) * (1 - V ** 2)
            W += lr * (Z.T @ dZ).T / len(Z)
            b += lr * dZ.mean(0)
        V = np.tanh(Z @ W.T + b)
        Vc = V - V.mean(0)
        cov = Vc.T @ rc
        best = int(np.abs(cov).sum(1).argmax())
        sign = np.sign(cov[best])
        self.passes += restarts * steps
        self.questions += restarts * steps * len(t.cases)
        if self.count:      # a candidate node has len(feed) inputs: a forward pass and a backward pass cost 2 mults and 2 adds each per input (dense, nothing skipped)
            m = restarts * steps * len(t.cases) * len(feed) * 2
            self.mults["fwd"] += m // 2; self.adds["fwd"] += m // 2; self.mults["bwd"] += m // 2; self.adds["bwd"] += m // 2
        self.work += restarts * steps * len(t.cases) * len(feed)       # each candidate node has one connection from every non-output node
        ids = [net.node_id[j] for j in feed]
        outs = list(net.output_ids)
        self.apply("add_node", bias=float(b[best]))
        nid = self.trace[-1]["node"]
        for src, w in zip(ids, W[best]):
            self.apply("add_connection", src=src, dst=nid, weight=float(w))
        for kk, d in enumerate(outs):
            if sign[kk] != 0:
                self.apply("add_connection", src=nid, dst=d, weight=float(out_scale * sign[kk]))
            elif spec.get("connect_all"):
                self.apply("add_connection", src=nid, dst=d, weight=0.0)


    # ------------------------------------------------ memory and local rules (design 0.4)
    def remember(self, v, items=None):
        """Set a memory for every item in a set. All new values are worked out first, from the memory as it
        stands, then written (so no item sees another's new value)."""
        name = v["name"]
        if name not in self.mem:
            raise StrategyError(f"no memory {name!r} in 'memory'")
        targets = items if items is not None else self.items(v["on"], "node" if self.s["memory"][name]["on"] == "node" else "conn")
        vals = [self.num(v["to"], t) for t in targets]
        self.tally_update(v["to"], len(targets), 0)
        for t, x in zip(targets, vals):
            self.mem[name][t] = float(x)

    def kernel(self, name):
        try:
            return self.s["kernels"][name]
        except KeyError:
            raise StrategyError(f"no kernel {name!r} in 'kernels'") from None

    def apply_kernel(self, v):
        """Apply one local rule at every item of a set: each action of the kernel's body is applied, in order, to
        every item (the same expression, read at that item), all items of one action together."""
        kern = self.kernel(v["kernel"])
        kind = kern["item"]
        over = v["over"]
        items = self.items(over, "node" if kind == "node" else "conn")
        if not items:
            return
        ctx = VecCtx(self, "node" if kind == "node" else "conn", items) if (self.vector and self.vectorisable(kern) and not (isinstance(over, dict) and "gates" in over)) else None
        for a in kern["do"]:
            (k, body), = a.items()
            if ctx is not None:
                self.apply_vector(ctx, k, body, over)
            elif k == "remember":
                self.remember(body, items)
            else:
                self.act({k: {"on": {"list": items}, "by": body["by"]}})
            # observations are taken before any action of the rule (the cache is cleared when the rule ends)

    VEC_OK = {"times", "plus", "neg", "param", "div", "abs", "sqrt", "pow", "sign", "maximum", "minimum", "memory",
              "slope", "pull", "at", "sum_in", "sum_out", "max_in", "max_out"}
    VEC_Q = {"slope", "abs_slope", "weight", "abs_weight", "plasticity", "bias", "age", "activity", "mean_act", "mean_sq", "coactivity", "step"}

    def vectorisable(self, kern):
        def ok(e):
            if isinstance(e, bool):
                return False
            if isinstance(e, (int, float)):
                return True
            if isinstance(e, str):
                return e in self.VEC_Q
            if not isinstance(e, dict) or len(e) != 1:
                return False
            (k, v), = e.items()
            if k not in self.VEC_OK:
                return False
            if k in ("times", "plus"):
                return all(ok(x) for x in v)
            if k in ("div", "pow", "maximum", "minimum"):
                return ok(v[0]) and ok(v[1])
            if k in ("neg", "abs", "sqrt", "sign", "sum_in", "sum_out", "max_in", "max_out"):
                return ok(v)
            if k == "at":
                return ok(v[1])
            return True
        return all(ok(b.get("to", b.get("by"))) for a in kern["do"] for b in a.values())

    def apply_vector(self, ctx, k, body, over):
        x = ctx.value(body["to"] if k == "remember" else body["by"])
        self.tally_update(body["to"] if k == "remember" else body["by"], len(ctx.items), 1 if k in ("change_weight", "change_bias") else 0)
        x = np.broadcast_to(np.asarray(x, float), (len(ctx.items),)).copy()
        if k == "remember":
            m = self.mem[body["name"]]
            for it, val in zip(ctx.items, x):
                m[it] = float(val)
            return
        n = self.net
        if k in ("change_weight", "change_plasticity"):
            if k == "change_plasticity":
                for (sd, d), val in zip(ctx.items, x):
                    self.apply("change_plasticity", src=sd, dst=d, delta=float(val))
                return
            D = np.zeros_like(n.weight)
            D[ctx.i, ctx.j] = x
            n.step = self.step
            n.change_all(D, 0.0)
            if self.trace_weights:
                self.trace.append({"step": self.step, "op": "change_weights", "src": [a for a, _ in ctx.items],
                                   "dst": [b for _, b in ctx.items], "delta": x.tolist()})
            self.dirty = True
        elif k == "change_bias":
            B = np.zeros(n.n_nodes)
            B[ctx.i] = x
            n.step = self.step
            n.change_all(np.zeros_like(n.weight), B)
            if self.trace_weights:
                self.trace.append({"step": self.step, "op": "change_biases", "node": list(ctx.items), "delta": x.tolist()})
            self.dirty = True
        else:
            for it, val in zip(ctx.items, x):
                self.apply("change_plasticity", node=it, delta=float(val))

    # ------------------------------------------------ actions
    def act(self, a):
        if not isinstance(a, dict) or len(a) != 1:
            raise StrategyError(f"cannot read action {a!r}")
        (k, v), = a.items()
        if k == "add_node" and "aligned" in v:
            self.add_aligned_node(v["aligned"])
        elif k == "add_node":
            nid = None
            pre = {"from": self.items(v.get("connect_from", []), "node") if v.get("connect_from") else [],
                   "to": self.items(v.get("connect_to", []), "node") if v.get("connect_to") else []}
            self.apply("add_node", bias=self.num(v.get("bias", 0.0)))
            nid = self.trace[-1]["node"]
            delayed = {"delay": int(v["delay"])} if v.get("delay") else {}       # 0.6: the connections into the new node carry a delay
            for s in pre["from"]:
                self.apply("add_connection", src=s, dst=nid, weight=self.num(v["strength"]), **delayed)
            for d in pre["to"]:
                self.apply("add_connection", src=nid, dst=d, weight=self.num(v["strength"]))
        elif k == "remove_node":
            for node in self.items(v["on"], "node"):
                self.apply("remove_node", node=node)
        elif k == "add_connection":
            for p in self.items(v["on"], "conn"):
                s, d = p
                self.apply("add_connection", src=s, dst=d, weight=self.num(v["strength"], p), **self._kind(p))
        elif k == "remove_connection":
            for p in self.items(v["on"], "conn"):
                self.apply("remove_connection", src=p[0], dst=p[1], **self._kind(p))
        elif k == "change_weight":
            targets = self.items(v["on"], "conn")
            deltas = [self.num(v["by"], t) for t in targets]
            self.tally_update(v["by"], len(targets), 1)
            for p, x in zip(targets, deltas):
                self.apply("change_weight", src=p[0], dst=p[1], delta=x, **self._kind(p))
        elif k == "change_bias":
            targets = self.items(v["on"], "node")
            deltas = [self.num(v["by"], t) for t in targets]
            self.tally_update(v["by"], len(targets), 1)
            for t, x in zip(targets, deltas):
                self.apply("change_bias", node=t, delta=x)
        elif k == "change_plasticity":
            targets = self.items(v["on"], "conn")
            deltas = [self.num(v["by"], t) for t in targets]
            for p, x in zip(targets, deltas):
                self.apply("change_plasticity", src=p[0], dst=p[1], delta=x, **self._kind(p))
        elif k == "change_bias_plasticity":
            targets = self.items(v["on"], "node")
            deltas = [self.num(v["by"], t) for t in targets]
            for t, x in zip(targets, deltas):
                self.apply("change_plasticity", node=t, delta=x)
        elif k == "set_activation":
            for t in self.items(v["on"], "node"):
                self.apply("set_activation", node=t, name=v["to"], **({"gate": True} if v.get("gate") else {}))
        elif k == "attempt":
            self.attempt(v)
        elif k == "end_step":
            self.end_flag = True            # the rules below this one do not run in this pass (an 'else')
        elif k == "again":
            self.again_flag = True          # end this pass; run the rules again at once, in the same step
        elif k == "remember":
            self.remember(v)
        elif k == "apply":
            self.apply_kernel(v)
        elif k == "introduce_next_task":
            if len(self.introduced) < len(self.tasks):
                self.introduced.append(len(self.introduced))
                self.current = self.introduced[-1]
                self.born_task[self.current] = self.step
                self.task_since = self.step
                self.reset_phase()
                self.trace.append({"step": self.step, "op": "introduce_task", "task": self.tasks[self.current].key})
        elif k == "set_current":
            new = self.refs(v)[0]
            if new not in self.introduced:
                raise StrategyError("set_current names a task not yet introduced")
            if new != self.current:
                self.current = new
                self.task_since = self.step
                self.reset_phase()
                self.trace.append({"step": self.step, "op": "set_current", "task": self.tasks[new].key})
        elif k == "stop":
            self.stop_reason = v
            if v == "mastered":
                self.mastered_at = self.step
        else:
            raise StrategyError(f"unknown action {k!r}")

    # ------------------------------------------------ one run
    def fire(self, rules):
        for r in rules:
            if self.stop_reason or self.again_flag or self.end_flag:
                if self.dirty:
                    self.cache = {}
                    self.dirty = False
                return
            if self.cond(r["when"]):
                for a in (r["do"] if isinstance(r["do"], list) else [r["do"]]):
                    self.act(a)
                    if self.stop_reason:
                        return
                    if self.again_flag or self.end_flag:
                        break
                # observations inside a rule are taken before any of its
                # actions; a new rule sees the changed network
                if self.dirty:
                    self.cache = {}
                    self.dirty = False

    def go(self):
        self.dirty = False
        self.fire(self.s.get("setup", []))
        self.cache = {}
        self.reset_phase()
        max_steps = int(self.budget.get("steps", 1000))
        while self.step < max_steps and not self.stop_reason:
            self.step += 1
            while True:
                self.again_flag = False
                self.end_flag = False
                if self.uses_error:
                    self.series.append(self.measure(self.watch)[0])
                    self.norms.append(self.slope_norm(self.watch))
                    self.norms_all.append(self.slope_norm(self.watch, "allowed"))
                if self.keep_hist:
                    self.pending = ({i: self.measure(self.tasks[i].key)[0] for i in self.introduced},
                                    {i: self.mastered_of([i]) for i in self.introduced})
                self.fire(self.s["rules"])
                if not self.again_flag or self.stop_reason:
                    break
            if self.keep_hist and self.pending is not None and not self.stop_reason:
                self.loss_hist.append(self.pending[0])
                self.mast_hist.append(self.pending[1])
            if self.stop_reason:
                break
            if "passes" in self.budget and self.passes >= self.budget["passes"]:
                self.stop_reason = "budget:passes"
            if "questions" in self.budget and self.questions >= self.budget["questions"]:
                self.stop_reason = "budget:questions"
        if not self.stop_reason:
            self.stop_reason = "budget:steps"
        return self.result()

    def result(self):
        n = self.net
        final = {t.name: self.layout.score(n, t)["score"] for t in self.tasks}
        return {"steps_to_mastery": self.mastered_at, "mastered": int(self.mastered_at is not None),
                "steps": self.step, "stop": self.stop_reason,
                "hidden": n.n_hidden, "nodes": n.n_nodes, "connections": n.n_connections,
                "passes": self.passes, "questions": self.questions, "work": self.work,
                "work_per_answer": int(n.n_connections),
                "work_connection_uses": self.work,      # 0.5: the old count, under a name that says what it is ("work" still holds it)
                "mults": dict(self.mults), "adds": dict(self.adds),
                "compute": sum(self.mults.values()) + sum(self.adds.values()),
                "compute_forward": self.mults["fwd"] + self.adds["fwd"], "compute_backward": self.mults["bwd"] + self.adds["bwd"],
                "compute_update": self.mults["upd"] + self.adds["upd"],
                "memory": work2.memory_cost(n, self.rule_state_numbers()),
                "final_scores": final, "network": n.to_dict(),
                "start": self.start_spec, "trace": self.trace}



class VecCtx:
    """The numbers a local rule reads, for every item of one set at once (the fast way to apply a rule at every place).
    Its answers must equal reading the items one at a time; test_local.py checks that on random rules and networks."""

    def __init__(self, run, kind, items):
        self.r, self.kind, self.items = run, kind, list(items)
        n = run.net
        if kind == "conn":
            self.i = np.array([n.index(a) for a, _ in self.items])
            self.j = np.array([n.index(b) for _, b in self.items])
        else:
            self.i = np.array([n.index(a) for a in self.items])
        self._q = {}

    def reset(self):
        self._q = {}

    def quantity(self, name, task="current"):
        r, n = self.r, self.r.net
        conn = self.kind == "conn"
        if name in ("slope", "abs_slope"):
            _, gw, gb, ids = r.measure(task)
            v = gw[self.i, self.j] if conn else gb[self.i]
            v = np.abs(v) if name == "abs_slope" else v
        elif name in ("weight", "abs_weight"):
            v = n.weight[self.i, self.j] if conn else None
            if not conn:
                raise StrategyError(f"{name!r} is about a connection")
            v = np.abs(v) if name == "abs_weight" else v
        elif name == "plasticity":
            v = n.plasticity[self.i, self.j] if conn else n.bias_plasticity[self.i]
        elif name == "bias":
            if conn:
                raise StrategyError("'bias' is about a node")
            v = n.bias[self.i]
        elif name == "age":
            born = r.born_conn if conn else r.born_node
            v = np.array([r.step - born.get(it, 0) for it in self.items], float)
        elif name == "activity":
            if conn:
                raise StrategyError("'activity' is about a node")
            v = np.abs(r.acts()).mean(axis=0)[self.i]
        elif name == "mean_act":
            if conn:
                raise StrategyError("'mean_act' is about a node")
            v = r.acts().mean(axis=0)[self.i]
        elif name == "mean_sq":
            if conn:
                raise StrategyError("'mean_sq' is about a node")
            v = (r.acts() ** 2).mean(axis=0)[self.i]
        elif name == "coactivity":
            if not conn:
                raise StrategyError("'coactivity' is about a connection")
            a = r.acts()
            v = (a[:, self.i] * a[:, self.j]).mean(axis=0)
        elif name == "step":
            v = float(r.step)
        else:
            raise StrategyError(f"unknown quantity {name!r}")
        return v

    def value(self, e):
        r = self.r
        if isinstance(e, (int, float)) and not isinstance(e, bool):
            return float(e)
        if isinstance(e, str):
            return self.quantity(e)
        (k, v), = e.items()
        if k == "times":
            out = 1.0
            for a in v:
                out = out * self.value(a)
            return out
        if k == "plus":
            out = 0.0
            for a in v:
                out = out + self.value(a)
            return out
        if k == "neg":
            return -self.value(v)
        if k == "param":
            return float(r.s["params"][v])
        if k == "div":
            return self.value(v[0]) / self.value(v[1])
        if k == "abs":
            return np.abs(self.value(v))
        if k == "sqrt":
            return np.sqrt(self.value(v))
        if k == "pow":
            return np.power(self.value(v[0]), self.value(v[1]))
        if k == "sign":
            return np.sign(self.value(v))
        if k == "maximum":
            return np.maximum(self.value(v[0]), self.value(v[1]))
        if k == "minimum":
            return np.minimum(self.value(v[0]), self.value(v[1]))
        if k == "memory":
            init = float(r.s["memory"][v].get("init", 0.0))
            m = r.mem[v]
            return np.array([m.get(it, init) for it in self.items], float)
        if k in ("slope", "pull"):
            return self.quantity("slope", v)
        if k == "at":
            nodes = [a if v[0] == "src" else b for a, b in self.items]
            sub = VecCtx(r, "node", nodes)
            return sub.value(v[1])
        if k in ("sum_in", "sum_out", "max_in", "max_out"):
            n = r.net
            conns = r.conn_base("existing")
            cc = VecCtx(r, "conn", conns)
            q = np.broadcast_to(np.asarray(cc.value(v), float), (len(conns),))
            col = cc.j if k.endswith("in") else cc.i
            if k.startswith("sum"):
                tot = np.zeros(n.n_nodes)
                np.add.at(tot, col, q)
            else:
                tot = np.full(n.n_nodes, -np.inf)
                np.maximum.at(tot, col, q)
                tot[np.isinf(tot)] = 0.0
            return tot[self.i]
        raise StrategyError(f"cannot read {k!r} in a local rule")


# ----------------------------------------------------------------- checking
ACTIONS = {"add_node", "remove_node", "add_connection", "remove_connection", "change_weight",
           "change_bias", "change_plasticity", "change_bias_plasticity", "introduce_next_task",
           "set_current", "stop", "attempt", "remember", "apply", "again", "end_step", "set_activation"}
CONDS = {"all", "any", "not", "mastered", "mastered_for", "stalled", "every", "shape_changed", *CMP}
EXPRS = {"n_tasks", "gain", "abs", "sqrt", "pow", "sign", "maximum", "minimum", "memory", "at", "sum_in", "sum_out", "max_in", "max_out",
         "times", "plus", "neg", "param", "div", "round", "floor", "normal", "error", "score", "size", "tasks_left", "tasks_seen", "steps_since_change",
         "slope_norm", "slope_norm_allowed", "ago", "steps_on_task", "slope", "pull", "max", "min", "count"}
REGION_FORMS = {"depth", "input_cone", "output_cone", "ball", "channel", "intersection", "difference"}
QUANTITIES = {"attribution", "ablation", "depth", "slope", "abs_slope", "weight", "abs_weight", "plasticity", "bias", "age", "dependence",
              "breaks", "activity", "step", "mean_act", "mean_sq", "coactivity"}
NODE_SETS = {"inputs", "hidden", "outputs", "computing", "all", "item", "newest_hidden"}
TASK_REFS = {"current", "seen", "all", "old", "slipped", "newest", "lowest_seen", "unmastered", "slipped_ever", "lowest_slipped", "highest_error", "fastest"}


def _bad(what, x):
    raise StrategyError(f"cannot read {what}: {x!r}")


def _check_expr(e):
    if isinstance(e, bool):
        _bad("number", e)
    if isinstance(e, (int, float)):
        return
    if isinstance(e, str):
        if e not in QUANTITIES:
            _bad("quantity", e)
        return
    if not isinstance(e, dict) or len(e) != 1 or next(iter(e)) not in EXPRS:
        _bad("expression", e)
    (k, v), = e.items()
    if k in ("times", "plus"):
        for a in v:
            _check_expr(a)
    elif k in ("neg", "round", "floor", "abs", "sqrt", "sign", "sum_in", "sum_out", "max_in", "max_out"):
        _check_expr(v)
    elif k in ("pow", "maximum", "minimum"):
        _check_expr(v[0]); _check_expr(v[1])
    elif k == "at":
        if v[0] not in ("src", "dst"):
            _bad("end of a connection", v[0])
        _check_expr(v[1])
    elif k == "div":
        _check_expr(v[0]); _check_expr(v[1])
    elif k == "normal":
        _check_expr(v)
    elif k in ("max", "min"):
        _check_set(v["of"])
        if v["q"] not in QUANTITIES and not isinstance(v["q"], dict):
            _bad("quantity", v["q"])


def _check_cond(c):
    if c == "always":
        return
    if not isinstance(c, dict) or len(c) != 1 or next(iter(c)) not in CONDS:
        _bad("condition", c)
    (k, v), = c.items()
    if k in ("all", "any"):
        for x in v:
            _check_cond(x)
    elif k == "not":
        _check_cond(v)
    elif k in CMP:
        if len(v) != 2:
            _bad("comparison", c)
        _check_expr(v[0]); _check_expr(v[1])
    elif k == "stalled" and not {"window", "drop"} <= set(v):
        _bad("stalled", c)


def _check_set(x):
    if isinstance(x, str):
        if x not in NODE_SETS and x != "existing":
            _bad("set", x)
        return
    if isinstance(x, dict) and "gates" in x:
        g = x["gates"]
        if g != "existing":
            _check_set(g["pairs"]["from"]); _check_set(g["pairs"]["to"])
        return
    if not isinstance(x, dict) or not (({"of", "pairs", "outputs_of", "union"} | REGION_FORMS) & set(x)):
        _bad("set", x)
    if set(x) & REGION_FORMS:
        for k in ("input_cone", "output_cone"):
            if k in x:
                _check_set(x[k])
        if "ball" in x:
            _check_set(x["ball"]["of"])
        for k in ("intersection", "difference"):
            for part in x.get(k, []):
                _check_set(part)
        return
    if "outputs_of" in x:
        return
    if "union" in x:
        for part in x["union"]:
            _check_set(part)
        return
    if "pairs" in x:
        _check_set(x["pairs"]["from"]); _check_set(x["pairs"]["to"])
    else:
        _check_set(x["of"])
        if "sorted" in x and not isinstance(x["sorted"], (str, dict)):
            _bad("sorted", x["sorted"])
        if "where" in x and (len(x["where"]) != 3 or x["where"][1] not in CMP):
            _bad("where", x["where"])
        for q in [x.get("where", [None])[0], x.get("by")]:
            if isinstance(q, dict) and "trial" in q:
                t = q["trial"]
                if not {"try", "rules", "steps"} <= set(t):
                    _bad("trial", t)
                for a in t["try"]:
                    _check_action(a)
                for r in t["rules"]:
                    _check_cond(r["when"])
                    for a in (r["do"] if isinstance(r["do"], list) else [r["do"]]):
                        _check_action(a)
        if ("top" in x or "bottom" in x) and "by" not in x:
            _bad("top/bottom without 'by'", x)


def _check_action(a):
    if not isinstance(a, dict) or len(a) != 1 or next(iter(a)) not in ACTIONS:
        _bad("action", a)
    (k, v), = a.items()
    if k == "add_node" and "aligned" not in v:
        _check_expr(v.get("strength", 0.0)); _check_expr(v.get("bias", 0.0))
    elif k == "attempt":
        _check_set(v["over"])
        _check_cond(v.get("keep_if", "always"))
        for a2 in v["try"]:
            _check_action(a2)
        for r in v["rules"]:
            _check_cond(r["when"])
            for a2 in (r["do"] if isinstance(r["do"], list) else [r["do"]]):
                _check_action(a2)
    elif k == "remember":
        _check_set(v["on"]); _check_expr(v["to"])
    elif k == "apply":
        _check_set(v["over"])
    elif k in ("remove_node", "remove_connection"):
        _check_set(v["on"])
    elif k == "set_activation":
        _check_set(v["on"])
        if v["to"] not in (("tanh", "sigmoid", "hard_signed", "hard_unsigned") if v.get("gate") else ("tanh", "relu", "sigmoid", "identity")):
            _bad("activation function", v["to"])
    elif k == "add_connection":
        _check_set(v["on"]); _check_expr(v["strength"])
    elif k in ("change_weight", "change_bias", "change_plasticity", "change_bias_plasticity"):
        _check_set(v["on"]); _check_expr(v["by"])


LOCAL_EXPRS = {"times", "plus", "neg", "param", "div", "abs", "sqrt", "pow", "sign", "maximum", "minimum", "memory", "slope",
               "pull", "at", "sum_in", "sum_out", "max_in", "max_out"}
LOCAL_QUANTITIES = {"slope", "abs_slope", "weight", "abs_weight", "plasticity", "bias", "age", "activity", "mean_act",
                    "coactivity", "step", "dependence", "mean_sq"}


def _local_expr(e, kind, strategy, where):
    """A local rule may read only: numbers, parameters, the step, the item's own quantities, its memories, the
    two ends of a connection (`at`), and the connections touching a node (`sum_in`...). Nothing global."""
    if isinstance(e, bool):
        _bad("number", e)
    if isinstance(e, (int, float)):
        return 1
    if isinstance(e, str):
        if e not in LOCAL_QUANTITIES:
            raise StrategyError(f"{where}: {e!r} is not local")
        return 1
    if not isinstance(e, dict) or len(e) != 1 or next(iter(e)) not in LOCAL_EXPRS:
        raise StrategyError(f"{where}: {e!r} is not a local expression")
    (k, v), = e.items()
    if k in ("times", "plus"):
        return 1 + sum(_local_expr(a, kind, strategy, where) for a in v)
    if k in ("div", "pow", "maximum", "minimum"):
        return 1 + _local_expr(v[0], kind, strategy, where) + _local_expr(v[1], kind, strategy, where)
    if k in ("neg", "abs", "sqrt", "sign"):
        return 1 + _local_expr(v, kind, strategy, where)
    if k == "memory":
        if v not in strategy.get("memory", {}):
            raise StrategyError(f"{where}: no memory {v!r}")
        if strategy["memory"][v]["on"] != kind:
            raise StrategyError(f"{where}: memory {v!r} is kept per {strategy['memory'][v]['on']}, the rule is about a {kind}")
        return 1
    if k in ("slope", "pull"):
        return 1
    if k == "at":
        if kind != "connection":
            raise StrategyError(f"{where}: 'at' is about a connection")
        return 1 + _local_expr(v[1], "node", strategy, where)
    if k in ("sum_in", "sum_out", "max_in", "max_out"):
        if kind != "node":
            raise StrategyError(f"{where}: {k!r} is about a node")
        return 1 + _local_expr(v, "connection", strategy, where)
    return 1


def check_kernel(strategy, name, kern):
    """A kernel is one small rule for one kind of item ('connection' or 'node'): a list of actions (remember, change_weight,
    change_bias, change_plasticity, change_bias_plasticity) with no 'on' (the place it is applied supplies that),
    reading only local things. Returns its size: the number of parts in its expressions. It does not grow with the network."""
    kind = kern.get("item")
    if kind not in ("connection", "node") or "do" not in kern:
        raise StrategyError(f"kernel {name!r} needs 'item' (connection or node) and 'do'")
    ok = {"connection": {"change_weight", "change_plasticity"}, "node": {"change_bias", "change_bias_plasticity"}}[kind] | {"remember"}
    size = 0
    for a in kern["do"]:
        if not isinstance(a, dict) or len(a) != 1:
            raise StrategyError(f"kernel {name!r}: cannot read action {a!r}")
        (k, body), = a.items()
        if k not in ok:
            raise StrategyError(f"kernel {name!r}: a {kind} rule may not {k}")
        if k == "remember":
            if body.get("name") not in strategy.get("memory", {}) or "on" in body:
                raise StrategyError(f"kernel {name!r}: remember needs a declared memory and no 'on'")
            size += 1 + _local_expr(body["to"], kind, strategy, f"kernel {name!r}")
        else:
            if "on" in body:
                raise StrategyError(f"kernel {name!r}: {k} takes no 'on' inside a kernel")
            size += 1 + _local_expr(body["by"], kind, strategy, f"kernel {name!r}")
    return size


def kernel_size(strategy, name):
    return check_kernel(strategy, name, strategy["kernels"][name])


#: Version 0.5: the standard names, each an alias for the spelling of 0.4 (which stays valid). A key is renamed wherever it appears
#: in a rule, except directly under "memory", "rule_state", "params" and "kernels", whose keys are names the strategy's author chose.
KEY_ALIASES = {"rule_state": "memory", "set_rule_state": "remember", "hidden_activation": "hidden_squash", "loss": "error",
               "accuracy": "score", "learned": "mastered", "gradient": "slope", "ablation_effect": "dependence"}
VALUE_ALIASES = {"gradient": "slope", "abs_gradient": "abs_slope", "ablation_effect": "dependence", "ablation": "dependence"}
OWN_NAMES = {"memory", "rule_state", "params", "kernels"}


def normalise(x, own=False):
    """A copy of the strategy with the 0.5 names replaced by the 0.4 spellings the interpreter reads."""
    if isinstance(x, list):
        return [normalise(v) for v in x]
    if isinstance(x, str):
        return x if own else VALUE_ALIASES.get(x, x)
    if not isinstance(x, dict):
        return x
    out = {}
    for k, v in x.items():
        key = k if own else KEY_ALIASES.get(k, k)
        if isinstance(v, str) and k in ("param", "memory", "rule_state", "name", "item", "kernel", "on", "over", "by"):
            out[key] = v if k in ("param", "memory", "rule_state", "name", "kernel") else normalise(v)
        elif k in OWN_NAMES and isinstance(v, dict) and not own:
            out[key] = {name: normalise(body) for name, body in v.items()}
        else:
            out[key] = normalise(v)
    return out


def check(strategy):
    """Reject a strategy that is not well formed, without running it."""
    strategy = normalise(strategy)
    for key in ("name", "rules"):
        if key not in strategy:
            raise StrategyError(f"strategy needs {key!r}")
    for name, mem in strategy.get("memory", {}).items():
        if mem.get("on") not in ("node", "connection") or not set(mem) <= {"on", "init"}:
            raise StrategyError(f"memory {name!r} needs 'on' (node or connection) and may have 'init'")
    for name, kern in strategy.get("kernels", {}).items():
        check_kernel(strategy, name, kern)
    for part in ("setup", "rules"):
        for r in strategy.get(part, []):
            if not isinstance(r, dict) or set(r) != {"when", "do"}:
                raise StrategyError(f"a rule has exactly 'when' and 'do': {r!r}")
            _check_cond(r["when"])
            for a in (r["do"] if isinstance(r["do"], list) else [r["do"]]):
                _check_action(a)


def run(strategy, tasks, rep, seed, budget=None):
    """Teach one network with `strategy`. `tasks` is a list of Task objects."""
    return Run(strategy, tasks, rep, seed, budget or {"steps": 1000}).go()


def replay(result):
    """Rebuild the final network from the trace alone, using only the ten
    basic operations. Returns the network."""
    st = result["start"]
    if st.get("extended"):
        from growing_networks.work.language.extnet import ExtNetwork
        net = ExtNetwork(st["n_inputs"], st["n_outputs"], st["hidden_squash"], st["output_squash"])
    else:
        net = Network(st["n_inputs"], st["n_outputs"], st["hidden_squash"], st["output_squash"])
    for t in result["trace"]:
        op = t["op"]
        if op == "add_node":
            got = net.add_node(t["bias"])
            assert got == t["node"], "node ids differ on replay"
        elif op == "remove_node":
            net.remove_node(t["node"])
        elif op == "add_connection":
            net.add_connection(t["src"], t["dst"], t["weight"], delay=t.get("delay", 0), kind=t.get("kind", "add"))
        elif op == "remove_connection":
            net.remove_connection(t["src"], t["dst"], kind=t.get("kind", "add"))
        elif op == "change_weight":
            net.change_weight(t["src"], t["dst"], t["delta"], kind=t.get("kind", "add"))
        elif op == "change_bias":
            net.change_bias(t["node"], t["delta"])
        elif op == "change_weights":
            for a, b, d in zip(t["src"], t["dst"], t["delta"]):
                net.change_weight(a, b, d)
        elif op == "change_biases":
            for a, d in zip(t["node"], t["delta"]):
                net.change_bias(a, d)
        elif op == "set_activation":
            net.set_activation(t["node"], t["name"], gate=bool(t.get("gate")))
        elif op == "change_plasticity":
            if "node" in t:
                net.change_plasticity(t["delta"], node=t["node"])
            else:
                net.change_plasticity(t["delta"], src=t["src"], dst=t["dst"], kind=t.get("kind", "add"))
        # introduce_task / set_current do not touch the network
    return net


def load(path):
    return json.loads(Path(path).read_text())


def fingerprint(strategy):
    """A short fixed code for a strategy's exact content (sorted keys, no spaces).
    Put it in an experiment record next to the strategy's name so that the
    strategy a result used can be recognised, and the file checked, later."""
    import hashlib
    text = json.dumps(strategy, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(text.encode()).hexdigest()[:16]

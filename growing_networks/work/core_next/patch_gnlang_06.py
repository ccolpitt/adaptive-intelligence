"""Patch growing_networks/work/language/gnlang.py from language 0.5 to 0.6: stream tasks, cross-entropy (network "loss_function"),
the signed gate (set form {"gates": ...}, "kind": "gate" in the trace, set_activation with "gate": true). Run once from the repository root."""
from pathlib import Path

path = Path("growing_networks/work/language/gnlang.py")
s = path.read_text()


def sub(a, b):
    global s
    assert s.count(a) >= 1, a
    s = s.replace(a, b, 1)


sub('''class Layout:
    """How one or several tasks share one network (design section 7.5).''', '''class StreamTask:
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
    """How one or several tasks share one network (design section 7.5).''')
sub('''        wi = {t.key: rep.inputs(t).shape[1] for t in tasks}
        wo = {t.key: rep.targets(t).shape[1] for t in tasks}''', '''        wi = {t.key: (t.n_inputs if isinstance(t, StreamTask) else rep.inputs(t).shape[1]) for t in tasks}
        wo = {t.key: (t.n_outputs if isinstance(t, StreamTask) else rep.targets(t).shape[1]) for t in tasks}''')
sub('''    def score(self, net, task, silence=()):
        if self.kind == "single":''', '''    def score(self, net, task, silence=()):
        if isinstance(task, StreamTask):
            xs, ys, mask = task.stream
            out = net.run_stream(xs, silence=silence)
            ok = ((np.sign(out) == np.sign(ys)) | ~mask[:, :, None]).all(axis=(0, 2))
            return {"score": float(ok.mean()), "mastered": bool(ok.all()), "correct": int(ok.sum()), "questions": len(ok)}
        if self.kind == "single":''')
sub('''                           output_squash=rep.output_squash)
        self.start_spec''', '''                           output_squash=net_cfg.get("output_activation", rep.output_squash))
        self.loss = net_cfg.get("loss_function", "squared")       # 0.6: "squared" (half the squared difference) or "cross_entropy"
        self.start_spec''')
sub('''                e, w, b = self.net.error_and_slopes(self.layout.inputs(t), yt)
                self.tally(self.net, "fwd+bwd", yt)
                err, gw, gb = err + e, gw + w, gb + b''', '''                if isinstance(t, StreamTask):
                    e, w, b = self.net.stream_error_and_slopes(*t.stream, loss=self.loss)
                else:
                    e, w, b = self.net.error_and_slopes(self.layout.inputs(t), yt, loss=self.loss)
                    self.tally(self.net, "fwd+bwd", yt)
                gg = self.net.gate_slopes
                gate_total = gg if gate_total is None else gate_total + gg
                err, gw, gb = err + e, gw + w, gb + b''')
sub('''            err, gw, gb = 0.0, np.zeros_like(self.net.weight), np.zeros_like(self.net.bias)
            for i in idx:
                t = self.tasks[i]
                yt = self.layout.targets(self.net, t)''', '''            err, gw, gb = 0.0, np.zeros_like(self.net.weight), np.zeros_like(self.net.bias)
            gate_total = None
            for i in idx:
                t = self.tasks[i]
                yt = None if isinstance(t, StreamTask) else self.layout.targets(self.net, t)''')
sub('''            self._count(idx)
            self.cache[key] = (err, gw, gb, list(self.net.node_id))
        return self.cache[key]''', '''            self._count(idx)
            self.cache[key] = (err, gw, gb, list(self.net.node_id))
            self.cache[("gate",) + key] = gate_total if gate_total is not None else np.zeros_like(self.net.gate_weight)
        return self.cache[key]''')
sub('''            self.cache[key] = (err, gw, gb, list(self.net.node_id))
        if key not in self.cache:
            idx = self.refs(ref)''', '''            self.cache[key] = (err, gw, gb, list(self.net.node_id))
            self.cache[("gate",) + key] = sum(w * self.gate_slopes_of(r) for r, w in ref["mix"])
        if key not in self.cache:
            idx = self.refs(ref)''')
sub('''    def score_of(self, idx, silence=()):''', '''    def gate_slopes_of(self, ref):
        """The slope of the loss with respect to every gate weight, for the task(s) `ref` (0.6)."""
        self.measure(ref)
        return self.cache[("gate", "measure", json.dumps(ref))]

    def score_of(self, idx, silence=()):''')
sub('''            n.add_connection(kw["src"], kw["dst"], kw["weight"])
            self.born_conn[(kw["src"], kw["dst"])] = self.step''', '''            n.add_connection(kw["src"], kw["dst"], kw["weight"], kind=kw.get("kind", "add"))
            self.born_conn[self._ck(kw)] = self.step''')
sub('''            n.remove_connection(kw["src"], kw["dst"])
            self.born_conn.pop((kw["src"], kw["dst"]), None)
            for m in self.mem.values():
                m.pop((kw["src"], kw["dst"]), None)''', '''            n.remove_connection(kw["src"], kw["dst"], kind=kw.get("kind", "add"))
            self.born_conn.pop(self._ck(kw), None)
            for m in self.mem.values():
                m.pop(self._ck(kw), None)''')
sub('''            n.change_weight(kw["src"], kw["dst"], kw["delta"])
        elif op == "change_bias":
            n.change_bias(kw["node"], kw["delta"])
        elif op == "set_activation":                         # operation 11 (needs "extended": true in the strategy's network)
            n.set_activation(kw["node"], kw["name"])
        elif op == "change_plasticity":
            if "node" in kw:
                n.change_plasticity(kw["delta"], node=kw["node"])
            else:
                n.change_plasticity(kw["delta"], src=kw["src"], dst=kw["dst"])''', '''            n.change_weight(kw["src"], kw["dst"], kw["delta"], kind=kw.get("kind", "add"))
        elif op == "change_bias":
            n.change_bias(kw["node"], kw["delta"])
        elif op == "set_activation":                         # operation 11 (0.6: in every network; "gate": true sets the gate's function)
            n.set_activation(kw["node"], kw["name"], gate=bool(kw.get("gate")))
        elif op == "change_plasticity":
            if "node" in kw:
                n.change_plasticity(kw["delta"], node=kw["node"])
            else:
                n.change_plasticity(kw["delta"], src=kw["src"], dst=kw["dst"], kind=kw.get("kind", "add"))''')
sub('''    def add_aligned_node(self, spec):''', '''    @staticmethod
    def _kind(pair):
        return {"kind": "gate"} if isinstance(pair, GatePair) else {}

    @staticmethod
    def _ck(kw):
        """The key under which a connection's age and rule state are kept: a gate is told apart from an ordinary connection."""
        return GatePair((kw["src"], kw["dst"])) if kw.get("kind") == "gate" else (kw["src"], kw["dst"])

    def add_aligned_node(self, spec):''')
sub('''            for s, d in self.items(v["on"], "conn"):
                self.apply("add_connection", src=s, dst=d, weight=self.num(v["strength"], (s, d)))
        elif k == "remove_connection":
            for s, d in self.items(v["on"], "conn"):
                self.apply("remove_connection", src=s, dst=d)''', '''            for p in self.items(v["on"], "conn"):
                s, d = p
                self.apply("add_connection", src=s, dst=d, weight=self.num(v["strength"], p), **self._kind(p))
        elif k == "remove_connection":
            for p in self.items(v["on"], "conn"):
                self.apply("remove_connection", src=p[0], dst=p[1], **self._kind(p))''')
sub('''            for (s, d), x in zip(targets, deltas):
                self.apply("change_weight", src=s, dst=d, delta=x)''', '''            for p, x in zip(targets, deltas):
                self.apply("change_weight", src=p[0], dst=p[1], delta=x, **self._kind(p))''')
sub('''            for (s, d), x in zip(targets, deltas):
                self.apply("change_plasticity", src=s, dst=d, delta=x)''', '''            for p, x in zip(targets, deltas):
                self.apply("change_plasticity", src=p[0], dst=p[1], delta=x, **self._kind(p))''')
sub('''            for t in self.items(v["on"], "node"):
                self.apply("set_activation", node=t, name=v["to"])''', '''            for t in self.items(v["on"], "node"):
                self.apply("set_activation", node=t, name=v["to"], **({"gate": True} if v.get("gate") else {}))''')
sub('''        if spec == "existing":
            return [(s, d) for s, d, _, _ in n.connections()]''', '''        if isinstance(spec, dict) and "gates" in spec:               # 0.6: the gate connections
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
            return [(s, d) for s, d, _, _ in n.connections()]''')
sub('''        if spec == "existing" or (isinstance(spec, dict) and "pairs" in spec):
            return self.conn_base(spec)''', '''        if spec == "existing" or (isinstance(spec, dict) and ("pairs" in spec or "gates" in spec)):
            return self.conn_base(spec)''')
sub('''        is_conn = isinstance(item, tuple)
        if name in ("slope", "abs_slope"):
            _, gw, gb, ids = self.measure(task)
            if is_conn:''', '''        is_conn = isinstance(item, tuple)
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
            if is_conn:''')
sub('''    if not isinstance(x, dict) or not (({"of", "pairs", "outputs_of", "union"} | REGION_FORMS) & set(x)):
        _bad("set", x)''', '''    if isinstance(x, dict) and "gates" in x:
        g = x["gates"]
        if g != "existing":
            _check_set(g["pairs"]["from"]); _check_set(g["pairs"]["to"])
        return
    if not isinstance(x, dict) or not (({"of", "pairs", "outputs_of", "union"} | REGION_FORMS) & set(x)):
        _bad("set", x)''')
sub('''        if v["to"] not in ("tanh", "relu", "sigmoid", "identity"):
            _bad("activation function", v["to"])''', '''        if v["to"] not in (("tanh", "sigmoid", "hard_signed", "hard_unsigned") if v.get("gate") else ("tanh", "relu", "sigmoid", "identity")):
            _bad("activation function", v["to"])''')
sub('''        net.add_connection(t["src"], t["dst"], t["weight"])
        elif op == "remove_connection":
            net.remove_connection(t["src"], t["dst"])
        elif op == "change_weight":
            net.change_weight(t["src"], t["dst"], t["delta"])''', '''        net.add_connection(t["src"], t["dst"], t["weight"], kind=t.get("kind", "add"))
        elif op == "remove_connection":
            net.remove_connection(t["src"], t["dst"], kind=t.get("kind", "add"))
        elif op == "change_weight":
            net.change_weight(t["src"], t["dst"], t["delta"], kind=t.get("kind", "add"))''')
sub('''            net.set_activation(t["node"], t["name"])
        elif op == "change_plasticity":
            if "node" in t:
                net.change_plasticity(t["delta"], node=t["node"])
            else:
                net.change_plasticity(t["delta"], src=t["src"], dst=t["dst"])''', '''            net.set_activation(t["node"], t["name"], gate=bool(t.get("gate")))
        elif op == "change_plasticity":
            if "node" in t:
                net.change_plasticity(t["delta"], node=t["node"])
            else:
                net.change_plasticity(t["delta"], src=t["src"], dst=t["dst"], kind=t.get("kind", "add"))''')
path.write_text(s)
print("patched")

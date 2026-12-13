"""Builds cmb_direct.py from cmb.py: adds the optional DIRECT block (see SNet docstring below). Run once."""
from pathlib import Path

HERE = Path(__file__).resolve().parent
s = (HERE / "cmb.py").read_text()
i = s.index("class SNet:")
j = s.index("def stall_grow")
new = '''class SNet:
    """As cmb.SNet, plus an optional DIRECT block: D = N_IN + 1 permanent columns (the 5 question nodes themselves and
    a constant 1) that the shared answer neuron reads through the same signed gates as it reads hidden nodes.
    Columns 0..D-1 are direct, columns D.. are hidden nodes. D = 0 reproduces cmb.SNet exactly."""

    def __init__(self, rng, led, T, cap=10 ** 9, lr=0.05, lam=0.0, old_init=0.0, on_init=1.0, direct=False):
        self.rng, self.led, self.T, self.cap, self.lr = rng, led, T, cap, lr
        self.lam, self.old_init, self.on_init = lam, old_init, on_init
        self.D = N_IN + 1 if direct else 0
        self.H = 0
        self.Wi = np.zeros((N_IN, 0))
        self.bi = np.zeros(0)
        self.Wo = np.zeros(self.D)
        self.G = np.full((T, self.D), old_init)
        self.frozen = np.zeros(self.D, bool)       # per column
        self.frozen_rows = np.zeros(T, bool)
        self.n_tasks = 0
        self.born = []
        self.next_id = 0
        self.reset_adam()

    def params(self):
        return (N_IN + 1) * self.H + (self.D + self.H) * (1 + self.n_tasks)

    def reset_adam(self):
        self.m, self.v, self.t = {}, {}, 0

    def trainable(self, k):
        free = int((~self.frozen).sum())
        hid_free = int((~self.frozen[self.D:]).sum())
        return hid_free * (N_IN + 1) + free + k * (self.D + self.H)

    def eff(self, cols):
        g = np.tanh(self.G[list(cols)])
        return g * (np.abs(g) > 0.5)

    def feats(self):
        h = np.tanh(XS @ self.Wi + self.bi)
        if self.D:
            return np.concatenate([XS, np.ones((NQ, 1)), h], 1)
        return h

    def logits(self, cols, F=None, E=None):
        F = self.feats() if F is None else F
        E = self.eff(cols) if E is None else E
        return F @ (E * self.Wo[None, :]).T

    def fwd_cost(self, E):
        union = int((E[:, self.D:] != 0).any(0).sum())
        return NQ * N_IN * union + NQ * 2 * int((E != 0).sum())

    def mem(self, k):
        self.led.mem(self.params() + 2 * self.trainable(k))

    def add_node(self, Y, batch, cands=8):
        if self.H >= self.cap:
            return False
        A = self.rng.normal(0, 0.8, (N_IN, cands))
        hh = np.tanh(XS @ A)
        R = sigmoid(self.logits(batch)) - Y[:, batch]
        sc = np.abs(hh.T @ R).sum(1) / (np.linalg.norm(hh, axis=0) + 1e-9)
        a = A[:, int(np.argmax(sc))]
        self.led.compute += NQ * N_IN * cands + NQ * (N_IN * self.H) + NQ * len(batch) * 2 * (self.H + self.D)
        self.Wi = np.concatenate([self.Wi, a[:, None]], 1)
        self.bi = np.append(self.bi, 0.0)
        self.Wo = np.append(self.Wo, 0.0)
        col = np.full((self.T, 1), self.old_init)
        for t in batch:
            col[t, 0] = self.on_init + self.rng.normal(0, 0.2)
        self.G = np.concatenate([self.G, col], 1)
        self.frozen = np.append(self.frozen, False)
        self.born.append(self.next_id)
        self.next_id += 1
        self.H += 1
        self.reset_adam()
        self.mem(len(batch))
        return True

    def remove_nodes(self, idx):
        keep = np.ones(self.H, bool)
        keep[list(idx)] = False
        kc = np.concatenate([np.ones(self.D, bool), keep])
        self.Wi, self.bi = self.Wi[:, keep], self.bi[keep]
        self.Wo, self.G, self.frozen = self.Wo[kc], self.G[:, kc], self.frozen[kc]
        self.born = [b for b, k in zip(self.born, keep) if k]
        self.H = int(keep.sum())
        self.reset_adam()

    def correct(self, Y, cols):
        cols = list(cols)
        E = self.eff(cols)
        self.led.compute += self.fwd_cost(E)
        z = self.logits(cols, E=E)
        return ((z > 0) == (Y[:, cols] > 0.5)).sum(0)

    def step(self, Y, cols, rows_free=None):
        cols = list(cols)
        F = self.feats()
        D = self.D
        g = np.tanh(self.G[cols])
        E = g * (np.abs(g) > 0.5)
        z = F @ (E * self.Wo[None, :]).T
        y = Y[:, cols]
        p = sigmoid(z)
        right = ((z > 0) == (y > 0.5)).sum(0)
        dz = (p - y) / NQ
        dWo = np.einsum("qk,kj,qj->j", dz, E, F)
        dGg = np.einsum("qk,qj,j->kj", dz, F, self.Wo)
        if self.lam:
            dGg = dGg + self.lam * np.sign(g) / max(1, self.H + D)
        dG = dGg * (1 - g ** 2)
        h = F[:, D:]
        dh = (dz @ E[:, D:]) * self.Wo[None, D:]
        dpre = dh * (1 - h ** 2)
        free = ~self.frozen
        grads = {"Wi": (XS.T @ dpre) * free[None, D:], "bi": dpre.sum(0) * free[D:], "Wo": dWo * free}
        rf = np.ones(len(cols), bool) if rows_free is None else np.array([rows_free[c] for c in cols])
        grads["G"] = dG * rf[:, None]
        self.t += 1
        t, lr, b1, b2, eps = self.t, self.lr, 0.9, 0.999, 1e-8
        for name, gr in grads.items():
            m = self.m.get(name)
            if m is None:
                m = np.zeros_like(self.G if name == "G" else gr)
                v = np.zeros_like(m)
            else:
                v = self.v[name]
            if name == "G":
                m[cols] = b1 * m[cols] + (1 - b1) * gr
                v[cols] = b2 * v[cols] + (1 - b2) * gr * gr
                d = lr * (m[cols] / (1 - b1 ** t)) / (np.sqrt(v[cols] / (1 - b2 ** t)) + eps)
                self.G[cols] -= d * rf[:, None]
            else:
                m = b1 * m + (1 - b1) * gr
                v = b2 * v + (1 - b2) * gr * gr
                d = lr * (m / (1 - b1 ** t)) / (np.sqrt(v / (1 - b2 ** t)) + eps)
                if name == "Wi":
                    self.Wi -= d
                elif name == "bi":
                    self.bi -= d
                else:
                    self.Wo -= d
            self.m[name], self.v[name] = m, v
        fc = self.fwd_cost(E)
        union_free = int(((E[:, D:] != 0).any(0) & free[D:]).sum())
        self.led.compute += fc + 2 * (NQ * N_IN * union_free + NQ * 2 * int((E != 0).sum()))
        self.led.steps += 1
        self.mem(len(cols))
        return right

    def ablate(self, Y, cols):
        """ablation effect of switching off each HIDDEN node, per task; shape (H, k)."""
        cols = list(cols)
        F = self.feats()
        E = self.eff(cols)
        base = F @ (E * self.Wo[None, :]).T
        yb = Y[:, cols] > 0.5
        r0 = ((base > 0) == yb).sum(0)
        eff = np.zeros((self.H, len(cols)), int)
        for j in range(self.H):
            c = self.D + j
            z = base - np.outer(F[:, c], E[:, c] * self.Wo[c])
            eff[j] = r0 - ((z > 0) == yb).sum(0)
        self.led.compute += self.fwd_cost(E) + NQ * 2 * int((E != 0).sum())
        return eff


'''
s = s[:i] + new + s[j:]


def rep(a, b):
    global s
    assert a in s, a
    s = s.replace(a, b)


rep("    on = (np.abs(np.tanh(net.G[:upto])) > 0.5).any(0)\n", "    on = (np.abs(np.tanh(net.G[:upto, net.D:])) > 0.5).any(0)\n")
rep("""        if abs(np.tanh(net.G[new, j])) <= 0.5:
            continue
        old = net.G[new, j]
        net.G[new, j] = 0.0
        if net.correct(Y, [new])[0] < NQ:
            net.G[new, j] = old
""", """        c = net.D + j
        if abs(np.tanh(net.G[new, c])) <= 0.5:
            continue
        old = net.G[new, c]
        net.G[new, c] = 0.0
        if net.correct(Y, [new])[0] < NQ:
            net.G[new, c] = old
""")
rep("""    drop = [j for j in range(net.H) if freeze_nodes and not net.frozen[j] and not (np.abs(np.tanh(net.G[:new + 1, j])) > 0.5).any()]""",
    """    drop = [j for j in range(net.H) if freeze_nodes and not net.frozen[net.D + j]
            and not (np.abs(np.tanh(net.G[:new + 1, net.D + j])) > 0.5).any()]""")
rep('net = SNet(rng, led, n, cap=cap, lr=P.get("lr", 0.05), lam=P.get("lam", 0.0), old_init=P.get("old_init", 0.0))',
    'net = SNet(rng, led, n, cap=cap, lr=P.get("lr", 0.05), lam=P.get("lam", 0.0), old_init=P.get("old_init", 0.0),\n               direct=P.get("direct", False))')
rep("per_answer=float(np.mean(on.sum(1)) * (N_IN + 2)), net=net, Y=Y)",
    "per_answer=float((on[:, net.D:].sum(1) * (N_IN + 2) + on[:, :net.D].sum(1) * 2).mean()), net=net, Y=Y)")
rep("share_on=float(on.mean()) if net.H else 0.0,", "share_on=float(on[:, net.D:].mean()) if net.H else 0.0,")
rep("nodes_per_task=float(on.sum(1).mean())", "nodes_per_task=float(on[:, net.D:].sum(1).mean())")
rep("""        net.n_tasks = n
        net.add_node(Y, list(range(n)))""", """        net.n_tasks = n
        if net.D:
            net.G[:, :net.D] = 1.0 + rng.normal(0, 0.2, (n, net.D))
        net.add_node(Y, list(range(n)))""")
rep("""            net.n_tasks = i + 1
            if net.H == 0:""", """            net.n_tasks = i + 1
            if net.D:
                net.G[i, :net.D] = 1.0 + rng.normal(0, 0.2, net.D)
            if net.H == 0:""")
(HERE / "cmb_direct.py").write_text(s)
print("written")

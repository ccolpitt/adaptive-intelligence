"""Round six, `sparse`: one shared network whose neurons can be exactly silent, and a count of what firing costs.

Self-contained (numpy only). Task data comes from round four's `vlib.py` (imported, not changed).

THE SHARED NETWORK (one hidden layer, one shared answer neuron):
    pre[t, q, h] = x[q] . W1[:, h] + b1[h] (+ G[t, h]  when the instruction is a bias row)
    a            = act(pre)                        act: tanh or ReLU
    o            = a * gate_on[t, h]               gate_on = tanh(g[t, h]) if |tanh(g)| > thr else 0 (hard gate arms only)
    z[t, q]      = o[t, q, :] . v + c              ONE answer neuron, shared by every task
    loss         = mean over tasks and questions of softplus(-y z)   (cross-entropy on the answer's sign), Adam optimiser
The task is given as an instruction: a one-hot task number (inputs 0 except the chosen task's), which reaches the hidden neurons
as a learned row G[t] (a bias per neuron, the weights from the one-hot input) or as a learned gate row g[t].

FIRING: a neuron fires on a question when its output o is not zero (ReLU: o > 0; tanh: |o| > 0.05).
COMPUTE per question, two ledgers (multiplications):
    charged: only neurons that fire cost anything: each costs n_in (its incoming weights) + 1 (its outgoing weight)
             + 1 for a gate multiply + 1 for the instruction weight into it (G arms). This is the project's rule ("a neuron that
             does not fire costs nothing").
    honest : a ReLU neuron that is not gated off still has to compute its incoming sum to find out that it is silent, so it costs
             n_in (+1 instruction); only its outgoing weight (+ gate) is saved when silent. A neuron a hard gate switched off
             costs nothing. tanh neurons cost all.
Training compute = 3 x (the per-question cost of the rows trained on) per step (forward plus about twice that backward) plus the
cost of the accuracy checks (forward only, every `check` steps). Memory = stored numbers (parameters); the Adam optimiser keeps
two more per trainable number while training (reported separately).
"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "vectors"))
from vlib import structured_tasks, random_tables, truth_table_inputs  # noqa: E402

TH_FIRE = 0.05

ARMS = {
    # name: dict(act, bias_row (instruction as hidden bias), gate, lam (penalty on activity))
    "a_tanh": dict(act="tanh", G=True, gate=False, lam=0.0),
    "b_relu": dict(act="relu", G=True, gate=False, lam=0.0),
    "c_relu_pen": dict(act="relu", G=True, gate=False, lam=0.01),
    "d_gate": dict(act="tanh", G=False, gate=True, lam=0.0),
    "e_relu_gate_pen": dict(act="relu", G=False, gate=True, lam=0.01),
}


def make_tasks(kind, seed, n_tasks=32):
    rng = np.random.default_rng(10_000 + seed)
    if kind == "struct":
        Y, skill = structured_tasks(rng)
        return Y, skill
    Y = random_tables(6, n_tasks, rng)
    return Y, np.zeros(Y.shape[1], dtype=int)


class Adam:
    def __init__(self, params, lr):
        self.lr = lr
        self.m = {k: np.zeros_like(v) for k, v in params.items()}
        self.s = {k: np.zeros_like(v) for k, v in params.items()}
        self.t = 0

    def step(self, params, grads):
        self.t += 1
        b1, b2 = 0.9, 0.999
        for k in params:
            self.m[k] = b1 * self.m[k] + (1 - b1) * grads[k]
            self.s[k] = b2 * self.s[k] + (1 - b2) * grads[k] ** 2
            mh = self.m[k] / (1 - b1 ** self.t)
            sh = self.s[k] / (1 - b2 ** self.t)
            params[k] -= self.lr * mh / (np.sqrt(sh) + 1e-8)


def softplus(u):
    return np.logaddexp(0.0, u)


def sigm(u):
    return 0.5 * (1.0 + np.tanh(0.5 * u))


class Shared:
    def __init__(self, n_in, K, H, arm, seed, thr=0.1, lam=None, init_gate=1.0, lam_g=0.0):
        cfg = ARMS[arm]
        self.n_in, self.K, self.H = n_in, K, H
        self.act, self.useG, self.gate = cfg["act"], cfg["G"], cfg["gate"]
        self.lam = cfg["lam"] if lam is None else lam
        self.thr = thr
        self.lam_g = lam_g
        rng = np.random.default_rng(seed)
        self.rng = rng
        p = {"W1": rng.normal(0, 1.0 / np.sqrt(n_in), (n_in, H)),
             "b1": np.full(H, 0.1) if self.act == "relu" else np.zeros(H),
             "v": rng.normal(0, 0.3, H), "c": np.zeros(1)}
        if self.useG:
            p["G"] = rng.normal(0, 0.1, (K, H))
        if self.gate:
            p["g"] = init_gate + rng.normal(0, 0.3, (K, H))
        self.p = p
        self.x = truth_table_inputs(n_in)
        self.Q = self.x.shape[0]
        self.opt = None

    # --- forward -------------------------------------------------------------
    def forward(self, tasks=None, ablate=None):
        """Returns dict with a (T,Q,H) activations, o outputs after the gate, z answers (T,Q), gate values."""
        p = self.p
        tasks = np.arange(self.K) if tasks is None else np.asarray(tasks)
        pre = (self.x @ p["W1"] + p["b1"])[None, :, :]
        if self.useG:
            pre = pre + p["G"][tasks][:, None, :]
        pre = np.broadcast_to(pre, (len(tasks), self.Q, self.H))
        a = np.tanh(pre) if self.act == "tanh" else np.maximum(pre, 0.0)
        if self.gate:
            gt = np.tanh(p["g"][tasks])
            on = np.abs(gt) > self.thr
            gv = gt * on
            o = a * gv[:, None, :]
        else:
            gt, on, gv = None, None, None
            o = a
        if ablate is not None:
            o = o.copy()
            o[:, :, ablate] = 0.0
        z = o @ p["v"] + p["c"][0]
        return dict(pre=pre, a=a, o=o, z=z, gt=gt, on=on, gv=gv, tasks=tasks)

    def fires(self, f):
        o = f["o"]
        return (o > 0.0) if self.act == "relu" else (np.abs(o) > TH_FIRE)

    def cost_rows(self, f):
        """(charged, honest) multiplications summed over all (task, question) rows of the forward result f."""
        fire = self.fires(f)
        per_fire = self.n_in + 1 + (1 if self.gate else 0) + (1 if self.useG else 0)
        charged = float(fire.sum()) * per_fire
        T = fire.shape[0]
        if self.gate:
            computed = f["on"][:, None, :]                      # (T,1,H) neurons not gated off
        else:
            computed = np.ones((T, 1, self.H), dtype=bool)
        n_comp = np.broadcast_to(computed, fire.shape)
        if self.act == "relu":
            honest = float(n_comp.sum()) * (self.n_in + (1 if self.useG else 0)) + float((fire & n_comp).sum()) * (1 + (1 if self.gate else 0))
        else:
            honest = float(n_comp.sum()) * per_fire
        return charged, honest

    def accuracy_all(self, Y, f=None):
        f = f or self.forward()
        return ((f["z"] > 0) == (Y.T > 0)).mean(axis=1)      # per task

    # --- one training step over the chosen tasks -------------------------------
    def grad(self, Y, tasks, f, want_attr=False):
        p = self.p
        T, Q, H = f["a"].shape
        y = Y[:, tasks].T                                     # (T,Q)
        n = T * Q
        dz = -y * sigm(-y * f["z"]) / n
        loss = float(softplus(-y * f["z"]).mean())
        o = f["o"]
        dO = dz[:, :, None] * p["v"][None, None, :]
        gr = {"v": (dz[:, :, None] * o).sum((0, 1)), "c": np.array([dz.sum()])}
        pen = 0.0
        if self.lam > 0:
            ofull = f["a"] * f["gt"][:, None, :] if self.gate else f["a"]
            pen = self.lam * float(np.abs(ofull).sum(2).mean())
            dO = dO + (self.lam / n) * np.sign(ofull) if not self.gate else dO
        if self.gate:
            if self.lam > 0:
                ofull = f["a"] * f["gt"][:, None, :]
                dOg = dO + (self.lam / n) * np.sign(ofull)
            else:
                dOg = dO
            dgv = (dOg * f["a"]).sum(1)                       # (T,H), straight through the threshold
            if self.lam_g > 0:
                dgv = dgv + (self.lam_g / T) * np.sign(f["gt"])
                pen += self.lam_g * float(np.abs(f["gt"]).sum(1).mean())
            gg = np.zeros_like(p["g"])
            np.add.at(gg, tasks, dgv * (1.0 - f["gt"] ** 2))
            gr["g"] = gg
            da = dOg * f["gv"][:, None, :]
        else:
            da = dO
        dpre = da * ((1.0 - f["a"] ** 2) if self.act == "tanh" else (f["pre"] > 0))
        gr["W1"] = np.einsum("qi,tqh->ih", self.x, dpre)
        gr["b1"] = dpre.sum((0, 1))
        if self.useG:
            gG = np.zeros_like(p["G"])
            np.add.at(gG, tasks, dpre.sum(1))
            gr["G"] = gG
        attr = None
        if want_attr:
            attr = np.abs(o * dO).mean(1)                     # (T,H) mean over questions of |activation x gradient|
        return gr, loss + pen, attr

    def train(self, Y, max_steps=6000, lr=0.03, check=20, tasks=None, eta=0.05, record=False, stop_all=True, V=None):
        """Train on `tasks` (default all) until every one of them is right on every question. Returns dict."""
        tasks = np.arange(self.K) if tasks is None else np.asarray(tasks)
        if self.opt is None:
            self.opt = Adam(self.p, lr)
        ch = ho = 0.0
        steps = 0
        done = False
        if record and V is None:
            V = np.zeros((self.K, self.H))
        for step in range(1, max_steps + 1):
            f = self.forward(tasks)
            c, h = self.cost_rows(f)
            ch += 3 * c
            ho += 3 * h
            gr, loss, attr = self.grad(Y, tasks, f, want_attr=record)
            if record:
                V[tasks] = (1 - eta) * V[tasks] + eta * attr
            if step % check == 0:
                c2, h2 = self.cost_rows(f)       # accuracy check: another forward pass
                ch += c2
                ho += h2
                acc = ((f["z"] > 0) == (Y[:, tasks].T > 0)).mean(1)
                if (acc == 1.0).all():
                    steps = step
                    done = True
                    break
            self.opt.step(self.p, gr)
            steps = step
        f = self.forward()
        acc = self.accuracy_all(Y, f)
        return dict(done=done, steps=steps, charged=ch, honest=ho, kept=int((acc == 1.0).sum()), acc=acc, V=V)

    # --- measurements -----------------------------------------------------------
    def memory(self, live_only=False):
        n = sum(v.size for v in self.p.values())
        if live_only:
            f = self.forward()
            live = self.fires(f).any(axis=(0, 1))
            hl = int(live.sum())
            n = self.n_in * hl + hl + hl + 1 + ((self.K * hl) if self.useG else 0) + ((self.K * hl) if self.gate else 0)
        return n

    def firing_report(self, skill):
        f = self.forward()
        fire = self.fires(f)                                  # (K,Q,H)
        K, Q, H = fire.shape
        per_q = fire.mean(axis=(1, 2))                        # share firing, per task, averaged over questions
        union = fire.any(axis=1)                              # (K,H)
        core = fire.mean(axis=1) >= 0.25                      # fires on at least a quarter of the task's questions
        live = fire.any(axis=(0, 1))
        res = dict(share_per_question=float(per_q.mean()), share_union=float(union.mean()), share_core=float(core.mean()),
                   share_live_network=float(live.mean()), hidden=H)
        ch, ho = self.cost_rows(f)
        res["charged_per_question"] = ch / (K * Q)
        res["honest_per_question"] = ho / (K * Q)
        for name, S in (("union", union), ("core", core)):
            same, diff = [], []
            for i in range(K):
                for j in range(i + 1, K):
                    inter = float((S[i] & S[j]).sum())
                    un = float((S[i] | S[j]).sum())
                    jac = inter / un if un > 0 else np.nan
                    (same if skill[i] == skill[j] else diff).append(jac)
            res[f"overlap_{name}_same"] = float(np.nanmean(same)) if same else None
            res[f"overlap_{name}_diff"] = float(np.nanmean(diff)) if diff else None
        return res


# ---- separate networks: one small network per task ---------------------------------------------------------------------------
class Single:
    """One task, hidden layer H (tanh or relu) with a direct input-to-answer path. Counts compute with the same two ledgers."""
    def __init__(self, n_in, H, act, seed):
        rng = np.random.default_rng(seed)
        self.n_in, self.H, self.act = n_in, H, act
        self.p = {"W1": rng.normal(0, 1.0 / np.sqrt(n_in), (n_in, H)), "b1": np.full(H, 0.1) if act == "relu" else np.zeros(H),
                  "v": rng.normal(0, 0.3, H), "d": rng.normal(0, 0.1, n_in), "c": np.zeros(1)}
        self.x = truth_table_inputs(n_in)

    def fwd(self):
        p = self.p
        pre = self.x @ p["W1"] + p["b1"]
        a = np.tanh(pre) if self.act == "tanh" else np.maximum(pre, 0)
        z = a @ p["v"] + self.x @ p["d"] + p["c"][0]
        return pre, a, z

    def cost(self, a):
        fire = (a > 0) if self.act == "relu" else (np.abs(a) > TH_FIRE)
        charged = float(fire.sum()) * (self.n_in + 1) + a.shape[0] * self.n_in
        if self.act == "relu":
            honest = a.size * self.n_in + float(fire.sum()) + a.shape[0] * self.n_in
        else:
            honest = a.size * (self.n_in + 1) + a.shape[0] * self.n_in
        return charged, honest

    def train(self, y, max_steps=3000, lr=0.05, check=10):
        Q = self.x.shape[0]
        opt = Adam(self.p, lr)
        ch = ho = 0.0
        p = self.p
        for step in range(1, max_steps + 1):
            pre, a, z = self.fwd()
            c, h = self.cost(a)
            ch += 3 * c
            ho += 3 * h
            dz = -y * sigm(-y * z) / Q
            if step % check == 0:
                ch += c
                ho += h
                if ((z > 0) == (y > 0)).all():
                    return True, step, ch, ho
            da = dz[:, None] * p["v"][None, :]
            dpre = da * ((1 - a ** 2) if self.act == "tanh" else (pre > 0))
            gr = {"W1": self.x.T @ dpre, "b1": dpre.sum(0), "v": a.T @ dz, "d": self.x.T @ dz, "c": np.array([dz.sum()])}
            opt.step(p, gr)
        pre, a, z = self.fwd()
        return bool(((z > 0) == (y > 0)).all()), max_steps, ch, ho

    def n_params(self):
        return sum(v.size for v in self.p.values())


def separate(Y, n_in, seed, act, hmax=8, restarts=3, max_steps=3000):
    """Every task its own network: the smallest hidden size (0 up to hmax) that learns it within `restarts` tries; failed tries are
    charged. Returns totals and the per-question cost of the final networks."""
    K = Y.shape[1]
    out = dict(charged=0.0, honest=0.0, charged_final=0.0, honest_final=0.0, hidden=[], params=0, kept=0, q_charged=0.0, q_honest=0.0)
    for t in range(K):
        y = Y[:, t]
        ok = False
        for H in range(0, hmax + 1):
            for r in range(restarts):
                net = Single(n_in, H, act, seed * 1000 + t * 10 + r)
                ok, steps, ch, ho = net.train(y, max_steps=max_steps)
                out["charged"] += ch
                out["honest"] += ho
                if ok:
                    out["charged_final"] += ch
                    out["honest_final"] += ho
                    break
            if ok:
                break
        out["kept"] += int(ok)
        out["hidden"].append(net.H)
        out["params"] += net.n_params()
        _, a, _ = net.fwd()
        c, h = net.cost(a)
        out["q_charged"] += c / a.shape[0]
        out["q_honest"] += h / a.shape[0]
    out["q_charged"] /= K
    out["q_honest"] /= K
    return out


def shared_search(Y, skill, n_in, arm, seed, sizes=(8, 12, 16, 24, 32, 48), max_steps=6000, lr=0.03, lam=None, thr=0.1, lam_g=0.0):
    """Smallest size in `sizes` at which every task is right; failed sizes are charged to the totals. Returns (net, result)."""
    tot_c = tot_h = 0.0
    last = None
    for H in sizes:
        net = Shared(n_in, Y.shape[1], H, arm, seed * 7 + H, thr=thr, lam=lam, lam_g=lam_g)
        r = net.train(Y, max_steps=max_steps, lr=lr)
        tot_c += r["charged"]
        tot_h += r["honest"]
        last = (net, r, H)
        if r["kept"] == Y.shape[1]:
            break
    net, r, H = last
    r = dict(r)
    r["search_charged"], r["search_honest"] = tot_c, tot_h
    r["H"] = H
    return net, r

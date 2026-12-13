"""selfpaced, round eleven (20261213). PRIVATE numpy code, same network and same work ledger as chooser's ch_core.py
(read, not changed): one shared layer of tanh hidden neurons, a private answer group per task (reads every hidden neuron and the
task's own inputs), cross-entropy, Adam, every weight open. Work = multiply-adds: a forward pass of task t costs
c_t = q * (a*H + H*O + a*O); a training step on a task that is wrong costs 3 c_t, on one already right c_t; a test costs c_t
(a sampled test costs its share of questions).

Arms:  fixed_all  fixed easy-to-hard order, every earlier task is trained at every step (laid out)
       fixed_slip fixed order, practice (up to 2 tasks) only on tasks a test found wrong, tests of all old tasks every 10 steps
                  (round seven's recipe, growshared/scaling)
       sp         the self-paced learner (rules a to d + park) -- nothing outside decides order, test times or growth.
(chooser's learning-progress learner is imported from growing_networks/work/chooser/ch_run.py.)
"""
from __future__ import annotations
import sys
sys.dont_write_bytecode = True
sys.path.insert(0, "/local/home/cmcol/projects/adaptive-intelligence/growing_networks/work/chooser")
import numpy as np
import ch_core as CC  # noqa: E402

ORDER = CC.ORDER


def sigf(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -60, 60)))


def ladder_tasks(extras=()):
    """the 16 ladder tasks, plus optional extras: 'copy_one_more' (a second task with the same questions and answers as one_more),
    'random_equal' (the questions of equal with a fair coin flip as every answer: nothing to learn but the table)"""
    d = ladder_tasks0()
    D = CC.data()
    if "copy_one_more" in extras:
        d["copy_one_more"] = D["one_more"]
    if "random_equal" in extras:
        X, Y, m = D["equal"]
        d["random_equal"] = (X, np.where(np.random.default_rng(777).random(Y.shape) < 0.5, 1.0, -1.0), m)
    return d


def ladder_tasks0():
    D = CC.data()
    return {t: D[t] for t in ORDER}


class Net:
    """tasks: dict name -> (X, Y, active-input mask). Same init as ch_core.Net."""

    def __init__(self, tasks, H, seed, lr=0.02):
        self.rng = np.random.default_rng(seed)
        self.names = list(tasks)
        self.D = dict(tasks)
        self.nin = self.D[self.names[0]][0].shape[1]
        self.H = H; self.lr = lr
        r = self.rng
        self.W = r.normal(0, 0.5, (self.nin, H)); self.b = np.zeros(H)
        self.V = {t: r.normal(0, 0.1, (H, self.D[t][1].shape[1])) for t in self.names}
        self.U = {t: r.normal(0, 0.1, (self.nin, self.D[t][1].shape[1])) * self.D[t][2][:, None] for t in self.names}
        self.c0 = {t: np.zeros(self.D[t][1].shape[1]) for t in self.names}
        self.mask = {t: self.D[t][2][:, None].astype(float) for t in self.names}
        self.a = {t: int(self.D[t][2].sum()) for t in self.names}
        self.nq = {t: len(self.D[t][0]) for t in self.names}
        self.opt = {}
        self.work = 0.0; self.bias_work = 0.0     # bias_work: the bias connections that cost_fwd leaves out (for the connection-count ledger)
        self.last_dW = None

    def cost_fwd(self, t, frac=1.0):
        O = self.D[t][1].shape[1]
        return frac * self.nq[t] * (self.a[t] * self.H + self.H * O + self.a[t] * O)

    def charge(self, t, mult=1.0, frac=1.0):
        self.work += mult * self.cost_fwd(t, frac)
        self.bias_work += mult * frac * self.nq[t] * (self.H + self.D[t][1].shape[1])

    def forward(self, t, idx=None):
        X, Y, _ = self.D[t]
        if idx is not None:
            X, Y = X[idx], Y[idx]
        h = np.tanh(X @ self.W + self.b)
        out = h @ self.V[t] + X @ self.U[t] + self.c0[t]
        wrong = int((((out > 0) != (Y > 0)).any(1)).sum())
        loss = float(np.logaddexp(0, -Y * out).sum()) / len(X)
        return h, out, wrong, loss

    def test(self, t, frac=1.0):
        """full test (frac=1) or a random share of the questions; returns wrong count (of the questions asked), loss"""
        if frac >= 1.0:
            self.charge(t)
            _, _, w, l = self.forward(t)
            return w, l
        n = self.nq[t]; k = max(1, int(round(frac * n)))
        idx = self.rng.choice(n, k, replace=False)
        self.charge(t, 1.0, k / n)
        _, _, w, l = self.forward(t, idx)
        return w, l

    def _adam(self, key, p, g):
        m, v, c = self.opt.get(key, (np.zeros_like(p), np.zeros_like(p), 0))
        c += 1
        m = 0.9 * m + 0.1 * g; v = 0.999 * v + 0.001 * g * g
        self.opt[key] = (m, v, c)
        p -= self.lr * (m / (1 - 0.9 ** c)) / (np.sqrt(v / (1 - 0.999 ** c)) + 1e-8)

    def grads(self, t, h, out):
        X, Y, _ = self.D[t]
        d = -Y * sigf(-Y * out) / len(X)
        gV = h.T @ d; gU = (X.T @ d) * self.mask[t]; gc = d.sum(0)
        dh = (d @ self.V[t].T) * (1 - h * h)
        return gV, gU, gc, X.T @ dh, dh.sum(0)

    def train_set(self, ts, track=False):
        """One Adam step on the tasks ts together (shared layer gets the summed gradient). Charged: c per task whose forward pass
        finds it right (no update), 3c per task that is wrong. Returns {task: (wrong, loss)} from the forward pass before the update."""
        gW = 0; gb = 0; stats = {}
        if track:
            W0 = self.W.copy(); b0 = self.b.copy()
        any_wrong = False
        for t in ts:
            h, out, wrong, loss = self.forward(t)
            stats[t] = (wrong, loss)
            if wrong == 0:
                self.charge(t); continue
            self.charge(t, 3)
            gV, gU, gc, gw, gbb = self.grads(t, h, out)
            self._adam(("V", t), self.V[t], gV); self._adam(("U", t), self.U[t], gU); self._adam(("c", t), self.c0[t], gc)
            gW = gW + gw; gb = gb + gbb; any_wrong = True
        if any_wrong:
            self._adam("W", self.W, gW); self._adam("b", self.b, gb)
            if track:
                self.last_dW = np.abs(self.W - W0).sum(0) + np.abs(self.b - b0)
                self.work += self.nin * self.H          # computing the size of the change per hidden neuron
        elif track:
            self.last_dW = None
        return stats

    def add_neurons(self, k):
        r = self.rng
        self.W = np.hstack([self.W, r.normal(0, 0.5, (self.nin, k))]); self.b = np.append(self.b, np.zeros(k))
        for t in self.names:
            self.V[t] = np.vstack([self.V[t], np.zeros((k, self.V[t].shape[1]))])
        self.H += k
        self.opt = {key: v for key, v in self.opt.items() if not (key in ("W", "b") or (isinstance(key, tuple) and key[0] == "V"))}

    def n_params(self, names=None):
        names = names or self.names
        n = self.nin * self.H + self.H
        for t in names:
            O = self.D[t][1].shape[1]
            n += self.H * O + self.a[t] * O + O
        return n


# ----------------------------------------------------------------------------- laid-out arms
def run_fixed_all(tasks, seed, H, cap=6000):
    net = Net(tasks, H, seed); names = list(tasks); order = []; slips = 0
    was = {t: False for t in names}; steps = 0
    for i, t in enumerate(names):
        ts = names[:i + 1]
        while steps < cap:
            st = net.train_set(ts); steps += 1
            for u in ts:
                w = st[u][0] == 0
                if was[u] and not w:
                    slips += 1
                was[u] = w
                if w and u not in order:
                    order.append(u)
            if all(was[u] for u in ts):
                break
    ok = all(was[u] for u in names)
    return dict(arm="fixed_all", seed=seed, H0=H, H_end=net.H, solved=bool(ok), steps=steps, work=net.work, work_conn=net.work + net.bias_work, slips=slips, learned_order=order)


def run_fixed_slip(tasks, seed, H, cap=6000, test_every=10, n_old=2):
    net = Net(tasks, H, seed); names = list(tasks); order = []; slips = 0; steps = 0; tests = 0
    ok_all = True
    for i, t in enumerate(names):
        old = names[:i]
        wrong_old = {u: True for u in old[-n_old:]} if i else {}     # first lessons: the last two old tasks (growshared's first_lessons)
        was_old = {u: True for u in old}
        w0, _ = net.test(t)
        if w0 == 0:
            ok_old = True
            for u in old:
                w, _ = net.test(u); tests += 1
                if w > 0:
                    ok_old = False; was_old[u] = False; wrong_old[u] = True
            if ok_old:
                order.append(t); continue
        lessons = list(wrong_old)
        done = False; s = 0
        while steps < cap and not done:
            st = net.train_set([t] + lessons); steps += 1; s += 1
            if s % test_every == 0:
                cur_ok = st[t][0] == 0
                bad = []
                for u in old:
                    w, _ = net.test(u); tests += 1
                    if w > 0:
                        bad.append((w, u))
                        if was_old[u]:
                            slips += 1
                        was_old[u] = False
                    else:
                        was_old[u] = True
                if cur_ok and not bad:
                    done = True
                else:
                    lessons = [u for _, u in sorted(bad, reverse=True)[:n_old]]
        if done:
            order.append(t)
        else:
            ok_all = False; break
    return dict(arm="fixed_slip", seed=seed, H0=H, H_end=net.H, solved=bool(ok_all and len(order) == len(names)), steps=steps, work=net.work, work_conn=net.work + net.bias_work, slips=slips, learned_order=order)


# ----------------------------------------------------------------------------- the self-paced learner
DEFAULT = dict(
    lpw=4, eps=0.1,            # rule a: progress = mean of older 4 visit losses minus newer 4; 10% random open task
    tau0=25, tau_min=5, tau_max=50, adaptive=False,    # rule b: test period (steps)
    frac=1.0, topk=None,       # rule b: share of questions per test; only the k tasks with most drift
    grow=0, win=30, drop=0.05, hmax=160,   # rule d: 0 = never add; else add this many neurons when stuck
    park=True, park_n=3, park_drop=0.2,    # rule e: give up a task that stays stuck after growth
    costnorm=False,            # rule a variant: progress per unit of the task's step cost
)


def run_sp(tasks, seed, H, cfg=None, cap=30000, record_events=False):
    cf = dict(DEFAULT, **(cfg or {}))
    net = Net(tasks, H, seed); names = list(tasks)
    rng = np.random.default_rng(20_000 + seed)
    believed = {t: False for t in names}; ever = set(); order = []
    hist = {t: [] for t in names}; last = {t: np.inf for t in names}; visits = {t: 0 for t in names}
    parked = set(); drift = {t: 0.0 for t in names}
    slips = 0; slip_log = []; tau = cf["tau0"] if not cf["adaptive"] else cf["tau_min"]; next_test = tau
    n_tests = 0; growths = []; Sbuf = []; last_growth = 0; focus_cnt = {}; focus_loss0 = {}
    step = 0; lpw = cf["lpw"]; recent = []
    final_checks = 0
    task_work = {t: 0.0 for t in names}; test_work = 0.0

    def reopen(t):
        believed[t] = False
        if not cf.get("keephist"): hist[t] = []; last[t] = np.inf

    while step < cap:
        open_ = [t for t in names if not believed[t] and t not in parked]
        if not open_:
            # nothing open: a full test of every task not parked decides whether to stop (charged)
            final_checks += 1; bad = []
            for t in names:
                if t in parked:
                    continue
                w_before = net.work
                w, _ = net.test(t); n_tests += 1
                test_work += net.work - w_before; task_work[t] += net.work - w_before
                if w > 0:
                    bad.append(t)
            for t in bad:
                slips += 1; slip_log.append((step, t)); reopen(t)
            if not bad:
                break
            continue
        # rule a: choose
        if rng.random() < cf["eps"]:
            t = open_[rng.integers(len(open_))]
        else:
            sc = {}
            for u in open_:
                h = hist[u]
                sc[u] = np.inf if len(h) < 2 * lpw else float(np.mean(h[-2 * lpw:-lpw]) - np.mean(h[-lpw:]))
                if cf["costnorm"] and np.isfinite(sc[u]):
                    sc[u] = sc[u] / net.cost_fwd(u)
            mx = max(sc.values())
            if mx <= 0:
                t = open_[rng.integers(len(open_))]
            else:
                cand = [u for u in open_ if sc[u] == mx]
                t = cand[rng.integers(len(cand))]
        track = cf["topk"] is not None
        w_before = net.work
        st = net.train_set([t], track=track); step += 1
        task_work[t] += net.work - w_before
        w, l = st[t]
        visits[t] += 1; hist[t].append(l); last[t] = l
        if len(hist[t]) > 2 * lpw:
            hist[t] = hist[t][-2 * lpw:]
        recent.append(t); recent = recent[-cf["win"]:]
        newly = False
        if w == 0:
            believed[t] = True; newly = True
            if t not in ever:
                ever.add(t); order.append(t)
        if track and net.last_dW is not None:
            for u in names:
                if believed[u] and u != t:
                    drift[u] += float(np.abs(net.V[u]).sum(1) @ net.last_dW)
            net.work += net.H * sum(believed.values())
        # rule d: stuck -> add neurons (global signal: the summed last loss of the open tasks has not fallen by `drop` in `win` steps)
        if cf["grow"]:
            S = sum(last[u] for u in names if not believed[u] and u not in parked and np.isfinite(last[u]))
            allseen = all(np.isfinite(last[u]) for u in names if not believed[u] and u not in parked)
            Sbuf.append(S if allseen else np.nan); Sbuf = Sbuf[-cf["win"] - 1:]
            if allseen and len(Sbuf) > cf["win"] and step - last_growth >= cf["win"] and not np.isnan(Sbuf[0]) and Sbuf[0] > 0 \
                    and S > (1 - cf["drop"]) * Sbuf[0] and net.H < cf["hmax"]:
                foc = max(set(recent), key=recent.count)
                net.add_neurons(cf["grow"]); last_growth = step; Sbuf = []
                growths.append(dict(step=step, focus=foc, H=net.H, loss=last[foc], work=net.work))
                focus_cnt[foc] = focus_cnt.get(foc, 0) + 1
                focus_loss0.setdefault(foc, last[foc])
                if cf["park"] and focus_cnt[foc] >= cf["park_n"] and last[foc] > (1 - cf["park_drop"]) * focus_loss0[foc]:
                    parked.add(foc)
                    growths[-1]["parked"] = foc
        # rule b: tests of tasks believed right
        if cf["adaptive"] and newly:
            tau = cf["tau_min"]; next_test = min(next_test, step + cf["tau_min"])
        if step >= next_test:
            cand = [u for u in names if believed[u] and u not in parked]
            if cf["topk"] is not None and len(cand) > cf["topk"]:
                cand = sorted(cand, key=lambda u: -drift[u])[:cf["topk"]]
            bad = []
            for u in cand:
                w_before = net.work
                w2, _ = net.test(u, cf["frac"]); n_tests += 1; drift[u] = 0.0
                test_work += net.work - w_before; task_work[u] += net.work - w_before
                if w2 > 0:
                    bad.append(u)
            for u in bad:
                slips += 1; slip_log.append((step, u)); reopen(u)
            if cf["adaptive"]:
                tau = cf["tau_min"] if bad else min(2 * tau, cf["tau_max"])
            else:
                tau = cf["tau0"]
            next_test = step + tau
    ok = all(believed[t] for t in names if t not in parked) and not any(believed[t] is False and t not in parked for t in names)
    # ground truth at the end (not charged: reporting only)
    truth = {t: net.forward(t)[2] == 0 for t in names}
    return dict(arm="sp", seed=seed, H0=H, H_end=net.H, solved=bool(all(truth[t] for t in names if t not in parked) and step < cap),
                all_right=bool(all(truth.values())), wrong_at_end=[t for t in names if not truth[t] and t not in parked],
                parked=sorted(parked), steps=step, work=net.work, work_conn=net.work + net.bias_work, slips=slips, slip_log=slip_log[:40], learned_order=order,
                n_tests=n_tests, test_work=test_work, task_work=task_work, growths=growths[:30], n_growths=len(growths), visits=visits, final_checks=final_checks,
                params=net.n_params([t for t in names if t not in parked]),
                answer_conn={t: net.a[t] * net.H + net.H + net.H * net.D[t][1].shape[1] + net.D[t][1].shape[1] + net.a[t] * net.D[t][1].shape[1] for t in names})

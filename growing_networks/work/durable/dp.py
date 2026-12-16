"""durable, round twelve (20261216). The self-paced learner of round eleven (growing_networks/work/selfpaced/sp.py, imported, not
changed) with rules for showing already-learned tasks again, and counters for exposures.

An EXPOSURE = one showing of one question, with its right answer, in a training step that changes the network. One training step on a
task shows every question of the task once (the whole task is one batch), so a step on a task of q questions is q exposures, and
'showings of each question' = number of changing steps. A step on a task already right changes nothing (round eleven's rule) and is
not an exposure; a REHEARSAL step is a step that changes the network even though the task is right (it is an exposure).

Practice rules (the five arms of the brief; 'a' is round eleven's learner exactly):
  a      practise only a task a test found wrong (a slip)
  b<R>   as a, and every learned task is also shown again once (one rehearsal step) every R steps
  c<R>   as b, but the interval of a task starts at R and doubles each time the rehearsal finds the task still right; a slip resets it to R
  d<k>   as a, and a task is counted as learned only after k more rehearsal steps taken straight after it first reaches 'every question right'
  e      no tests, no practice: a task is trained until its own training pass is right, then left alone (the control)
"""
from __future__ import annotations
import sys, copy
sys.dont_write_bytecode = True
sys.path.insert(0, "/local/home/cmcol/projects/adaptive-intelligence/growing_networks/work/selfpaced")
sys.path.insert(0, "/local/home/cmcol/projects/adaptive-intelligence/growing_networks/work/chooser")
sys.path.insert(0, "/local/home/cmcol/projects/adaptive-intelligence/growing_networks/work/taskbank")
import numpy as np
import sp

BASE = dict(sp.DEFAULT, grow=0, park=True)


def parse_arm(arm):
    """'a' 'e' 'b100' 'c25' 'd30' -> (kind, number)"""
    return arm[0], (int(arm[1:]) if len(arm) > 1 else 0)


class Net(sp.Net):
    def __init__(self, tasks, H, seed, lr=0.02, w_scale=0.5):
        super().__init__(tasks, H, seed, lr)
        if w_scale != 0.5:
            self.W = self.W * (w_scale / 0.5)
        self.expo = {t: 0 for t in self.names}        # question showings in changing steps
        self.upd = {t: 0 for t in self.names}         # changing steps (showings of each question)
        self.reh = {t: 0 for t in self.names}         # of which rehearsal steps

    def train_set(self, ts, track=False, force=False):
        """as sp.Net.train_set, but with force=True the step changes the network even if the task is right (charged as wrong)."""
        gW = 0; gb = 0; stats = {}
        for t in ts:
            h, out, wrong, loss = self.forward(t)
            stats[t] = (wrong, loss)
            if wrong == 0 and not force:
                self.charge(t); continue
            self.charge(t, 3)
            gV, gU, gc, gw, gbb = self.grads(t, h, out)
            self._adam(("V", t), self.V[t], gV); self._adam(("U", t), self.U[t], gU); self._adam(("c", t), self.c0[t], gc)
            gW = gW + gw; gb = gb + gbb
            self.expo[t] += self.nq[t]; self.upd[t] += 1
            if wrong == 0:
                self.reh[t] += 1
            any_ = True
        if not np.isscalar(gW):
            self._adam("W", self.W, gW); self._adam("b", self.b, gb)
        return stats

    def truth(self, t):
        """uncharged ground truth for reporting: (questions wrong, share right)"""
        w = self.forward(t)[2]
        return w, 1.0 - w / self.nq[t]


class Learner:
    """one network, taught in phases. learn(active, arm, cfg) runs rules a to e of the self-paced learner on the tasks in `active`."""

    def __init__(self, tasks, H, seed, cfg=None, lr=0.02, w_scale=0.5):
        self.cfg = dict(BASE, **(cfg or {}))
        self.net = Net(tasks, H, seed, lr, w_scale)
        self.rng = np.random.default_rng(20_000 + seed)
        self.step = 0
        self.first_expo = {}        # task -> showings of each question (changing steps) before it first had every question right
        self.first_work = {}
        self.slips = 0              # slips found by the learner's own tests or rehearsals
        self.true_slips = 0         # slips seen by an uncharged monitor every 25 steps (reporting only; the learner does not see it)
        self.order = []
        self.n_growths = 0
        self.test_work = 0.0

    def learn(self, active, arm="a", cfg=None, cap=30000, monitor=True):
        cf = dict(self.cfg, **(cfg or {})); net = self.net; rng = self.rng
        kind, num = parse_arm(arm)
        names = list(active)
        believed = {t: False for t in names}
        hist = {t: [] for t in names}; last = {t: np.inf for t in names}
        parked = set(); lpw = cf["lpw"]
        seen_right = {t: False for t in names}     # monitor: was right at the previous monitor check
        interval = {t: num for t in names}; last_shown = {t: 0 for t in names}
        over = {t: 0 for t in names}               # arm d: extra steps still owed
        tau = cf["tau0"]; next_test = self.step + tau; next_mon = self.step + 25
        Sbuf = []; last_growth = self.step; focus_cnt = {}; focus_loss0 = {}; recent = []
        start = self.step; capped = False
        wprev = {t: net.truth(t)[0] == 0 for t in names} if False else None

        def reopen(t):
            believed[t] = False; hist[t] = []; last[t] = np.inf; over[t] = 0
            interval[t] = num

        while self.step - start < cap:
            open_ = [t for t in names if not believed[t] and t not in parked]
            if not open_:
                if kind == "e":
                    break
                bad = []
                for t in names:
                    if t in parked:
                        continue
                    wb = net.work
                    w, _ = net.test(t); self.test_work += net.work - wb
                    if w > 0:
                        bad.append(t)
                for t in bad:
                    self.slips += 1; reopen(t)
                if not bad:
                    break
                continue
            # rule a: choose the next task
            if rng.random() < cf["eps"]:
                t = open_[rng.integers(len(open_))]
            else:
                sc = {}
                for u in open_:
                    h = hist[u]
                    sc[u] = np.inf if len(h) < 2 * lpw else float(np.mean(h[-2 * lpw:-lpw]) - np.mean(h[-lpw:]))
                mx = max(sc.values())
                if mx <= 0:
                    t = open_[rng.integers(len(open_))]
                else:
                    cand = [u for u in open_ if sc[u] == mx]
                    t = cand[rng.integers(len(cand))]
            st = net.train_set([t]); self.step += 1
            w, l = st[t]
            hist[t].append(l); last[t] = l
            if len(hist[t]) > 2 * lpw:
                hist[t] = hist[t][-2 * lpw:]
            recent.append(t); recent = recent[-cf["win"]:]
            if w == 0:
                if t not in self.first_expo:
                    self.first_expo[t] = net.upd[t]; self.first_work[t] = net.work; self.order.append(t)
                if kind == "d" and num > 0:
                    # arm d: k extra steps that change the network, straight after the task first reaches every question right
                    for _ in range(num):
                        net.train_set([t], force=True); self.step += 1
                believed[t] = True; last_shown[t] = self.step
            # rule d: add neurons when stuck
            if cf["grow"] or cf.get("selfgrow"):
                if cf.get("selfwin"):
                    # self-measured stall (no fixed window): every open task has had 2*lpw visits since it was opened or since the last
                    # addition, and none has had its loss fall by `drop` (share of the older half's mean) from the older to the newer half
                    op = [u for u in names if not believed[u] and u not in parked]
                    stalled = bool(op) and all(len(hist[u]) >= 2 * lpw and np.mean(hist[u][-lpw:]) > (1 - cf["drop"]) * np.mean(hist[u][-2 * lpw:-lpw]) for u in op)
                    fire = bool(stalled and net.H < cf["hmax"])
                    foc = max(op, key=lambda u: last[u]) if fire else None
                else:
                    S = sum(last[u] for u in names if not believed[u] and u not in parked and np.isfinite(last[u]))
                    allseen = all(np.isfinite(last[u]) for u in names if not believed[u] and u not in parked)
                    Sbuf.append(S if allseen else np.nan); Sbuf = Sbuf[-cf["win"] - 1:]
                    fire = bool(allseen and len(Sbuf) > cf["win"] and self.step - last_growth >= cf["win"] and not np.isnan(Sbuf[0]) and Sbuf[0] > 0
                                and S > (1 - cf["drop"]) * Sbuf[0] and net.H < cf["hmax"])
                    foc = max(set(recent), key=recent.count) if fire else None
                if fire:
                    k = max(1, len([u for u in names if not believed[u] and u not in parked])) if cf.get("selfgrow") else cf["grow"]
                    net.add_neurons(k); last_growth = self.step; Sbuf = []; self.n_growths += 1
                    if cf.get("selfwin"):
                        for u in names:
                            if not believed[u]:
                                hist[u] = []
                    focus_cnt[foc] = focus_cnt.get(foc, 0) + 1
                    focus_loss0.setdefault(foc, last[foc])
                    if cf["park"] and focus_cnt[foc] >= cf["park_n"] and last[foc] > (1 - cf["park_drop"]) * focus_loss0[foc]:
                        parked.add(foc)
            # rule b: tests of tasks believed right (not in arm e)
            if kind != "e" and self.step >= next_test:
                cand = [u for u in names if believed[u] and u not in parked]
                bad = []
                for u in cand:
                    wb = net.work
                    w2, _ = net.test(u, cf["frac"]); self.test_work += net.work - wb
                    if w2 > 0:
                        bad.append(u)
                for u in bad:
                    self.slips += 1; reopen(u)
                next_test = self.step + tau
            # arms b and c: rehearsal steps for learned tasks whose interval has run out
            if kind in "bc" and num > 0:
                for u in names:
                    if believed[u] and u not in parked and self.step - last_shown[u] >= interval[u]:
                        st2 = net.train_set([u], force=True); self.step += 1; last_shown[u] = self.step
                        if st2[u][0] > 0:
                            self.slips += 1; reopen(u)
                        elif kind == "c":
                            interval[u] *= 2
            # uncharged monitor of the true state (reporting only)
            if monitor and self.step >= next_mon:
                next_mon = self.step + 25
                for u in names:
                    r = net.truth(u)[0] == 0
                    if seen_right[u] and not r:
                        self.true_slips += 1
                    seen_right[u] = r
        else:
            capped = True
        return dict(capped=capped, parked=sorted(parked))

    def state(self, names):
        return {t: self.net.truth(t) for t in names}


def relearn_alone(net0, t, cap=3000):
    """teach task t alone, from a copy of the network, until every question is right. Returns showings of each question (changing steps)."""
    net = copy.deepcopy(net0)
    n = 0
    while n < cap:
        st = net.train_set([t])
        if st[t][0] == 0:
            return n, net.work - net0.work
        n += 1
    return None, net.work - net0.work


def bank_tasks(names, pad=None):
    import bank
    arr = {n: bank.arrays(n) for n in names}
    w = pad or max(X.shape[1] for X, _ in arr.values())
    out = {}
    for n, (X, Y) in arr.items():
        Xp = np.zeros((len(X), w)); Xp[:, :X.shape[1]] = X
        m = np.zeros(w); m[:X.shape[1]] = 1.0
        out[n] = (Xp, Y.astype(float), m)
    return out


C24 = "and n_compare n_add c_all_ops B1 f_equal P1 and3 add3 add3_check minus_one mid4 push_speed grid_lit beep_count4 rem3 stones_move2 copy n_max n_mul c_plus_minus B2 f_less count2".split()


def full_run(tasks, seed, H, arm, cfg=None, lr=0.02, cap=30000, w_scale=0.5):
    """all tasks, one phase: slips, exposures, compute."""
    L = Learner(tasks, H, seed, cfg, lr, w_scale)
    r = L.learn(list(tasks), arm, cap=cap)
    names = list(tasks)
    stt = L.state(names)
    net = L.net
    return dict(arm=arm, seed=seed, H0=H, H_end=net.H, steps=L.step, work=net.work, slips=L.slips, true_slips=L.true_slips,
                solved=bool(all(stt[t][0] == 0 for t in names if t not in r["parked"]) and not r["capped"]),
                n_right=sum(stt[t][0] == 0 for t in names), share_right=float(np.mean([stt[t][1] for t in names])),
                expo=sum(net.expo.values()), upd=sum(net.upd.values()), reh=sum(net.reh.values()), test_work=L.test_work,
                first_expo=L.first_expo, parked=r["parked"], n_growths=L.n_growths, order=L.order, capped=r["capped"])


def two_phase(tasks, seed, H, arm, n1, cfg=None, lr=0.02, w_scale=0.5, relearn=True, arm2="e"):
    """Phase 1: the first n1 tasks, taught with `arm`. Phase 2: the rest, taught with arm e (no tests, no practice on phase 1 tasks).
    Then durability D, relearning saving R of the phase 1 tasks."""
    names = list(tasks); A = names[:n1]; B = names[n1:]
    L = Learner(tasks, H, seed, cfg, lr, w_scale)
    r1 = L.learn(A, arm)
    net = L.net
    w1 = net.work; e1 = sum(net.expo.values()); ts1 = L.true_slips
    right1 = {t: net.truth(t)[1] for t in A}
    E = {t: L.first_expo.get(t) for t in A}
    r2 = L.learn(B, arm2)
    after = {t: net.truth(t) for t in A}
    out = dict(arm=arm, seed=seed, H0=H, H_end=net.H, work1=w1, work2=net.work - w1, expo1=e1, expo2=sum(net.expo.values()) - e1,
               reh1=sum(net.reh[t] for t in A), slips1=L.slips, true_slips1=ts1, phase1_ok=all(right1[t] == 1.0 for t in A if t not in r1["parked"]),
               phase2_ok=all(net.truth(t)[0] == 0 for t in B if t not in r2["parked"]),
               D_share=float(np.mean([after[t][1] for t in A])), D_tasks=float(np.mean([after[t][0] == 0 for t in A])),
               first_expo=E, right_after={t: after[t][1] for t in A})
    if relearn:
        again = {}; cost = {}
        for t in A:
            n, wk = relearn_alone(net, t); again[t] = n; cost[t] = wk
        out["again"] = again; out["again_work"] = cost
        R = [1 - again[t] / E[t] for t in A if E[t] and again[t] is not None]
        out["R_mean"] = float(np.mean(R)) if R else None
        forgot = [t for t in A if after[t][0] > 0 and E[t]]
        out["R_forgot"] = float(np.mean([1 - again[t] / E[t] for t in forgot if again[t] is not None])) if forgot else None
        out["n_forgot"] = len(forgot)
    return out

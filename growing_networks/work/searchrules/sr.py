"""searchrules, round thirteen (20261216). A learner whose rules are DATA (a genome, a dict), so a search can swap each part.
Built from durable/dp.py (read, not changed; copied here and extended). The network, the work ledger and the exposure counters are
those of selfpaced/sp.py and durable/dp.py (imported).

GENOME (every key is a swappable rule part):
  choose   how the next open task is chosen: 'progress' (largest fall of loss over the last 2*lpw visits, round eleven), 'random', 'easiest'
           (smallest last loss: simple first). 'hardest' is NOT in the space: teaching the complex task first is excluded by the owner (conviction 5).
  lpw, eps window of the progress rule; share of random choices
  reps     training steps in a row on the chosen task at each visit (stops early when the task is right)
  tau0, adaptive, tau_min, tau_max   test period; if adaptive, after a test finds a slip the period drops to tau_min, and each clean test multiplies it by 1.5 up to tau_max
  rkind    'none' | 'b' (rehearse each learned task every rint steps) | 'c' (interval starts at rint, doubles while the task stays right, resets on a slip)
  rint     interval; dextra: extra changing steps right after a task first has every question right
  gmode    'fixed' (add gfixed neurons when stuck; 0 = never add) | 'open' (add round(growmult * number of open tasks))
  win, drop  stuck = summed last loss of open tasks fell by less than `drop` in `win` steps
  H0, lr, w_scale   starting neurons, Adam step size, initial spread of hidden weights
Not in the space (outside the search, fixed): the stop rule (stop only when a full test of every task finds all right), give-up (never fires on true tasks),
the curvature method of finding Q5 (needs a different network; not searched this round).
"""
from __future__ import annotations
import sys
sys.dont_write_bytecode = True
sys.path.insert(0, "/local/home/cmcol/projects/adaptive-intelligence/growing_networks/work/durable")
import numpy as np
import dp, sp
from dp import Net, bank_tasks, C24

GRID = dict(
    choose=['progress', 'random', 'easiest'], eps=[0.0, 0.05, 0.1, 0.2, 0.4], lpw=[2, 3, 4, 6, 8], reps=[1, 2, 3, 5],
    tau0=[6, 12, 25, 50, 100], adaptive=[0, 1], tau_min=[3, 6, 12], tau_max=[25, 50, 100],
    rkind=['none', 'b', 'c'], rint=[10, 25, 50, 100, 200], dextra=[0, 3, 10, 30],
    gmode=['fixed', 'open'], gfixed=[0, 2, 4, 8, 16], growmult=[0.5, 1.0, 2.0], win=[10, 15, 30, 45, 60], drop=[0.025, 0.05, 0.1],
    H0=[8, 16, 32], lr=[0.01, 0.02, 0.03, 0.05, 0.08], w_scale=[0.25, 0.5, 1.0])

# round eleven's learner (arm a, add 4 when stuck): the baseline of the previous rounds
ROUND11 = dict(choose='progress', eps=0.1, lpw=4, reps=1, tau0=25, adaptive=0, tau_min=6, tau_max=50, rkind='none', rint=25, dextra=0,
               gmode='fixed', gfixed=4, growmult=1.0, win=30, drop=0.05, H0=8, lr=0.02, w_scale=0.5)
# today's best hand-written rule: round twelve's findings put together (spaced rehearsal c25, test every 12 steps, add as many neurons as open tasks)
HAND = dict(ROUND11, rkind='c', rint=25, tau0=12, gmode='open', growmult=1.0)


class Learner:
    def __init__(self, tasks, g, seed):
        self.g = g
        self.net = Net(tasks, g['H0'], seed, g['lr'], g['w_scale'])
        self.rng = np.random.default_rng(20_000 + seed)
        self.step = 0; self.first_expo = {}; self.slips = 0; self.n_growths = 0; self.test_work = 0.0

    def learn(self, active, cap=8000):
        g = self.g; net = self.net; rng = self.rng
        names = list(active)
        believed = {t: False for t in names}; hist = {t: [] for t in names}; last = {t: np.inf for t in names}
        lpw = g['lpw']
        interval = {t: g['rint'] for t in names}; last_shown = {t: 0 for t in names}
        tau = g['tau0']; next_test = self.step + tau
        Sbuf = []; last_growth = self.step; start = self.step; capped = False

        def reopen(t):
            believed[t] = False; hist[t] = []; last[t] = np.inf; interval[t] = g['rint']

        while self.step - start < cap:
            open_ = [t for t in names if not believed[t]]
            if not open_:
                bad = []
                for t in names:
                    wb = net.work; w, _ = net.test(t); self.test_work += net.work - wb
                    if w > 0: bad.append(t)
                for t in bad:
                    self.slips += 1; reopen(t)
                if not bad: break
                continue
            ch = g['choose']
            if rng.random() < g['eps'] or ch == 'random':
                t = open_[rng.integers(len(open_))]
            elif ch == 'easiest':
                unseen = [u for u in open_ if not np.isfinite(last[u])]
                t = unseen[0] if unseen else min(open_, key=lambda u: last[u])
            else:
                sc = {}
                for u in open_:
                    h = hist[u]
                    sc[u] = np.inf if len(h) < 2 * lpw else float(np.mean(h[-2 * lpw:-lpw]) - np.mean(h[-lpw:]))
                mx = max(sc.values())
                if mx <= 0: t = open_[rng.integers(len(open_))]
                else:
                    cand = [u for u in open_ if sc[u] == mx]; t = cand[rng.integers(len(cand))]
            for _ in range(g['reps']):
                st = net.train_set([t]); self.step += 1
                w, l = st[t]
                if w == 0: break
            hist[t].append(l); last[t] = l
            if len(hist[t]) > 2 * lpw: hist[t] = hist[t][-2 * lpw:]
            if w == 0:
                if t not in self.first_expo: self.first_expo[t] = net.upd[t]
                for _ in range(g['dextra']):
                    net.train_set([t], force=True); self.step += 1
                believed[t] = True; last_shown[t] = self.step
            if g['gmode'] == 'open' or g['gfixed'] > 0:
                op = [u for u in names if not believed[u]]
                S = sum(last[u] for u in op if np.isfinite(last[u])); allseen = all(np.isfinite(last[u]) for u in op)
                Sbuf.append(S if allseen else np.nan); Sbuf = Sbuf[-g['win'] - 1:]
                if (allseen and len(Sbuf) > g['win'] and self.step - last_growth >= g['win'] and not np.isnan(Sbuf[0]) and Sbuf[0] > 0
                        and S > (1 - g['drop']) * Sbuf[0] and net.H < g.get('hmax', 160)):
                    k = max(1, int(round(g['growmult'] * len(op)))) if g['gmode'] == 'open' else g['gfixed']
                    net.add_neurons(k); last_growth = self.step; Sbuf = []; self.n_growths += 1
            if self.step >= next_test:
                bad = []
                for u in [u for u in names if believed[u]]:
                    wb = net.work; w2, _ = net.test(u); self.test_work += net.work - wb
                    if w2 > 0: bad.append(u)
                for u in bad:
                    self.slips += 1; reopen(u)
                if g['adaptive']:
                    tau = g['tau_min'] if bad else min(g['tau_max'], max(tau, g['tau_min']) * 1.5)
                else:
                    tau = g['tau0']
                next_test = self.step + int(round(tau))
            if g['rkind'] in ('b', 'c'):
                for u in names:
                    if believed[u] and self.step - last_shown[u] >= interval[u]:
                        st2 = net.train_set([u], force=True); self.step += 1; last_shown[u] = self.step
                        if st2[u][0] > 0: self.slips += 1; reopen(u)
                        elif g['rkind'] == 'c': interval[u] *= 2
        else:
            capped = True
        return dict(capped=capped)


def two_phase(tasks, seed, g, n1, cap=8000):
    """Phase 1: the first n1 tasks, taught by the genome. Phase 2: the rest, taught by the SAME genome among themselves (no tests and no
    practice of phase 1 tasks). Durability = share of phase 1 questions right afterwards."""
    names = list(tasks); A = names[:n1]; B = names[n1:]
    L = Learner(tasks, g, seed)
    r1 = L.learn(A, cap)
    net = L.net
    w1 = net.work; e1 = sum(net.expo.values())
    ok1 = all(net.truth(t)[0] == 0 for t in A) and not r1['capped']
    r2 = L.learn(B, cap)
    after = {t: net.truth(t) for t in A}
    ok2 = all(net.truth(t)[0] == 0 for t in B) and not r2['capped']
    return dict(work1=w1, work2=net.work - w1, expo1=e1, expo2=sum(net.expo.values()) - e1, ok1=bool(ok1), ok2=bool(ok2), H_end=net.H,
                D_share=float(np.mean([after[t][1] for t in A])), D_tasks=float(np.mean([after[t][0] == 0 for t in A])),
                steps=L.step, test_work=L.test_work, n_growths=L.n_growths)


_TASKS = {}
def get_tasks(which):
    if which not in _TASKS:
        _TASKS[which] = sp.ladder_tasks() if which == 'ladder' else bank_tasks(C24)
    return _TASKS[which]

SETS = {'ladder': 8, 'bank': 12}   # first-phase size of each task set: ladder 8|8, bank (order C, 24 tasks) 12|12


def run(which, seed, g, cap=8000):
    return two_phase(get_tasks(which), seed, g, SETS[which], cap)


def score(r, ref, mem=False):
    """THE SCORE (written 20261216 before any search; lower is better). One run of one task set:
         S = 0.5*ln(W/W0) + 0.5*ln(E/E0) + 3*(1 - D_share) + 1*(1 - D_tasks) + 5*(number of the two phases not ending with every task right)
       W = compute (multiply-adds) of both phases, charged for tests, rehearsals, growth; E = exposures of both phases (showings of questions in
       steps that change the network, rehearsal included). W0, E0 = the same measured for the hand-written rule on the tuning seeds (constants).
       D_share = share of the phase 1 questions right after phase 2 with no practice of them; D_tasks = share of phase 1 tasks with every question right."""
    W = r['work1'] + r['work2']; E = r['expo1'] + r['expo2']
    extra = 0.5 * np.log(r['H_end'] / 80.0) if mem else 0.0   # MEMORY-PRICED score (sr003): 0.5*ln(neurons at the end / 80); 80 is about the hand rule's end size
    return extra + float(0.5 * np.log(W / ref['W0']) + 0.5 * np.log(E / ref['E0']) + 3 * (1 - r['D_share']) + 1 * (1 - r['D_tasks'])
                 + 5 * ((not r['ok1']) + (not r['ok2'])))

"""world (round nine): the control task in the tiny world, and three learners. Private code.

Task: start from any (position, velocity) state and choose pushes until the ball is in a goal state; fewer steps is better.
  base   goal (position 11, velocity 0): reach 11 and stop there
  new1   goal (position 4, velocity 0)
  new2   goal (position 11, velocity +2): be at 11 moving right at speed 2
  new3   goal (position 11, velocity 0), and position 7 is forbidden (entering it ends the try as a failure)
A start counts as solved when the policy reaches a goal state within 40 steps without entering a forbidden position.
Starts: every state that is not a goal, not forbidden, and from which a goal can be reached at all (found by true-rule search).
"""
from __future__ import annotations
import numpy as np
import torch
from wlib import *

H = 40
TASKS = {
    "base": dict(goal={(11, 0)}, bad=set()),
    "new1": dict(goal={(4, 0)}, bad=set()),
    "new2": dict(goal={(11, 2)}, bad=set()),
    "new3": dict(goal={(11, 0)}, bad={7}),
}
SIDX = {s: i for i, s in enumerate(STATES)}
ACTS = (-1, 0, 1)


def true_table():
    """next-state index for every (state index, action index) under the true rules."""
    nx = np.zeros((len(STATES), 3), int)
    for s, (p, v) in enumerate(STATES):
        for ai, a in enumerate(ACTS): nx[s, ai] = SIDX[step(p, v, a)]
    return nx


def distances(nx, task, sweeps=None):
    """Fewest steps to a goal from each state through the table nx (inf if none); forbidden positions are never entered."""
    n = len(STATES); d = np.full(n, np.inf)
    goal = {SIDX[g] for g in task["goal"]}
    for g in goal: d[g] = 0
    forb = np.array([STATES[s][0] in task["bad"] for s in range(n)])
    for it in range(200):
        if sweeps is not None: sweeps.append(it + 1)
        new = d.copy()
        for s in range(n):
            if s in goal or forb[s]: continue
            c = [d[nx[s, a]] + 1 for a in range(3) if not forb[nx[s, a]]]
            new[s] = min([d[s]] + c)
        if (new == d).all(): break
        d = new
    return d


def starts_of(task, d_true):
    goal = {SIDX[g] for g in task["goal"]}
    return [s for s in range(len(STATES)) if s not in goal and STATES[s][0] not in task["bad"] and np.isfinite(d_true[s])]


def policy_from(nx_model, task):
    """Greedy policy (action index per state) from the distances in a model table."""
    d = distances(nx_model, task)
    forb = np.array([STATES[s][0] in task["bad"] for s in range(len(STATES))])
    pol = np.zeros(len(STATES), int)
    for s in range(len(STATES)):
        c = [d[nx_model[s, a]] + (1e6 if forb[nx_model[s, a]] else 0) for a in range(3)]
        pol[s] = int(np.argmin(c))
    return pol


TRUE_NX = true_table()


def run_policy(pol, s0, task):
    """Steps used in the real world, or None if the goal is not reached within H steps or a forbidden position is entered."""
    goal = {SIDX[g] for g in task["goal"]}; s = s0
    for t in range(1, H + 1):
        s = TRUE_NX[s, pol[s]]
        if STATES[s][0] in task["bad"]: return None
        if s in goal: return t
    return None


def evaluate(pol, starts, task, d_true):
    """(share of starts solved, share solved in the fewest possible steps, mean extra steps over the fewest)"""
    res = [run_policy(pol, s, task) for s in starts]
    solved = [r is not None for r in res]
    opt = [r is not None and r == d_true[s] for r, s in zip(res, starts)]
    extra = [r - d_true[s] for r, s in zip(res, starts) if r is not None]
    return float(np.mean(solved)), float(np.mean(opt)), (float(np.mean(extra)) if extra else None)


# --------------------------------------------------------------------------------- learner (a): trial and error, a table
def qlearn(task, starts, d_true, seed, alpha=0.5, eps=0.2, max_steps=60000, check=20, bad_cost=20.0):
    """Tabular Q-learning with -1 per step, random starts, epsilon-greedy. Real steps are the tries. After every `check` tries
    the greedy policy is tested in the world (test steps are not counted). Returns the tries at which every start was first
    solved, and first solved in the fewest steps, plus the updates made."""
    rng = np.random.default_rng(seed)
    n = len(STATES); Q = np.zeros((n, 3))
    goal = {SIDX[g] for g in task["goal"]}
    tries = 0; upd = 0; first_solved = None; first_opt = None; next_check = check
    while tries < max_steps:
        s = starts[rng.integers(len(starts))]
        for t in range(H):
            a = int(rng.integers(3)) if rng.random() < eps else int(np.argmax(Q[s] + rng.random(3) * 1e-9))
            s2 = TRUE_NX[s, a]; tries += 1; upd += 1
            if STATES[s2][0] in task["bad"]: Q[s, a] += alpha * (-bad_cost - Q[s, a]); break
            if s2 in goal: Q[s, a] += alpha * (-1 - Q[s, a]); break
            Q[s, a] += alpha * (-1 + Q[s2].max() - Q[s, a]); s = s2
            if tries >= next_check: break
        if tries >= next_check:
            next_check = tries + check
            sol, opt, _ = evaluate(Q.argmax(1), starts, task, d_true)
            if sol == 1.0 and first_solved is None: first_solved = tries
            if opt == 1.0: first_opt = tries; break
    return dict(tries_solved=first_solved, tries_optimal=first_opt, ops=4 * upd, tries_total=tries)


# --------------------------------------------------------------------------------- learner (b): watch, learn the predictor, plan
def watch_stream(seed, n, L=8):
    """n real steps of random pushes from random starting states, in tries of L steps: a list of questions."""
    rng = np.random.default_rng(seed + 12345)
    qs = []
    while len(qs) < n:
        p, v = STATES[rng.integers(len(STATES))]
        for _ in range(L):
            a = int(rng.integers(3)) - 1
            qs.append((p, v, a)); p, v = step(p, v, a)
            if len(qs) >= n: break
    return qs


def model_table(net, code="thermo"):
    """The predictor's next state for every question (336 queries), as a table; out-of-range answers are clipped."""
    x = encode(QUESTIONS, code)
    with torch.no_grad(): pr = read_out(net(x), net.out).numpy()
    nx = np.zeros((len(STATES), 3), int)
    for (p, v, a), (q, w) in zip(QUESTIONS, pr):
        q = int(np.clip(q, 0, P - 1)); w = int(np.clip(w, -VM, VM))
        nx[SIDX[(p, v)], a + 1] = SIDX[(q, w)]
    return nx


def fit_predictor(qs, seed, code="thermo", out="thermo", count=None, cap=20000):
    x = encode(qs, code); T = targets(qs)
    return grow_fit(x, T, seed, out=out, count=count, cap=cap)


SCHEDULE = list(range(25, 301, 25)) + list(range(350, 601, 50)) + list(range(700, 1201, 100))


def plan_learner(task_list, starts_of_task, dtrue_of_task, seed, schedule=SCHEDULE, code="thermo", out="number2", need_optimal=("base",)):
    """Watch with random pushes at each size in `schedule` (one growing stream), train a predictor from nothing on the distinct
    questions watched, plan in the predictor (value search over its 336 answers), test in the world.
    For each task: the smallest watching at which every start is solved (and, separately, solved in the fewest steps).
    The bill adds every predictor trained along the schedule."""
    stream = watch_stream(seed, max(schedule))
    solved = {t: None for t in task_list}; opt = {t: None for t in task_list}
    cum = 0.0; log = []
    for W in schedule:
        qs = sorted(set(stream[:W]))
        c = Count()
        net, r = fit_predictor(qs, seed, code, out, count=c)
        nxm = model_table(net, code); c.macs += 336 * net.conns()
        sw = []
        row = dict(W=W, distinct=len(qs), fit=r["fit"], hidden=r["hidden"], macs=c.macs)
        cum += c.macs
        for t in task_list:
            sweeps = []
            pol_d = distances(nxm, TASKS[t], sweeps); plan_ops = sweeps[-1] * 112 * 3 * 2
            pol = policy_from(nxm, TASKS[t])
            sol, op_, extra = evaluate(pol, starts_of_task[t], TASKS[t], dtrue_of_task[t])
            row[t] = (sol, op_)
            cum += plan_ops; c.macs += plan_ops
            if solved[t] is None and sol == 1.0:
                solved[t] = dict(watch=W, distinct=len(qs), hidden=r["hidden"], macs_this=c.macs, macs_cumulative=cum)
            if opt[t] is None and op_ == 1.0:
                opt[t] = dict(watch=W, macs_cumulative=cum)
        log.append(row)
        done = all(solved[t] is not None for t in task_list) and all(opt[t] is not None for t in need_optimal if t in opt)
        if done: break
    return solved, opt, log


def table_model_learner(task_list, starts_of_task, dtrue_of_task, seed, schedule=SCHEDULE):
    """Control for b: the same watching, but the model is only a memory of the transitions actually seen (no predictor).
    A (state, push) never seen is treated as a move that goes nowhere. Same planning and test as b."""
    stream = watch_stream(seed, max(schedule))
    solved = {t: None for t in task_list}; opt = {t: None for t in task_list}
    for W in schedule:
        nxm = np.tile(np.arange(len(STATES))[:, None], (1, 3))
        for (p, v, a) in set(stream[:W]):
            nxm[SIDX[(p, v)], a + 1] = SIDX[step(p, v, a)]
        for t in task_list:
            pol = policy_from(nxm, TASKS[t])
            sol, op_, _ = evaluate(pol, starts_of_task[t], TASKS[t], dtrue_of_task[t])
            if solved[t] is None and sol == 1.0: solved[t] = W
            if opt[t] is None and op_ == 1.0: opt[t] = W
    return solved, opt

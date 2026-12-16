"""informs.py <seed range a-b> <out.json> (emb003): for every ordered pair of tasks (A, B) of a 20-task set, the showings needed to learn B
  from nothing (fresh network, `scratch`) and after the network has learned A alone (`after`), and the instruction-vector cosine of A and B measured in the
  network that has just learned A. Same network and learning rule as arm `base` of run_main.py, except the learner tests after every step (finer count of showings). Resumable per seed."""
import sys, os, json, time, copy; sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, torch
import emb, bank

SET = "and or and3 or3 and4 or4 same different count2 count3 count4 n_plus_one plus_two plus_three n_add n_sub abs_diff n_max n_less n_equal".split()
HP = dict(d0=8, dmax=8, test_every=1)     # tested after every step: finer count of showings for the short tasks


def closure(n, memo={}):
    if n in memo: return memo[n]
    out = set()
    for p in bank.builds_on(n):
        out.add(p); out |= closure(p)
    memo[n] = out; return out


def clone(L):
    return copy.deepcopy(L, {id(L.tasks): L.tasks, id(L.info): L.info})


def one_seed(seed):
    tasks, info = emb.build_menu(SET, seed); by = {t["name"]: t for t in tasks}; rows = dict(seed=seed, scratch={}, after={}, cos={}, ok={})
    for B in SET:
        L = emb.Learner([by[B]], info, seed, HP); L.learn(by[B]); rows["scratch"][B] = L.expo[B]
    for A in SET:
        L = emb.Learner(tasks, info, seed, HP); okA = L.learn(by[A]); rows["scratch"].setdefault("A_" + A, L.expo[A])
        zs = emb.instr_vectors(L.net, tasks)
        for B in SET:
            if B == A: continue
            M = clone(L); okB = M.learn(by[B]); key = A + "|" + B
            rows["after"][key] = M.expo[B]; rows["ok"][key] = bool(okA and okB); rows["cos"][key] = emb.cos(zs[A], zs[B])
    return rows


if __name__ == "__main__":
    a, b = map(int, sys.argv[1].split("-")); path = sys.argv[2]
    R = json.load(open(path)) if os.path.exists(path) else {}
    for s in range(a, b + 1):
        if str(s) in R: continue
        t0 = time.time(); R[str(s)] = one_seed(s); json.dump(R, open(path + ".tmp", "w")); os.replace(path + ".tmp", path); print(s, round(time.time() - t0, 1), flush=True)

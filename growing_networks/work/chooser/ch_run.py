"""chooser: the choosers (a)-(f) on the 16-task ladder, one shared network, open weights, cross-entropy, Adam.
Usage: ch_run.py <out.json> <seeds comma> <H> <choosers comma> [grow] [cap_steps]
choosers: fixed, random, all, lp, loss, rev, randu (random among unlearned), lprel (lp, relative progress)
Rows are saved to <out.json> (resumable: a (chooser, seed) already in the file is skipped).
"""
from __future__ import annotations
import json, sys, time
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ch_core as C

CHECK = 25          # a check of all tasks every CHECK steps (charged)
LPW = 4             # progress = mean of older LPW visit losses minus mean of newer LPW visit losses
EPS = 0.1           # share of visits chosen at random among unlearned tasks (so progress can be measured)
STALL = 200         # visits of a task without a new low in its wrong-answer count = a stall
CAPSTALLS = 60


def run(chooser, seed, H, grow=False, cap=40000, tasks=None, verbose=False):
    tasks = tasks or C.ORDER
    net = C.Net(tasks, H, seed)
    rng = np.random.default_rng(10_000 + seed)
    wrong, loss = {}, {}
    for t in tasks:
        wrong[t], loss[t] = net.test(t)
    hist = {t: [] for t in tasks}
    ever = set(t for t in tasks if wrong[t] == 0)
    order = [t for t in tasks if wrong[t] == 0]
    revisits = 0
    visits = {t: 0 for t in tasks}
    best = {t: wrong[t] for t in tasks}
    since = {t: 0 for t in tasks}
    stalls = []
    done = False
    step = 0
    pri = {t: i for i, t in enumerate(tasks)}
    while step < cap:
        unl = [t for t in tasks if wrong[t] > 0]
        if not unl:
            break
        if chooser == "all":
            st = net.train_all()
            for t, (w, l) in st.items():
                wrong[t], loss[t] = w, l
                visits[t] += 1
        else:
            if chooser == "fixed":
                t = unl[0]
            elif chooser == "rev":
                t = unl[-1]
            elif chooser == "random":
                t = tasks[rng.integers(len(tasks))]
            elif chooser == "randu":
                t = unl[rng.integers(len(unl))]
            elif chooser == "loss":
                t = max(unl, key=lambda u: loss[u])
            elif chooser in ("lp", "lprel"):
                if rng.random() < EPS:
                    t = unl[rng.integers(len(unl))]
                else:
                    sc = {}
                    for u in unl:
                        h = hist[u]
                        if len(h) < 2 * LPW:
                            sc[u] = np.inf
                        else:
                            old = np.mean(h[-2 * LPW:-LPW]); new = np.mean(h[-LPW:])
                            sc[u] = (old - new) / (old + 1e-9) if chooser == "lprel" else old - new
                    mx = max(sc.values())
                    if mx <= 0:
                        t = unl[rng.integers(len(unl))]
                    else:
                        cand = [u for u in unl if sc[u] == mx]
                        t = cand[rng.integers(len(cand))]
            else:
                raise ValueError(chooser)
            cur = t
            w, l = net.train_step(t)
            wrong[t], loss[t] = w, l
            visits[t] += 1
            hist[t].append(l)
            if len(hist[t]) > 2 * LPW:
                hist[t] = hist[t][-2 * LPW:]
        step += 1
        # learned (first time) from the visit
        for u in tasks:
            if wrong[u] == 0 and u not in ever:
                ever.add(u); order.append(u)
        # stall signal, per task visited
        visited = tasks if chooser == "all" else [cur]
        for t in visited:
            if wrong[t] < best[t]:
                best[t] = wrong[t]; since[t] = 0
            elif wrong[t] > 0:
                since[t] += 1
        for t in visited:
            if wrong[t] > 0 and since[t] >= STALL and len(stalls) < CAPSTALLS:
                stalls.append(dict(step=step, task=t, H=net.H, wrong=wrong[t], work=net.work))
                if grow:
                    net.add_neuron()
                for u in tasks:
                    best[u] = wrong[u] if wrong[u] > 0 else 10 ** 9; since[u] = 0
                break
        if step % CHECK == 0 and chooser != "all":
            for t in tasks:
                w, l = net.test(t)
                if w > 0 and t in ever and wrong[t] == 0:
                    revisits += 1
                    best[t] = w
                wrong[t], loss[t] = w, l
                if w == 0 and t not in ever:
                    ever.add(t); order.append(t)
    ok = all(wrong[t] == 0 for t in tasks)
    if ok and chooser != "all":
        pass
    return dict(chooser=chooser, seed=seed, H0=H, H_end=net.H, grow=grow, solved=bool(ok), steps=step,
                work=net.work, learned_order=order, revisits=revisits, n_stalls=len(stalls), stalls=stalls[:12],
                unlearned=[t for t in tasks if wrong[t] > 0], visits=visits)


if __name__ == "__main__":
    out = Path(sys.argv[1]); seeds = [int(s) for s in sys.argv[2].split(",")]; H = int(sys.argv[3])
    chs = sys.argv[4].split(","); grow = len(sys.argv) > 5 and sys.argv[5] == "grow"
    cap = int(sys.argv[6]) if len(sys.argv) > 6 else 40000
    rows = json.loads(out.read_text()) if out.exists() else {}
    for ch in chs:
        for s in seeds:
            k = f"{ch}|{s}|{H}|{int(grow)}"
            if k in rows:
                continue
            t0 = time.time()
            r = run(ch, s, H, grow, cap)
            r["secs"] = round(time.time() - t0, 1)
            rows[k] = r
            out.write_text(json.dumps(rows))
            print(k, "solved" if r["solved"] else "FAILED", "steps", r["steps"], "work %.3g" % r["work"], "rev", r["revisits"],
                  "H", r["H_end"], "stalls", r["n_stalls"], r["secs"], "s", flush=True)

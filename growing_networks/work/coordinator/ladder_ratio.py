"""Coordinator check: the one-network milestone on the whole 16-task ladder, with the `chooser` agent's learner.

Separate networks: each task alone on its own network (same code, same optimiser, same work count), at the size
with the lowest median work among sizes where every tuning run learned the task (tuning seeds 4000-4002, at most
12,000 steps). One network: all 16 tasks on one network of 40 hidden neurons, tasks chosen by learning progress
("lp"), in the fixed easy-to-hard order ("fixed"), or at random among tasks not yet learned ("randu").
Evaluation seeds 5000-5009, which the agent did not use.

Run from the repository root (about 8 worker processes):
    OMP_NUM_THREADS=1 .venv/bin/python growing_networks/work/coordinator/ladder_ratio.py
"""
import json
import statistics as st
import sys
from multiprocessing import Pool

sys.path.insert(0, "growing_networks/work/chooser")
import ch_core  # noqa: E402
import ch_run  # noqa: E402

TASKS = list(ch_core.ORDER)
SIZES = [1, 2, 4, 8, 16, 24, 40, 56]
TUNE = [4000, 4001, 4002]
EVAL = list(range(5000, 5010))
SHARED = ("lp", "fixed", "randu")


def tune_job(a):
    t, H, s = a
    r = ch_run.run("fixed", s, H, cap=12000, tasks=[t])
    return t, H, bool(r["solved"]), float(r["work"])


def sep_job(a):
    t, H, s = a
    r = ch_run.run("fixed", s, H, tasks=[t])
    return s, t, bool(r["solved"]), float(r["work"])


def shared_job(a):
    ch, s = a
    r = ch_run.run(ch, s, 40)
    return ch, s, bool(r["solved"]), float(r["work"])


if __name__ == "__main__":
    with Pool(8) as pool:
        got = {}
        for t, H, ok, w in pool.imap_unordered(tune_job, [(t, H, s) for t in TASKS for H in SIZES for s in TUNE]):
            got.setdefault((t, H), []).append((ok, w))
        best = {}
        for t in TASKS:
            cand = [(st.median(w for _, w in got[(t, H)]), H) for H in SIZES if all(ok for ok, _ in got[(t, H)])]
            best[t] = min(cand) if cand else None
            print(f"{t}: best size alone {best[t][1] if cand else None}, median work {best[t][0] if cand else float('nan'):.3g}", flush=True)
        sep = {s: {} for s in EVAL}
        for s, t, ok, w in pool.imap_unordered(sep_job, [(t, best[t][1], s) for t in TASKS for s in EVAL]):
            sep[s][t] = (ok, w)
        sh = {}
        for ch, s, ok, w in pool.imap_unordered(shared_job, [(ch, s) for ch in SHARED for s in EVAL]):
            sh[(ch, s)] = (ok, w)
    rows = []
    for s in EVAL:
        sw = sum(w for _, w in sep[s].values())
        row = dict(seed=s, separate=sw, separate_all_learned=all(ok for ok, _ in sep[s].values()),
                   separate_by_task={t: sep[s][t][1] for t in TASKS})
        for ch in SHARED:
            row[ch] = sh[(ch, s)][1]
            row[ch + "_all_learned"] = sh[(ch, s)][0]
        rows.append(row)
        print(f"seed {s}: separate {sw:.3g} (all learned {row['separate_all_learned']}); one network: " +
              "; ".join(f"{ch} {row[ch]:.3g} ratio {row[ch] / sw:.2f} (all learned {row[ch + '_all_learned']})" for ch in SHARED), flush=True)
    big = {"B2", "B3", "B4"}
    share = st.median(sum(w for t, w in r["separate_by_task"].items() if t in big) / r["separate"] for r in rows)
    print(f"share of the separate networks' work spent on B2, B3 and B4: {share:.3f}")
    for ch in SHARED:
        r = [x[ch] / x["separate"] for x in rows]
        print(f"{ch}: ratio median {st.median(r):.2f}, range {min(r):.2f} to {max(r):.2f}, below 1 on {sum(v < 1 for v in r)} of {len(r)}; "
              f"all 16 learned on {sum(x[ch + '_all_learned'] for x in rows)} of {len(rows)}")
    json.dump(dict(best={t: best[t][1] for t in TASKS}, rows=rows),
              open("growing_networks/work/coordinator/ladder_ratio.json", "w"), indent=1)

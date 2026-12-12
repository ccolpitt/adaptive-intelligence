"""l010: does a learned description put similar tasks close together, and can a new task's description be found from a few examples?

One shared network (3 question inputs + d description numbers -> 16 tanh nodes -> ONE shared output). Each seed: 40 tasks
(sched_tasks.POOL), 32 chosen at random to train on, 8 held out. The descriptions of the 32 are learned by the same gradient step as
everything else (rate 2, 3000 full-batch steps over all 32 x 8 questions).

Measured per seed:
  mastered_train      share of the 32 training tasks whose 8 answers are all right (arms: learned d=4, learned d=2, learned d=8,
                      bare label = fixed one-hot signal, no learned numbers)
  rho                 Spearman correlation between the distance of two tasks' descriptions and the number of the 8 questions on
                      which their answers differ (raw), over all pairs of training tasks; rho_fold the same with an answer and its
                      opposite counted as equal. Null: the same with the descriptions shuffled between tasks.
  nn_dist             mean answers-differ distance from each task to its nearest neighbour in description space (random partner ~ 3.3)
  new task            for each held-out task, the description is found by gradient steps on the description alone, network frozen,
                      starting from the mean training description, 300 steps, from m questions with answers (m = 2, 3, 4, 8):
                      accuracy on all 8 questions. Controls: the same with the network frozen at its RANDOM start; a fresh network
                      with no description taught on the same m questions for 300 steps.
                      With m = 8: steps until all 8 are right (cap 3000), against the fresh network.

    l010_descriptions.py pilot | register | run | report [record]
"""
import json, sys, time
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from growing_networks.work.language import descr as D, sched_tasks as T
from swarm import protocol

HERE = Path(__file__).parent
EXPERIMENT_ID = "l010-learned-task-descriptions"
SEEDS = list(range(10))
BASE = 1_000
NUMS = T.POOL
NT = len(NUMS)
TRAIN_STEPS, RATE, FIT_STEPS, FIT_RATE = 3000, 2.0, 300, 2.0
MS = [2, 3, 4, 8]
DRAWS = 3
OUT = HERE / "l010_runs.jsonl"


def _rank(a):
    a = np.asarray(a, float)
    order = a.argsort(kind="stable")
    r = np.empty(len(a))
    r[order] = np.arange(len(a))
    for v in np.unique(a):                      # ties get their average rank
        m = a == v
        r[m] = r[m].mean()
    return r


def spearman(a, b):
    ra, rb = _rank(a), _rank(b)
    if ra.std() == 0 or rb.std() == 0:
        return 0.0
    return float(np.corrcoef(ra, rb)[0, 1])


def pair_dists(E, idx):
    ii, jj = np.triu_indices(len(idx), 1)
    de = np.linalg.norm(E[idx][ii] - E[idx][jj], axis=1)
    raw = np.array([int((T.bits(NUMS[idx[i]]) != T.bits(NUMS[idx[j]])).sum()) for i, j in zip(ii, jj)])
    fold = np.minimum(raw, 8 - raw)
    return de, raw, fold


def one_seed(seed):
    rng = np.random.default_rng(BASE + seed)
    perm = rng.permutation(NT)
    tr, ho = [int(i) for i in perm[:32]], [int(i) for i in perm[32:]]
    out = dict(seed=seed, train=tr, held=ho)
    # bare label control
    oh = D.Net(NT, d=NT, hidden=16, seed=seed)
    oh.E = np.eye(NT)
    D.train(oh, tr, NUMS, TRAIN_STEPS, rate=RATE, learn_e=False)
    out["mastered_train_onehot"] = float(D.mastered(oh, tr, NUMS).mean())
    for d in (2, 4, 8):
        net = D.Net(NT, d=d, hidden=16, seed=seed)
        net0 = D.Net(NT, d=d, hidden=16, seed=seed)         # same random start, never trained: control
        e_init = net.E.copy()
        D.train(net, tr, NUMS, TRAIN_STEPS, rate=RATE)
        out[f"mastered_train_d{d}"] = float(D.mastered(net, tr, NUMS).mean())
        de, raw, fold = pair_dists(net.E, tr)
        out[f"rho_d{d}"] = spearman(de, raw)
        out[f"rho_fold_d{d}"] = spearman(de, fold)
        nulls = []
        for k in range(200):
            sh = np.random.default_rng(k).permutation(len(tr))
            Es = net.E.copy(); Es[tr] = net.E[np.array(tr)[sh]]
            nulls.append(spearman(pair_dists(Es, tr)[0], raw))
        out[f"rho_null_mean_d{d}"] = float(np.mean(nulls)); out[f"rho_null_p95_d{d}"] = float(np.percentile(nulls, 95))
        # nearest neighbour in description space
        Etr = net.E[tr]
        dm = np.linalg.norm(Etr[:, None] - Etr[None], axis=2) + np.eye(len(tr)) * 1e9
        nn = dm.argmin(1)
        rawm = np.array([[int((T.bits(NUMS[a]) != T.bits(NUMS[b])).sum()) for b in tr] for a in tr], float)
        out[f"nn_dist_d{d}"] = float(np.mean([rawm[i, nn[i]] for i in range(len(tr))]))
        out[f"random_partner_dist"] = float(rawm[~np.eye(len(tr), dtype=bool)].mean())
        out[f"best_possible_nn_dist"] = float(np.mean([np.min(np.delete(rawm[i], i)) for i in range(len(tr))]))
        if d != 4:
            continue
        # new tasks
        mean_e = net.E[tr].mean(0)
        res = {m: dict(learned=[], frozen_random=[], scratch=[], retrieve=[], learned_unseen=[], scratch_unseen=[]) for m in MS}
        oracle = []
        steps8 = dict(learned=[], scratch=[], learned_none=0, scratch_none=0)
        for h in ho:
            for m in MS:
                for k in range(DRAWS):
                    r = np.random.default_rng(10_000 * seed + 100 * h + 10 * m + k)
                    rows = sorted(int(x) for x in r.choice(8, m, replace=False))
                    _, _, _, acc, un = D.fit_description(net, NUMS[h], rows, FIT_STEPS, rate=FIT_RATE, start=mean_e)
                    res[m]["learned"].append(acc); res[m]["learned_unseen"].append(un)
                    yh = D.targets(NUMS[h])
                    ls = [0.5 * ((net.forward(D.X3[rows], np.repeat(net.E[ti][None], m, 0))[1] - yh[rows]) ** 2).mean() for ti in tr]
                    b = tr[int(np.argmin(ls))]
                    res[m]["retrieve"].append(float(((net.forward(D.X3, np.repeat(net.E[b][None], 8, 0))[1] > 0) == (yh > 0)).mean()))
                    _, _, _, accr, _ = D.fit_description(net0, NUMS[h], rows, FIT_STEPS, rate=FIT_RATE, start=net0.E[tr].mean(0))
                    res[m]["frozen_random"].append(accr)
                    _, _, acs, uns = D.scratch(NUMS[h], rows, FIT_STEPS, hidden=16, seed=1000 * seed + h, rate=FIT_RATE)
                    res[m]["scratch"].append(acs); res[m]["scratch_unseen"].append(uns)
            yh = D.targets(NUMS[h])
            oracle.append(max(float(((net.forward(D.X3, np.repeat(net.E[ti][None], 8, 0))[1] > 0) == (yh > 0)).mean()) for ti in tr))
            _, _, f1, _, _ = D.fit_description(net, NUMS[h], list(range(8)), 3000, rate=FIT_RATE, start=mean_e, stop_when_all=True)
            _, f2, _, _ = D.scratch(NUMS[h], list(range(8)), 3000, hidden=16, seed=1000 * seed + h, rate=FIT_RATE, stop_when_all=True)
            steps8["learned"].append(f1); steps8["scratch"].append(f2)
        out["new"] = {str(m): {k: float(np.nanmean(v)) for k, v in res[m].items()} for m in MS}
        out["oracle_best_training_description"] = float(np.mean(oracle))
        out["steps_to_all8"] = dict(learned=steps8["learned"], scratch=steps8["scratch"])
    return out


def run(seeds, out):
    done = {json.loads(l)["seed"] for l in out.read_text().splitlines() if l.strip()} if out and out.exists() else set()
    f = open(out, "a") if out else None
    rows = []
    for s in seeds:
        if s in done:
            continue
        r = one_seed(s)
        rows.append(r)
        if f:
            f.write(json.dumps(r) + "\n"); f.flush()
    return rows


def summarize(rows):
    def mean(k): return float(np.mean([r[k] for r in rows]))
    print(f"seeds {len(rows)}")
    for d in (2, 4, 8):
        print(f" d={d}: mastered_train {mean(f'mastered_train_d{d}'):.3f}  rho {mean(f'rho_d{d}'):+.3f} (null mean {mean(f'rho_null_mean_d{d}'):+.3f}, "
              f"null 95th {mean(f'rho_null_p95_d{d}'):+.3f})  rho_fold {mean(f'rho_fold_d{d}'):+.3f}  nn_dist {mean(f'nn_dist_d{d}'):.2f}")
    print(f" bare label (one-hot): mastered_train {mean('mastered_train_onehot'):.3f}")
    print(f" random partner distance {mean('random_partner_dist'):.2f}, best possible nearest {mean('best_possible_nn_dist'):.2f}")
    for m in MS:
        print(f" new task, m={m} questions: " + "  ".join(f"{k} {np.mean([r['new'][str(m)][k] for r in rows]):.3f}" for k in ("learned", "retrieve", "frozen_random", "scratch", "learned_unseen", "scratch_unseen")))
    print(" best existing training description on all 8 questions of a held-out task:", f"{np.mean([r['oracle_best_training_description'] for r in rows]):.3f}")
    for k in ("learned", "scratch"):
        v = [x for r in rows for x in r["steps_to_all8"][k]]
        got = [x for x in v if x is not None]
        print(f" steps to all 8 right with all 8 shown, {k}: reached {len(got)}/{len(v)}, median {np.median(got) if got else None}")


GEOM_ID, NEW_ID = "l010-learned-task-descriptions", "l011-new-task-description-from-examples"
GEOM_TEXT = ("Training one shared network on 32 tasks with 4 learned numbers per task puts similar tasks close together: the "
             "correlation (Spearman) between how far apart two descriptions are and on how many of the 8 questions the two tasks "
             "answer differently is at least 0.2 (a shuffled-label null is near 0.0), and the nearest neighbour of a task in description "
             "space differs from it on at most 0.7 times as many questions as a random partner does. Set from a pilot of 2 seeds "
             "(rho 0.34, nearest neighbour 2.2 against 4.1 for a random partner).")
NEW_TEXT = ("With the network frozen, the description of a held-out task found from 4 of its 8 answered questions gives at least as many "
            "right answers on all 8 as a fresh network of the same size taught on the same 4 questions, and from all 8 questions it "
            "reaches at least 0.95. The pilot (2 seeds) says this will fail: 0.65 and 0.78 against 0.79 for the fresh network, and the "
            "frozen random network does as well as the trained one.")
PRED_GEOM = {"all": [
    {"measure": "rho", "arm": "d4", "is": ">=", "value": 0.2, "stat": "mean"},
    {"measure": "nn_dist", "arm": "d4", "is": "<=", "than_arm": "random_partner", "times": 0.7, "stat": "mean"}]}
PRED_NEW = {"all": [
    {"measure": "acc", "arm": "new_m4_learned", "is": ">=", "than_arm": "new_m4_scratch", "times": 1.0, "stat": "mean"},
    {"measure": "acc", "arm": "new_m8_learned", "is": ">=", "value": 0.95, "stat": "mean"}]}
PRED = PRED_GEOM


def results_geom(rows):
    def col(k): return [r[k] for r in rows]
    return {"arms": {"d4": dict(mastered_train=col("mastered_train_d4"), rho=col("rho_d4"), rho_null_p95=col("rho_null_p95_d4"),
                                nn_dist=col("nn_dist_d4")),
                     "d2": dict(mastered_train=col("mastered_train_d2"), rho=col("rho_d2")),
                     "d8": dict(mastered_train=col("mastered_train_d8"), rho=col("rho_d8")),
                     "random_partner": dict(nn_dist=col("random_partner_dist")),
                     "onehot": dict(mastered_train=col("mastered_train_onehot"))}}


def results_new(rows):
    arms = {}
    for m in MS:
        for k in ("learned", "retrieve", "frozen_random", "scratch"):
            arms[f"new_m{m}_{k}"] = dict(acc=[r["new"][str(m)][k] for r in rows])
    arms["oracle_best_training_description"] = dict(acc=[r["oracle_best_training_description"] for r in rows])
    return {"arms": arms}


def register():
    common = dict(agent="language", tasks=["40 three-input functions, 32 train / 8 held out per seed, see sched_tasks.py"],
                  representation="signed@0.1", seeds=SEEDS, budget={"train_steps": TRAIN_STEPS, "rate": RATE, "fit_steps": FIT_STEPS},
                  command="taskset -c 14 .venv/bin/python growing_networks/work/language/l010_descriptions.py run; ... report record",
                  script="growing_networks/work/language/l010_descriptions.py",
                  components=protocol.component_versions(["task ladder", "representation", "experiment protocol", "verdict calculator"]),
                  notes="own numpy implementation (descr.py, gradients checked against finite differences); growing_networks/core not used. "
                        "One run feeds both records l010 and l011.")
    protocol.register(dict(common, id=GEOM_ID,
        question="After training one shared network on 32 tasks with a learned list of numbers per task, are similar tasks close in description space?",
        hypothesis=GEOM_TEXT, prediction=PRED_GEOM,
        arms={"d4": "4 learned numbers per task, 16 hidden nodes, one shared output", "d2": "2 numbers", "d8": "8 numbers",
              "random_partner": "distance to a random other task", "onehot": "bare label: fixed one-hot signal"}))
    protocol.register(dict(common, id=NEW_ID,
        question="Can the description of a new task be found from a few answered questions with the network frozen, better than teaching a fresh network?",
        hypothesis=NEW_TEXT, prediction=PRED_NEW, follows=[GEOM_ID],
        arms={f"new_m{m}_{k}": f"new task from {m} answered questions: {k}" for m in MS for k in ("learned", "retrieve", "frozen_random", "scratch")}))


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "pilot":
        t = time.time(); rows = run([100, 101], None); summarize(rows); print(round(time.time() - t), "s")
    elif cmd == "register":
        register()
    elif cmd == "run":
        run(SEEDS, OUT)
    elif cmd == "report":
        rows = [json.loads(l) for l in OUT.read_text().splitlines() if l.strip()]
        summarize(rows)
        for eid, pred, res in ((GEOM_ID, PRED_GEOM, results_geom(rows)), (NEW_ID, PRED_NEW, results_new(rows))):
            j = protocol.judge(pred, res); print(eid, "verdict:", j["verdict"], json.dumps(j)[:500])
            if len(sys.argv) > 2 and sys.argv[2] == "record":
                protocol.report(eid, res, notes="Per-seed detail: growing_networks/work/language/l010_runs.jsonl")

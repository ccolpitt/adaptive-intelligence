"""e001: a network that switches parts of itself off from a written instruction. 24 trained tasks + 6 held back (2 per skill).
Arms: base (128 neurons), ever (cost on neurons ever used), small (48 neurons, too small for every task to have its own), curr (skills taught one at a time first).
Usage: e001_experts.py [seeds comma list] [--dry]   (--dry: does not register or report, writes rows to e001_rows_dry.json)"""
import sys, json, time
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from exlib import *
from swarm import protocol

EID = "e001-switches-from-instruction"
dry = "--dry" in sys.argv
args = [a for a in sys.argv[1:] if not a.startswith("--")]
SEEDS = [int(s) for s in args[0].split(",")] if args else [100, 101, 102]
ARMS = {"base": dict(H=128, lam=0.01, mu=0.0, steps=6000, cur=False),
        "ever": dict(H=128, lam=0.01, mu=0.0005, steps=6000, cur=False),
        "small": dict(H=48, lam=0.003, mu=0.0, steps=12000, cur=False),
        "curr": dict(H=128, lam=0.01, mu=0.0, steps=8000, cur=True)}
KEYS = ["kept", "open_mean", "used", "tasks_per_used", "ov_same", "ov_diff", "fire_share", "learn_ratio_final", "learn_ratio_search",
        "answer_ratio_loop", "answer_ratio_task_batch", "answer_ratio_single", "memory_ratio", "time_ratio_batch", "time_selected_vs_dense",
        "time_ratio_single", "held_acc", "held_exact", "held_open", "held_in_union", "held_base_majority", "held_base_nearest", "held_base_commonest",
        "breakeven_questions_final", "breakeven_questions_search", "train_compute"]


def sep_cached(T, seed):
    f = HERE / f"sep_{seed}.json"
    if f.exists():
        return json.load(open(f))
    r = rlib.separate_search(T["Y"][T["train"]], seed)
    d = dict(hidden=[int(h) for h in r["hidden"]], kept=int(r["kept"].sum()), final=float(np.nansum(r["final"])), search=float(r["search"].sum()))
    json.dump(d, open(f, "w"))
    return d


def breakeven(extra_train, saving_per_q_per_task, K):
    """questions per task after which cheaper answering has repaid dearer teaching (None: never, if answering is not cheaper)."""
    if extra_train <= 0:
        return 0.0
    if saving_per_q_per_task <= 0:
        return None
    return extra_train / (saving_per_q_per_task * K)


def main():
    pred = {"all": [
        {"measure": "kept", "arm": "base", "is": ">=", "value": 24, "stat": "min"},
        {"measure": "tasks_per_used", "arm": "base", "is": ">=", "value": 1.8},
        {"measure": "answer_ratio_loop", "arm": "base", "is": ">=", "value": 1.0},
        {"measure": "tasks_per_used", "arm": "small", "is": ">=", "value": 4.0},
        {"measure": "open_mean", "arm": "small", "is": ">", "than_arm": "base"},
        {"measure": "time_selected_vs_dense", "arm": "base", "is": "<", "value": 0.5},
        {"measure": "held_acc", "arm": "base", "is": "<", "than_arm": "base_nearest_dummy"} if False else
        {"measure": "held_acc", "arm": "base", "is": "<", "value": 0.8}]}
    if not dry:
        protocol.register(dict(id=EID, agent="experts",
            question="With nothing reaching in from outside, can one network come to use only part of itself per task, related tasks using the same part, so that answering takes fewer multiplications than on a separate network per task?",
            hypothesis="Finding L5 (round seven) found each task keeps about as many neurons (9) as a separate network needs (7), and 1.4 tasks per used neuron, with a gate table kept outside. If a small controller network computes each neuron's exact 0/1 gate from the instruction, trained by gradient descent with a cost on open gates, parts will form and be shared more (at least 1.8 tasks per used neuron), but open neurons per task will stay near the separate size, so the multiplications per question in the neuron loop will stay at or above 1.0 times separate. A network of 48 neurons will share far more (at least 4 tasks per used neuron) but open more neurons per task. Selecting the rows of open neurons first makes real time at most half that of computing every neuron and masking. Held-back tasks will not be answered well (accuracy under 0.8). Tuned first on seed 0 only (pilots in grid1-3.log); the seeds here are not those.",
            prediction=pred,
            arms={"base": "128 neurons, cost 0.01 x soft open gates on tasks already right", "ever": "base + cost 0.0005 x soft count of neurons ever used",
                  "small": "48 neurons (too few for each task to have its own), cost 0.003", "curr": "base, skills taught one at a time (1500 steps each) before all together"},
            tasks=["24 trained tasks (3 skills x 8), 6 held back: prod_mod5_ge4, prod_mod7_ge5, sum_mod7_ge5, sum_mod11_ge7, two parity masks"], representation="8 question bits +-1 and a 14-number instruction",
            seeds=SEEDS, budget={"max_steps": "6000 / 8000 / 12000", "lr": 0.03},
            command="taskset -c 3 .venv/bin/python growing_networks/work/experts/e001_experts.py",
            script="growing_networks/work/experts/e001_experts.py", follows=["r004-gate-from-instruction", "r003-milestone-ratio"], components=protocol.component_versions([])))
    T = make_tasks30(); tr = T["train"]; K = len(tr)
    res = {"arms": {a: {k: [] for k in KEYS} for a in ARMS}}
    rows = []
    for s in SEEDS:
        sep = sep_cached(T, s)
        hid = np.array(sep["hidden"]); sep_pq = float(np.mean(hid * 9 + 1))
        ts = time_separate(hid)
        print(s, "separate", sep["kept"], "kept, mean hidden", hid.mean(), "per q", sep_pq, flush=True)
        for a, cfg in ARMS.items():
            t0 = time.time()
            net = ENet(cfg["H"], 16, 9000 + s)
            sk = T["skill"][tr]
            sched = [(np.where(sk == 0)[0], 1500), (np.where(sk <= 1)[0], 1500), (np.arange(K), None)] if cfg["cur"] else [(np.arange(K), None)]
            r = train(net, T["Y"][tr], T["C"][tr], sched, lam=cfg["lam"], mu=cfg["mu"], max_steps=cfg["steps"])
            m = measure(net, T, tr); h = held_out(net, T, m["M"])
            nop = np.array(m["nopen"])
            loop = float(np.mean(nop * 9 + 1))
            setup = np.array([net.setup_cost(int(o)) for o in nop])
            batch = float(np.mean(nop * 9 + 1 + setup / 256)); single = float(np.mean(nop * 9 + 1 + setup))
            tm = time_answering(net, T)
            d = dict(kept=m["kept"], open_mean=m["open_mean"], used=m["used"], tasks_per_used=m["tasks_per_used"], ov_same=m["ov_same"], ov_diff=m["ov_diff"],
                     fire_share=m["fire_share"], learn_ratio_final=r["compute"] / sep["final"], learn_ratio_search=r["compute"] / sep["search"],
                     answer_ratio_loop=loop / sep_pq, answer_ratio_task_batch=batch / sep_pq, answer_ratio_single=single / sep_pq,
                     memory_ratio=net.memory(m["used"]) / float(np.sum(hid * 10 + 1)), time_ratio_batch=tm["selected_per_q"] / ts["per_q"],
                     time_selected_vs_dense=tm["selected_per_q"] / tm["dense_masked_per_q"], time_ratio_single=tm["single_question"] / ts["single_question"],
                     held_acc=h["acc"], held_exact=h["exact"], held_open=h["open_mean"], held_in_union=h["in_skill_union"],
                     held_base_majority=h["base_skill_majority"], held_base_nearest=h["base_nearest"], held_base_commonest=h["base_commonest"],
                     breakeven_questions_final=breakeven(r["compute"] - sep["final"], (sep_pq - batch), K),
                     breakeven_questions_search=breakeven(r["compute"] - sep["search"], (sep_pq - batch), K), train_compute=r["compute"])
            for k in KEYS:
                res["arms"][a][k].append(d[k])
            rows.append(dict(seed=s, arm=a, secs=time.time() - t0, steps=r["steps"], restored=r["restored"], nopen=m["nopen"], sep_hidden=sep["hidden"],
                             sep_final=sep["final"], sep_search=sep["search"], time=tm, time_sep=ts, **d))
            print(s, a, json.dumps({k: (round(v, 3) if v is not None else None) for k, v in d.items()}), flush=True)
            json.dump(rows, open(HERE / ("e001_rows_dry.json" if dry else "e001_rows.json"), "w"))
    j = protocol.judge(pred, res)
    print(j["verdict"], json.dumps(j["parts"]))
    if not dry:
        protocol.report(EID, res, notes="Rows: growing_networks/work/experts/e001_rows.json. breakeven None = answering not cheaper, never repaid.")


main()

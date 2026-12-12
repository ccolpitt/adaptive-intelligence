"""gr015: do the waits, the candidate search and freeze-and-read still work with four inputs?
Singles: six four-input skills alone. Sequence: same_ab, same_cd, both_pairs_equal, same_ac in one network."""
import argparse, json
import numpy as np
import share
from share4 import *
from share2 import prepare

EXP = "gr015-four-inputs"
SEEDS = list(range(1300, 1320))
SINGLE_ARMS = {"single_base": "one skill on a fresh network, round-two trainer, 24 candidates, rate 0.5",
               "single_96": "as single_base with 96 candidates",
               "single_decay": "as single_base with every connection weakened by 0.3% per step"}
SEQ_ARMS = {"seq_plain": "four skills in order, plain training", "seq_freeze_read": "four skills in order, freeze-and-read",
            "seq_keep_apart": "four skills in order, keep apart"}
ARMS = {**SINGLE_ARMS, **SEQ_ARMS}


def single(task, seed, restarts, decay):
    share.RESTARTS = restarts
    rng = np.random.default_rng(seed)
    net = fresh(4, 1, rng)
    st = train(net, {0: task}, rng, max_steps=5000, decay=decay)
    share.RESTARTS = 24
    return st if st is not None else 5000, int(st is not None), net.n_hidden


def seq_run(arm, seed):
    share.RESTARTS = 24
    rng = np.random.default_rng(seed)
    net = fresh(4, len(SEQ4IN), rng)
    steps, ok = [], 1
    for i, t in enumerate(SEQ4IN):
        old = {j: SEQ4IN[j] for j in range(i)}
        kw = prepare(arm.replace("seq_", ""), net, old, i)
        st = train(net, {i: t}, rng, **kw)
        ok &= int(st is not None); steps.append(st if st is not None else 5000)
    k = [score_col(net, t, j) for j, t in enumerate(SEQ4IN)]
    return dict(mastered_each=ok, kept_mean=float(np.mean(k)), kept_min=float(np.min(k)), hidden=net.n_hidden,
                steps_both=steps[2], steps_ac=steps[3], examples=int(sum(steps) * 16))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--dry", action="store_true"); ap.add_argument("--seeds", type=int, default=20)
    a = ap.parse_args(); seeds = SEEDS[:a.seeds]
    pred = {"all": [
        {"measure": "hidden:and4", "arm": "single_base", "is": "<=", "value": 0.05, "stat": "mean"},
        {"measure": "hidden:or4", "arm": "single_base", "is": "<=", "value": 0.05, "stat": "mean"},
        {"measure": "mastered:same_ab4", "arm": "single_base", "is": ">=", "value": 0.95, "stat": "mean"},
        {"measure": "mastered:both_pairs_equal", "arm": "single_base", "is": ">=", "value": 0.95, "stat": "mean"},
        {"measure": "mastered:and_or4", "arm": "single_base", "is": ">=", "value": 0.95, "stat": "mean"},
        {"measure": "hidden:same_ab4", "arm": "single_base", "is": "<=", "value": 1, "stat": "max"},
        {"measure": "mastered:parity4", "arm": "single_base", "is": "<=", "value": 0.2, "stat": "mean"},
        {"measure": "mastered:parity4", "arm": "single_decay", "is": ">=", "value": 0.9, "stat": "mean"},
        {"measure": "mastered:same_ab4", "arm": "single_96", "is": ">=", "value": 0.95, "stat": "mean"},
        {"measure": "kept_mean", "arm": "seq_freeze_read", "is": ">=", "value": 0.999, "stat": "mean"},
        {"measure": "mastered_each", "arm": "seq_freeze_read", "is": ">=", "value": 0.9, "stat": "mean"},
        {"measure": "steps_both", "arm": "seq_freeze_read", "is": "<", "value": 30, "stat": "mean"},
        {"measure": "steps_both", "arm": "seq_keep_apart", "is": ">=", "value": 90, "stat": "mean"},
    ]}
    if not a.dry:
        protocol.register(dict(
            id=EXP, agent="growth",
            question="Do the wait, the aligned-node search and freeze-and-read still work when skills have four inputs instead of three?",
            hypothesis="They do for the equality-type skills (one hidden node, mastered, no false node for and4 and or4, a later skill built from earlier ones learned in under 30 steps when it may read them). Four-input parity fails with the round-one trainer (output saturates with one question wrong) and is rescued by weakening every connection slightly each step. More candidates (96 against 24) change nothing.",
            prediction=pred, arms=ARMS, tasks=[t.name for t in SINGLES + SEQ4IN], representation=REP.key, seeds=seeds,
            budget={"steps": 5000, "max_hidden": 6, "rate": 0.5}, command="cd growing_networks/work/growth && python gr015_four_inputs.py",
            script="growing_networks/work/growth/gr015_four_inputs.py",
            components=protocol.component_versions(["network", "task ladder", "representation", "evaluator", "experiment protocol", "verdict calculator"]),
            follows=["gr012-sharing-four-skills"]))
    res = {"arms": {k: {} for k in ARMS}}
    for arm, (rs, dc) in (("single_base", (24, 0.0)), ("single_96", (96, 0.0)), ("single_decay", (24, 3e-3))):
        r = res["arms"][arm]
        for t in SINGLES:
            rr = [single(t, s, rs, dc) for s in seeds]
            r[f"steps:{t.name}"] = [x[0] for x in rr]; r[f"mastered:{t.name}"] = [x[1] for x in rr]; r[f"hidden:{t.name}"] = [x[2] for x in rr]
            print(f"{arm:13s} {t.name:18s} mastered {np.mean(r['mastered:'+t.name]):.2f} median steps {np.median(r['steps:'+t.name]):.0f} hidden {np.bincount(r['hidden:'+t.name]).tolist()}", flush=True)
    for arm in SEQ_ARMS:
        rr = [seq_run(arm, s) for s in seeds]
        res["arms"][arm] = {m: [x[m] for x in rr] for m in rr[0]}
        r = res["arms"][arm]
        print(f"{arm:15s} mastered {np.mean(r['mastered_each']):.2f} kept {np.mean(r['kept_mean']):.3f} worst {np.min(r['kept_min']):.2f} hidden {np.bincount(r['hidden']).tolist()} steps_both {np.mean(r['steps_both']):.0f} steps_ac {np.mean(r['steps_ac']):.0f}", flush=True)
    j = protocol.judge(pred, res); print("verdict:", j["verdict"])
    if not a.dry:
        protocol.report(EXP, res); json.dump(res, open("gr015_results.json", "w"))


if __name__ == "__main__":
    main()

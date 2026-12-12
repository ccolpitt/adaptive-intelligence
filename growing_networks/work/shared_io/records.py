"""Register (before running) and report experiments s002, s003, s004 of shared-io.

    python growing_networks/work/shared_io/records.py register s002|s003|s004
    python growing_networks/work/shared_io/records.py report   s002|s003|s004
"""
import json, sys, statistics as st
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parents[2]))
from swarm import protocol
import sio

SEEDS = list(range(10))


def rows(name):
    return [json.loads(l) for l in (HERE / name).read_text().splitlines()]


# ----------------------------------------------------------------- s002 mastery
S2 = "s002-mastery-held-back-tasks"
S2_ARMS = ["sep", "inputs", "gate", "gates", "vector", "vectors", "scratch"]


def s2_pred():
    P = [
        # the network can be steered to a task it never saw, using only that task's own parameters (all questions given)
        {"measure": "pool_all_acc", "arm": "gates", "is": ">=", "value": 0.95},
        # a vector (k numbers) is cheaper to find than a gate row (one number per hidden node) but says less
        {"measure": "pool_all_acc", "arm": "vectors", "is": "<=", "than_arm": "gates"},
        # finding the task costs less compute than learning it from nothing
        {"measure": "pool_all_compute", "arm": "gates", "is": "<", "than_arm": "scratch"},
        # answers to questions the fit never saw are no better than chance on random tasks (nothing to generalise from)
        {"measure": "pool_half_acc", "arm": "gates", "is": "<=", "value": 0.6},
    ]
    return {"all": P}


def s2_results():
    out = {"arms": {a: {} for a in S2_ARMS}}
    for setting in ("pool", "named"):
        try:
            rs = rows(f"e2_{setting}.jsonl")
        except FileNotFoundError:
            continue
        for a in S2_ARMS:
            for mode in ("all", "half", "loo"):
                accs, comps, steps = [], [], []
                for s in SEEDS:
                    q = [r for r in rs if r["arm"] == a and r["seed"] == s and r["mode"] == mode]
                    if not q: continue
                    key = "acc_all" if mode == "all" and a != "scratch" else "acc_rest"
                    accs.append(st.mean(r[key] for r in q)); comps.append(st.mean(r["fit_compute"] for r in q)); steps.append(st.mean(r["fit_steps"] for r in q))
                if accs:
                    out["arms"][a][f"{setting}_{mode}_acc"] = accs
                    out["arms"][a][f"{setting}_{mode}_compute"] = comps
                    out["arms"][a][f"{setting}_{mode}_steps"] = steps
    return out


S5 = "s005-mastery-structured-family"


def s5_pred():
    P = [
        # unseen questions of a held-back task: steering by a learned vector or gate beats guessing the base rate
        {"measure": "struct_half_acc", "arm": "gates", "is": ">", "than_arm": "base_rate"},
        {"measure": "struct_half_acc", "arm": "vectors", "is": ">", "than_arm": "base_rate"},
        # and beats learning the task from nothing on the same questions
        {"measure": "struct_half_acc", "arm": "gates", "is": ">", "than_arm": "scratch"},
        # a new output column on the frozen hidden layer (the old way) is no better than that
        {"measure": "struct_half_acc", "arm": "gates", "is": ">", "than_arm": "sep"},
    ]
    return {"all": P}


def s5_results():
    arms = S2_ARMS + ["base_rate"]
    out = {"arms": {a: {} for a in arms}}
    rs = rows("e2_struct.jsonl")
    for a in arms:
        for mode in ("all", "half", "loo"):
            accs, comps = [], []
            for s in SEEDS:
                q = [r for r in rs if r["arm"] == a and r["seed"] == s and r["mode"] == mode]
                if not q: continue
                key = "acc_all" if mode == "all" and a not in ("scratch", "base_rate") else "acc_rest"
                accs.append(st.mean(r[key] for r in q)); comps.append(st.mean(r["fit_compute"] for r in q))
            if accs:
                out["arms"][a][f"struct_{mode}_acc"] = accs; out["arms"][a][f"struct_{mode}_compute"] = comps
    return out


# ----------------------------------------------------------------- s003 sequential
S3 = "s003-gating-protects-old-tasks"


def arm_name(r): return f"{r['arm']}|{r['prot']}|{r['sparse']}"


def s3_pred():
    P = [
        {"measure": "kept_n8", "arm": "gates|none|0.0", "is": "<", "value": 8},          # gating alone does not protect
        {"measure": "kept_n8", "arm": "gates|none|0.0", "is": ">", "than_arm": "inputs|none|0.0"},  # but protects more than naming by inputs
        {"measure": "kept_n8", "arm": "gates|freeze_used|0.0", "is": ">=", "value": 8},
        {"measure": "taught_ok_n8", "arm": "gates|freeze_used|0.0", "is": ">=", "value": 8},
        {"measure": "kept_n16", "arm": "gates|freeze_used|0.0", "is": ">=", "value": 16, "stat": "median"},
    ]
    return {"all": P}


def s3_results():
    rs = rows("e3_runs.jsonl")
    names = sorted({arm_name(r) for r in rs})
    out = {"arms": {a: {} for a in names}}
    for r in sorted(rs, key=lambda r: r["seed"]):
        a = out["arms"][arm_name(r)]
        for k in ("kept_final", "taught_ok", "compute", "fire", "mean_acc"):
            kk = {"kept_final": "kept"}.get(k, k)
            a.setdefault(f"{kk}_n{r['n']}", []).append(r[k])
    return out


# ----------------------------------------------------------------- s004 two skills
S4 = "s004-two-skills-one-output"


def s4_pred():
    P = [
        {"measure": "learned", "arm": "gates", "is": ">=", "value": 16, "stat": "min"},
        {"measure": "selectivity", "arm": "gates", "is": ">", "than_arm": "null"},
        {"measure": "selectivity", "arm": "vectors", "is": ">", "than_arm": "null"},
        {"measure": "jaccard", "arm": "gates", "is": ">", "than_arm": "gates_between"},
    ]
    return {"all": P}


def s4_results():
    rs = rows("e4_runs.jsonl")
    arms = sorted({r["arm"] for r in rs})
    out = {"arms": {a: {} for a in arms + ["null", "gates_between"]}}
    for r in sorted(rs, key=lambda r: r["seed"]):
        a = out["arms"][r["arm"]]
        a.setdefault("learned", []).append(r["learned"]); a.setdefault("selectivity", []).append(r["selectivity"])
        a.setdefault("jaccard", []).append(r["jaccard_within"]); a.setdefault("fire", []).append(r["fire"])
        a.setdefault("compute", []).append(r["compute"]); a.setdefault("nodes_used", []).append(r["nodes_used_per_task"])
        if r["arm"] == "gates":
            out["arms"]["null"].setdefault("selectivity", []).append(r["selectivity_null"])
            out["arms"]["gates_between"].setdefault("jaccard", []).append(r["jaccard_between"])
    return out


SPEC = {
    "s005": (S5, s5_pred, s5_results,
             dict(question="On a skill whose tasks have structure (a base function of three bits after negating some inputs), can a held-back combination be found from a few of its questions by changing only its own gate row or vector, and does that predict its other questions better than guessing, better than learning it from nothing, and better than a new output column?",
                  hypothesis="With 26 related tasks trained, hidden nodes become building blocks (a base function, an input flip). A new combination is then a choice of blocks, found from about half its questions, so its remaining questions are predicted above the base rate. Random truth tables gave chance (s002) because they have nothing to predict from.",
                  arms={"sep": "new output column", "inputs": "new input row", "gate": "new gate row", "gates": "new signed gate row", "vector": "new task vector", "vectors": "new signed vector",
                        "scratch": "fresh network on the same questions", "base_rate": "predict the majority answer of the fit questions"},
                  tasks=["structured family: and3, or3, majority3, mux each after 8 input-negation patterns (duplicates removed); 6 held back per seed"],
                  budget=dict(train_steps=3000, fit_steps=400, H=16, optimiser="Adam lr 0.1"),
                  command="taskset -c 11 .venv/bin/python growing_networks/work/shared_io/e2_mastery.py --setting struct",
                  script="growing_networks/work/shared_io/e2_mastery.py")),
    "s002": (S2, s2_pred, s2_results,
             dict(question="Mastery of the logic skill: after training on some tasks, can a held-back task be found by changing only that task's own parameters (gate row, vector, new output column, new input row), and how much does it cost compared with learning it from nothing?",
                  hypothesis="Gates and vectors name tasks by multiplying hidden nodes. If the trained hidden nodes form useful building blocks, a new task is a new choice of which blocks to switch on, found by changing a few numbers with the rest fixed, cheaper than learning from nothing. Accuracy on unseen questions of a random truth table cannot beat chance, because the questions of such a task are independent.",
                  arms={"sep": "new output column only", "inputs": "new input-row only", "gate": "new gate row (0..1)", "gates": "new gate row (signed)",
                        "vector": "new task vector only (k=8)", "vectors": "new task vector, signed multiplier", "scratch": "fresh network, trained from nothing on the same questions"},
                  tasks=["pool: 16 two-input + 24 three-input truth tables, 8 held back per seed", "named: 16 named tasks, 4 held back per seed"],
                  budget=dict(train_steps=3000, fit_steps=400, H=dict(named=12, pool=24), optimiser="Adam lr 0.1"),
                  command="taskset -c 11 .venv/bin/python growing_networks/work/shared_io/e2_mastery.py --setting pool; ... --setting named",
                  script="growing_networks/work/shared_io/e2_mastery.py")),
    "s003": (S3, s3_pred, s3_results,
             dict(question="Does a gate protect old tasks on its own when tasks are taught one after another and nothing is frozen?",
                  hypothesis="A node switched off for a task gets no gradient from it, so tasks taught later cannot disturb the nodes an earlier task uses. But gates are soft and shared output weights still change, so protection is partial; freezing the nodes in use should keep every task.",
                  arms={"sep|none": "output per task, nothing frozen", "sep|freeze_all": "output per task, hidden layer frozen after the first task (frozen-body control)",
                        "inputs|none": "task as inputs, nothing frozen", "gate|none": "0..1 gate, nothing frozen", "gate|freeze_used": "0..1 gate, freeze nodes switched on for a finished task",
                        "gates|none": "signed gate, nothing frozen", "gates|freeze_used": "signed gate, freeze nodes in use", "gates|none|0.05": "signed gate with a push to switch nodes off", "vectors": "signed vector gate, with and without freeze"},
                  tasks=["named 8 and named 16, random order per seed"],
                  budget=dict(steps_per_task=600, H={8: 12, 16: 16}, optimiser="Adam lr 0.1"),
                  command="taskset -c 11 .venv/bin/python growing_networks/work/shared_io/e3_sequential.py",
                  script="growing_networks/work/shared_io/e3_sequential.py")),
    "s004": (S4, s4_pred, s4_results,
             dict(question="With one set of inputs and one yes/no output node shared by a logic skill (8 tasks) and a number-comparison skill (8 tasks), do the two skills end up using different parts of the network?",
                  hypothesis="Task steering lets the hidden nodes divide by skill without being told to; node selectivity should exceed that of a random split of the 16 tasks into two groups.",
                  arms={a: a for a in ["sep", "inputs", "gate", "gates", "vector", "vectors"]},
                  tasks=["8 named logic tasks + 8 number tasks"],
                  budget=dict(max_steps=1500, H=16, optimiser="Adam lr 0.1"),
                  command="taskset -c 11 .venv/bin/python growing_networks/work/shared_io/e4_twoskills.py",
                  script="growing_networks/work/shared_io/e4_twoskills.py")),
}

if __name__ == "__main__":
    cmd, key = sys.argv[1], sys.argv[2]
    eid, pred, res, kw = SPEC[key]
    if cmd == "register":
        protocol.register(dict(id=eid, agent="shared-io", prediction=pred(), representation="logic bits +-1 (0 absent), numbers as 3-node thermometer +-1; one logit, cross-entropy",
                               seeds=SEEDS, components=protocol.component_versions([]), source="wiki/Node vectors and steering.md; wiki/Channels and shared outputs.md", **kw))
        print("registered", eid)
    else:
        r = res()
        print(json.dumps(protocol.judge(pred(), r), indent=1, default=str))
        protocol.report(eid, r, notes="Raw rows in growing_networks/work/shared_io/")

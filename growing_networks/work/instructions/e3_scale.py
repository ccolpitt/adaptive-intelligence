"""i003-bigger-skills: mastery (accuracy on whole combinations never trained on, zero-shot) as the number of trained combinations grows,
for two skills bigger than the 32 logic combinations:
  logic4  four-input functions: 5 base functions x flips of the 4 inputs x flip of the answer = 144 distinct tasks (16 questions each); 30 held back.
  number  two numbers 0..3: relation (equal, less, near, sum) with an offset and an optional flip of the answer = 40 tasks (16 questions each); 10 held back.
Arms: direct gate, key gate (vector size 16), instruction as extra inputs. Regime: at least 1000 steps (see i002).
Run: taskset -c 11 .venv/bin/python growing_networks/work/instructions/e3_scale.py [--register|--table|--report]  (one thread)"""
import sys, argparse, statistics as st, numpy as np
from expkit import *
import inst
EID = "i003-bigger-skills"; OUT = HERE / "e3_runs.jsonl"; SEEDS = list(range(300, 310))
FAMS = {"logic4": (lambda: inst.logic_family(inst.BASES4, 4, True, 11), 30, [10, 25, 50, 80, 114], 48), "number": (lambda: inst.number_family(11), 10, [5, 10, 20, 30], 32)}
ARMS = [("direct", 8), ("key", 16), ("input", 8)]


def prediction():
    return {"all": [
        {"measure": "heldout_acc_n114", "arm": "logic4_direct", "is": ">", "value": 0.9},
        {"measure": "heldout_acc_n114", "arm": "logic4_direct", "is": ">", "than_arm": "logic4_direct_n10", "times": 1.1},
        {"measure": "heldout_acc_n30", "arm": "number_direct", "is": ">", "value": 0.9}]}


def results():
    out = {"arms": {}}
    for r in rows(OUT):
        a = out["arms"].setdefault(f"{r['fam']}_{r['arm']}", {}); a.setdefault(f"heldout_acc_n{r['n_train']}", []).append(r["heldout_acc"])
        if r["n_train"] == FAMS[r["fam"]][2][0]: out["arms"].setdefault(f"{r['fam']}_{r['arm']}_n{r['n_train']}", {}).setdefault("heldout_acc_n114", []).append(r["heldout_acc"])
    return out


def table():
    rs = rows(OUT)
    print("skill arm trained combinations | n runs | train learned (mean share) | held-back accuracy mean (min..max) | whole held-back combinations right (mean share) | copy-nearest-instruction | compute millions (median) | memory | firing")
    for fam in FAMS:
        for arm, k in ARMS:
            for n in FAMS[fam][2]:
                q = [r for r in rs if r["fam"] == fam and r["arm"] == arm and r["n_train"] == n]
                if not q: continue
                acc = [r["heldout_acc"] for r in q]
                print(f"{fam:<7}{arm:<7}{n:>4} | {len(q)} | {st.mean(r['train_learned'] / n for r in q):.2f} | {st.mean(acc):.3f} ({min(acc):.2f}..{max(acc):.2f}) | {st.mean(r['heldout_exact_share'] for r in q):.2f} | {st.mean(r['nn'] for r in q):.2f} | {st.median(r['compute'] for r in q)/1e6:.1f} | {q[0]['memory']} | {st.mean(r['fire'] for r in q):.2f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    for k in ("table", "register", "report"): ap.add_argument(f"--{k}", action="store_true")
    A = ap.parse_args()
    if A.register:
        register(id=EID, question="How does mastery (zero-shot accuracy on never-trained combinations) change as the number of trained combinations grows, on two skills larger than 32 logic combinations?",
                 hypothesis="Each part of an instruction (base function, flips, offset) is seen with more partners as training combinations grow, so mastery should rise and, with 114 trained four-input combinations of 144, reach 0.9. Four-input tasks have 16 questions each, so 'right on every question' is a less trivial test than in round four.",
                 prediction=prediction(), arms={f"{f}_{a[0]}": f"{a[0]} gate on skill {f}" for f in FAMS for a in ARMS}, tasks=[t.name for t in FAMS["logic4"][0]()] + [t.name for t in FAMS["number"][0]()],
                 representation="questions: 4 logic nodes +-1 or 6 number thermometer nodes; instruction nodes +-1 (see inst.py); one shared output logit; cross-entropy; hard gates",
                 seeds=SEEDS, budget=dict(max_steps=2000, min_steps=1000, H="48 (logic4), 32 (number)", n_train="per skill, see FAMS"), command="taskset -c 11 .venv/bin/python growing_networks/work/instructions/e3_scale.py", script="growing_networks/work/instructions/e3_scale.py", source="s009, i002")
    elif A.table: table()
    elif A.report: report(EID, prediction(), results(), "rows: growing_networks/work/instructions/e3_runs.jsonl")
    else:
        done = {(r["fam"], r["arm"], r["n_train"], r["seed"]) for r in rows(OUT)}
        for fam, (mk, nho, ns, H) in FAMS.items():
            tasks = mk()
            for n in ns:
                for arm, k in ARMS:
                    for s in SEEDS:
                        if (fam, arm, n, s) in done: continue
                        ho, tr = inst.split(tasks, nho, s, n_train=n)
                        r, net, order, per = inst.run_zero_shot(arm, tr, ho, s, H=H, k=k, hard_gate=True, min_steps=1000)
                        r.update(fam=fam); append(OUT, r)

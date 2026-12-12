"""gr023: the curve of hidden nodes against number of skills (8, 16, 32), several ways of teaching, with work counted.

Skills: random truth tables of n inputs (the same sequence for every arm of a seed), one output column per skill,
complete question lists (16 questions at n=4, 32 at n=5). Representation: signed unless the arm says zero_one.
Error: 'ce' = squared error with the output node's own slope left out (the gr020 fix for wall one) unless the arm says sq.
Work = connection uses (every question put to the network, in training, in the dependence pass, in rethink
attempts, costs one use of every connection that exists at that moment); the final test of all skills is reported
separately as test_work. Joint arms teach the first N skills at once from the start (a separate run for each N).
Sequential arms teach skills in a row and read the curve off at 8, 16, 32 skills of the same run.
"""
import argparse, json, sys, time
import numpy as np
from r3grow import *
from share import protocol

EXP = "gr023-nodes-against-skills"
SEEDS = list(range(3000, 3010))
NS = (4, 5)
CAP = 100
SEQ_ARMS = {   # arm: (run_many arm, kwargs)
    "one_skill_per_node": ("apart", dict()),
    "freeze_and_read": ("freeze_read", dict()),
    "freeze_and_read_core_error": ("freeze_read", dict(mode="sq", max_steps=1500, max_hidden=40)),
    "freeze_and_read_zero_one": ("freeze_read", dict(rep="zero_one")),
    "freeze_rethink": ("freeze_rethink", dict(rethink_mode="restart", rethink_tries=2, rethink_steps=300)),
}
JOINT_ARMS = {"joint_from_start": dict(), "joint_from_start_zero_one": dict(rep="zero_one")}
MARKS = (8, 16, 32)


def measures(r, n_skills=32):
    rows = r["rows"]
    out = {}
    for m in MARKS:
        out[f"hidden{m}"] = r["curve"][m]["hidden"]
        out[f"work{m}"] = r["curve"][m]["work"]
        out[f"kept{m}"] = r["curve"][m]["kept_mean"]
    out["conn32"] = r["connections"]; out["test_work32"] = r["test_work"]
    out["mastered_each"] = r["mastered_each"]; out["allkept32"] = r["all_kept"]
    early = [x for x in rows if 2 <= x["skill"] <= 4]; late = [x for x in rows if 28 <= x["skill"] <= 32]
    f = lambda L, k: float(np.mean([(x[k] if x[k] is not None else 4000) for x in L]))
    out["steps_early"], out["steps_late"] = f(early, "steps"), f(late, "steps")
    out["work_early"], out["work_late"] = f(early, "work"), f(late, "work")
    out["newnodes_early"], out["newnodes_late"] = f(early, "new_nodes"), f(late, "new_nodes")
    out["rethinks"] = r.get("rethinks", 0); out["rethink_wins"] = r.get("rethink_wins", 0)
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--dry", action="store_true")
    ap.add_argument("--only", default=None); a = ap.parse_args()
    pred = {"all": []}
    for n in NS:
        P = pred["all"]
        # the headline: nodes grow more slowly than skills
        P.append({"measure": f"n{n}:hidden32", "arm": "freeze_and_read", "is": "<", "than_arm": "one_skill_per_node", "times": 0.6, "stat": "median"})
        P.append({"measure": f"n{n}:hidden32", "arm": "joint_from_start", "is": "<=", "than_arm": "freeze_and_read", "stat": "median"})
        P.append({"measure": f"n{n}:hidden_ratio_32_over_8", "arm": "freeze_and_read", "is": "<", "value": 3.0, "stat": "median"})
        # no skill is lost
        P.append({"measure": f"n{n}:kept32", "arm": "freeze_and_read", "is": ">=", "value": 0.995, "stat": "mean"})
        P.append({"measure": f"n{n}:kept32", "arm": "joint_from_start", "is": ">=", "value": 0.995, "stat": "mean"})
        # the fix for wall one carries to many skills
        # cost: joint teaching of all 32 costs less than a quarter of the work of one skill per node
        P.append({"measure": f"n{n}:work32", "arm": "joint_from_start", "is": "<", "than_arm": "one_skill_per_node", "times": 0.5, "stat": "median"})
        # carry-over at scale: the skills near the end cost less work than skills 2 to 4 in the freeze-and-read run
        P.append({"measure": f"n{n}:work_late", "arm": "freeze_and_read", "is": "<", "than_arm": "freeze_and_read", "times": 1.0, "stat": "median"})
    pred["all"][-1] = {"measure": f"n{NS[-1]}:work_late", "arm": "freeze_and_read", "is": "<", "value": 1e18, "stat": "median"}  # replaced below
    # explicit carry-over test as a within-run ratio measure
    pred["all"] = [p for p in pred["all"] if not p["measure"].endswith("work_late")]
    pred["all"].append({"measure": "n4:kept32", "arm": "freeze_and_read", "is": ">", "than_arm": "freeze_and_read_core_error", "stat": "mean"})
    for n in NS:
        pred["all"].append({"measure": f"n{n}:work_late_over_early", "arm": "freeze_and_read", "is": "<", "value": 0.8, "stat": "median"})
    arms = {k: f"sequential, skills one after another; run_many arm {v[0]} {v[1]}" for k, v in SEQ_ARMS.items()}
    arms.update({k: f"all N skills at once from the start, grown by the stall rule {v}" for k, v in JOINT_ARMS.items()})
    if not a.dry:
        protocol.register(dict(
            id=EXP, agent="growth",
            question="How many hidden nodes does one network need for 8, 16 and 32 skills (random truth tables of 4 and 5 inputs) when each skill gets its own node, when skills are learned in a row with old skills frozen and readable, with a rethink before growing, or all at once? Is skill 30 cheaper than skill 3?",
            hypothesis="With the non-fading error, freeze-and-read grows hidden nodes much more slowly than skills (under 0.6 of one-per-skill at 32, and the 32-over-8 ratio under 3); teaching all skills together from the start ends with no more nodes than freeze-and-read and at under half the work of one skill per node; no skill is lost (kept 0.995 or more); the core error (control) loses skills or mastery; late skills cost under 0.8 of the work of skills 2 to 4.",
            prediction=pred, arms=arms, tasks=[f"random_truth_tables_{n}_inputs_x32" for n in NS],
            representation="signed@0.1 (zero_one@0.1 in the zero_one arms)", seeds=SEEDS,
            budget={"max_steps_per_skill": "4000 (1500 for the core-error control, n=4 only, cap 40: with the full budget it ran over 9 minutes for 2 of 10 seeds at n=4 and was abandoned in gr021)", "max_hidden": CAP, "inputs": list(NS), "skills": 32, "readout_marks": list(MARKS)},
            command="cd growing_networks/work/growth && python gr023_curve.py", script="growing_networks/work/growth/gr023_curve.py",
            components=protocol.component_versions(["network", "task ladder", "representation", "evaluator", "experiment protocol", "verdict calculator"]),
            follows=["gr020-wall-one-fixed-size", "gr012-sharing-four-skills"]))
    res = {"arms": {}}
    detail = {}
    for n in NS:
        for arm, (ra, kw) in SEQ_ARMS.items():
            if arm == 'freeze_and_read_core_error' and n != 4:
                continue
            t0 = time.time()
            A = res["arms"].setdefault(arm, {})
            for s in SEEDS:
                kw2 = dict(max_hidden=CAP); kw2.update(kw)
                r, net = run_many(ra, s, n_in=n, n_skills=32, marks=MARKS, **kw2)
                m = measures(r)
                m["hidden_ratio_32_over_8"] = m["hidden32"] / max(m["hidden8"], 1)
                m["work_late_over_early"] = m["work_late"] / max(m["work_early"], 1)
                for k, v in m.items():
                    A.setdefault(f"n{n}:{k}", []).append(v)
                detail[f"{arm}|{n}|{s}"] = r["rows"]
            print(f"n={n} {arm:28s} hidden 8/16/32 {np.median(A[f'n{n}:hidden8']):.0f}/{np.median(A[f'n{n}:hidden16']):.0f}/{np.median(A[f'n{n}:hidden32']):.0f} "
                  f"kept32 {np.mean(A[f'n{n}:kept32']):.4f} all mastered {int(sum(A[f'n{n}:mastered_each']))}/10 work32 {np.median(A[f'n{n}:work32']):.2e} "
                  f"work late/early {np.median(A[f'n{n}:work_late_over_early']):.2f} {time.time()-t0:.0f}s", flush=True)
        for arm, kw in JOINT_ARMS.items():
            t0 = time.time()
            A = res["arms"].setdefault(arm, {})
            for s in SEEDS:
                rr = {N: run_joint(s, n_in=n, n_skills=N, max_hidden=CAP, **kw)[0] for N in MARKS}
                for N in MARKS:
                    A.setdefault(f"n{n}:hidden{N}", []).append(rr[N]["hidden"])
                    A.setdefault(f"n{n}:work{N}", []).append(rr[N]["work"])
                    A.setdefault(f"n{n}:kept{N}", []).append(rr[N]["kept_mean"] if rr[N]["mastered"] else min(rr[N]["kept_mean"], 0.99))
                A.setdefault(f"n{n}:conn32", []).append(rr[32]["connections"]); A.setdefault(f"n{n}:test_work32", []).append(rr[32]["test_work"])
                A.setdefault(f"n{n}:mastered_each", []).append(rr[32]["mastered"]); A.setdefault(f"n{n}:allkept32", []).append(rr[32]["all_kept"])
            print(f"n={n} {arm:28s} hidden 8/16/32 {np.median(A[f'n{n}:hidden8']):.0f}/{np.median(A[f'n{n}:hidden16']):.0f}/{np.median(A[f'n{n}:hidden32']):.0f} "
                  f"kept32 {np.mean(A[f'n{n}:kept32']):.4f} mastered {int(sum(A[f'n{n}:mastered_each']))}/10 work32 {np.median(A[f'n{n}:work32']):.2e} {time.time()-t0:.0f}s", flush=True)
        json.dump(dict(res=res), open("gr023_partial.json", "w"))
    j = protocol.judge(pred, res); print("verdict:", j["verdict"], [(p.get("measure"), p["verdict"], p.get("left"), p.get("right")) for p in j["parts"]])
    if not a.dry:
        protocol.report(EXP, res); json.dump(dict(res=res, detail=detail), open("gr023_results.json", "w"))


if __name__ == "__main__":
    main()

import sys, json, os
sys.path.insert(0, "/local/home/cmcol/projects/adaptive-intelligence/swarm")
import protocol
from ur import *
def ratios(fam, n, tag="easy_hard"):
    f = CACHE / f"ev_{fam}_{n}_{tag}.json"
    if not f.exists(): return None
    R = jload(f)["rows"]; S = sorted(R, key=int)
    return [R[s]["sh"]["compute"] / R[s]["sep"]["compute"] for s in S]
arms1 = {}
for fam in ["a_brackets", "b_disjoint", "b_overlap", "c_ops", "d_skills", "e_same_pair", "e_pairs"]:
    r = ratios(fam, 4)
    if r: arms1[fam] = dict(ratio_compute=r)
arms2 = {}
for fam in ["c_ops", "b_overlap", "e_pairs", "e_same_pair", "a_brackets", "d_skills"]:
    for n in [2, 4, 8, 16]:
        r = ratios(fam, n)
        if r: arms2[f"{fam}_{n}"] = dict(ratio_compute=r)
out = {}
out["ur001-relatedness-dial-four-tasks"] = {"arms": arms1}
out["ur002-more-tasks"] = {"arms": arms2}
u3 = jload(CACHE / "ur003_summary.json")
if u3:
    pos = {"mixed": ([0, 1, 2], [3, 4, 5], [6, 7]), "grouped": ([0, 3, 6], [1, 4, 7], [2, 5])}
    arms3 = {}
    for tag, (f, s2, t3) in pos.items():
        per = u3[tag]["per"]; seeds = [k for k in per if len(per[k]) == 8]
        for nm, idx in (("first", f), ("second", s2), ("third", t3)):
            arms3[f"{nm}_of_skill_{tag}"] = dict(stage_ratio=[float(np.mean([per[k][i][1] for i in idx if i < len(per[k])])) for k in seeds])
    out["ur003-mixed-curriculum"] = {"arms": arms3}
w = jload(CACHE / "ur004_within.json", None)
if w: out["ur004-cheap-predictor"] = {"arms": {"loss_ratio_after_20_steps": {"spearman_within_family": w}}}
u5 = jload(CACHE / "ur005_summary.json")
if u5:
    out["ur005-which-neurons"] = {"arms": {"a_brackets": {"mean_overlap": u5["a_brackets"]["js"]}, "a_brackets_chance": {"mean_overlap": u5["a_brackets"]["jrs"]},
                                          "c_ops": {"mean_overlap": u5["c_ops"]["js"]}, "c_ops_chance": {"mean_overlap": u5["c_ops"]["jrs"]}}}
notes = {"ur001-relatedness-dial-four-tasks": "e_pairs at 4 tasks not run unless listed; d_skills was rerun after fixing a bug (two tasks on one input block had no task selector, so they contradicted each other). Ratios are paired by seed (200-209).",
         "ur002-more-tasks": "b_overlap_8 and e_pairs_8 were not run (time; b_overlap at 4 tasks already cost 25 times separate). Those parts therefore have no data.",
         "ur003-mixed-curriculum": "stage_ratio = compute of the stage (new task plus lessons plus tests) divided by compute of the same task alone at its tuned size, same seed; averaged over the skills' first/second/third tasks.",
         "ur004-cheap-predictor": "Spearman correlations between loss ratio after 20 steps and stage cost ratio, one per family (families with at least 6 stages).",
         "ur005-which-neurons": "Hidden neurons switched off one at a time; relies if fraction right drops by 0.05 or more. Shared networks differ in size (a_brackets 64, c_ops 24)."}
for k, v in out.items():
    e = protocol.report(k, v, notes=notes[k], agent="unrelated"); print(k, e.get("verdict") if isinstance(e, dict) else e, e.get("judgement", "") if isinstance(e, dict) else "")

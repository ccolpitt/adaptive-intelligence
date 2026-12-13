import sys
sys.path.insert(0, "/local/home/cmcol/projects/adaptive-intelligence/swarm")
import protocol
HP = '{"all": {"lr_copy": 0.01, "lr_fresh_copy": 0.01, "n0_copy": 16, "window_copy": 1}, "frozen": {"lr_copy": 0.03, "lr_fresh_copy": 0.03}, "copy_related": {"frac": 0.5}, "copy_relsub": {"frac": 0.5}, "copy_related_fc": {"frac": 0.5}, "copy_frozenrel": {"lr_copy": 0.03, "lr_fresh_copy": 0.03}}'
C = dict(agent="copyadapt", representation="unrelated's family c_ops: different operations on the same two numbers (8 values each), one-hot, easy to hard by tuned separate cost; decide's blocks of tanh neurons", components={}, budget={"max_steps_per_stage": 4000, "core": "1"},
         source="swarm/ROUND9.md; ur001-ur006; d001; cp001", tasks=["c_ops 4/8/16 (OP16 order)"], script="growing_networks/work/copyadapt/crun.py", follows=["cp003-ladder-copy"],
         notes=("Same ledger as cp001. separate = fresh_w. copy_related as in cp004 (frac 0.5). Seeds 300-304 (five) at each of 4, 8 and 16 tasks; copy_allhidden only at 4 and 8 tasks. "
                "stage_steps_ratio = for each seed the median over tasks 2..n of (steps of the copy arm on that task) / (steps of fresh_w on the same task in the same order): below 1 means starting from copies helps, above 1 hurts."))
for n in (4, 8, 16):
    pass
protocol.register(dict(C, id="cp005-unrelated-copy",
    question="On different operations on the same numbers, does the copy arm stay near separate networks as tasks are added to 4, 8 and 16, and does starting from a copy of unrelated neurons help, hurt or do nothing against fresh neurons?",
    hypothesis="Nothing is disturbed, so every task is right on every seed and the ratio against separate networks stays flat from 4 to 16 tasks (within 1.3 times); but starting from copies of unrelated neurons does not speed up later tasks (steps ratio at least 0.9), so the ratio stays above 1.",
    prediction={"all": [{"measure": "ratio_sep", "arm": "copy_related_n16", "is": "<", "than_arm": "copy_related_n4", "times": 1.3},
                        {"measure": "ratio_sep", "arm": "copy_related_n16", "is": ">", "value": 1.0},
                        {"measure": "all_right", "arm": "copy_related_n16", "is": ">=", "value": 1.0, "stat": "min"},
                        {"measure": "all_right", "arm": "copy_related_n4", "is": ">=", "value": 1.0, "stat": "min"},
                        {"measure": "stage_steps_ratio", "arm": "copy_related_n16", "is": ">=", "value": 0.9},
                        {"measure": "ratio_sep", "arm": "copy_relsub_n16", "is": "<", "than_arm": "copy_relsub_n4", "times": 1.3},
                        {"measure": "stage_steps_ratio", "arm": "copy_relsub_n16", "is": ">=", "value": 0.9}]},
    seeds=list(range(300, 305)),
    command="cd growing_networks/work/copyadapt && for n in 4 8 16; do taskset -c 1 ../../../.venv/bin/python crun.py ops $n 300,301,302,303,304 s1,fresh_w,copy_related,copy_relsub,copy_related_fc,copy_frozenrel,copy_lastlayer unrel '" + HP + "'; done  (then report4.py)",
    arms={"fresh_w": "separate, every trick", "copy_related_n<k>": "copy_related at k tasks", "copy_relsub_n<k>": "copy only the relied-on neurons of the most related old task and read only those (plus fresh neurons)", "copy_related_fc": "same, fresh neurons read only own inputs", "copy_frozenrel": "read the related task's neurons frozen", "copy_lastlayer": "copy old answer blocks only", "copy_allhidden": "copy all old hidden neurons (4 and 8 tasks only)"}))
print("ok")

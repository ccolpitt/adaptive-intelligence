import sys
sys.path.insert(0, "/local/home/cmcol/projects/adaptive-intelligence/swarm")
import protocol
HP = '{"all": {"lr_copy": 0.01, "lr_fresh_copy": 0.01, "n0_copy": 16, "window_copy": 1}, "copy_relsub": {"frac": 0.5}}'
C = dict(agent="copyadapt", representation="as cp001 (B1..B4) and cp003 (the ladder)", components={}, budget={"max_steps_per_stage": 4000, "core": "1"}, source="cp003, cp004", tasks=["B1..B4; 16 rungs"], seeds=list(range(300, 310)),
         script="growing_networks/work/copyadapt/crun.py", follows=["cp003-ladder-copy", "cp004-copy-less"],
         notes="Added after cp003 and cp004 showed that reading the whole closure of the related task is what makes the ladder expensive (the closure grows along the chain of related tasks). relsub = copy the relied-on neurons of the most related old task (frac 0.5 on tuning seeds 100-102) and let the head and the fresh neurons read ONLY those copies, so stored memory is the copies plus the new task's own neurons. Same ledger as cp001.")
protocol.register(dict(C, id="cp006-copy-only-what-is-read",
    question="If a new task copies only the neurons the most related old task relies on and reads nothing else, does the copy arm get close to separate networks in memory and compute, on B1..B4 and on the whole ladder?",
    hypothesis="Memory falls to near separate networks (under 1.6 times), compute to under 3 times separate on B1..B4 and under 10 times on the ladder (against 54 for copy_related), every task right, but B3 is still no faster than about 0.9 of separate networks' steps because the relied-on neurons are too few.",
    prediction={"all": [{"measure": "memory_ratio", "arm": "relsub_nested", "is": "<", "value": 1.6},
                        {"measure": "ratio_sep", "arm": "relsub_nested", "is": "<", "value": 3.0},
                        {"measure": "all_right", "arm": "relsub_nested", "is": ">=", "value": 1.0, "stat": "min"},
                        {"measure": "ratio_sep", "arm": "relsub_ladder", "is": "<", "value": 10.0},
                        {"measure": "all_right", "arm": "relsub_ladder", "is": ">=", "value": 1.0, "stat": "min"},
                        {"measure": "b3_steps", "arm": "relsub_nested", "is": ">", "than_arm": "fresh_nested", "times": 0.7}]},
    command="cd growing_networks/work/copyadapt && taskset -c 1 ../../../.venv/bin/python crun.py nested 4 300,...,309 fresh_w,s1,copy_relsub relsub '" + HP + "'; the same for ladder 16 (then report5.py)",
    arms={"relsub_nested": "copy_relsub on B1..B4", "fresh_nested": "fresh_w on B1..B4", "relsub_ladder": "copy_relsub on the ladder", "fresh_ladder": "fresh_w on the ladder"}))
print("ok")

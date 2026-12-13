import sys
sys.path.insert(0, "/local/home/cmcol/projects/adaptive-intelligence/swarm")
import protocol
HP = '{"all": {"lr_copy": 0.01, "lr_fresh_copy": 0.01, "n0_copy": 16, "window_copy": 1}, "copy_relsub_hf": {"frac": 0.5}}'
protocol.register(dict(agent="copyadapt", representation="as cp001, cp003, cp005", components={}, budget={"max_steps_per_stage": 4000, "core": "1"}, source="cp005, cp006", tasks=["B1..B4; ladder; c_ops 4/8/16"],
    seeds=list(range(300, 310)), script="growing_networks/work/copyadapt/crun.py", follows=["cp005-unrelated-copy", "cp006-copy-only-what-is-read"],
    notes="In cp005 the copy arms use step size 0.01 for fresh neurons and head (tuned on B1..B4), while separate networks use 0.1. This arm gives the fresh neurons and the head 0.1 and the copies 0.01 (hf = high step size for fresh), to separate the effect of the step size from the effect of starting from copies. Seeds 300-309 on B1..B4 and the ladder; 300-304 on ops 4, 8, 16. Same ledger as cp001.",
    id="cp007-same-step-size-for-fresh-neurons",
    question="Is the slowdown of the copy arm on unrelated tasks (cp005) caused by starting from copies of unrelated neurons, or by its smaller step size for the fresh neurons?",
    hypothesis="Most of it is the step size: with fresh neurons and head at the step size separate networks use, later tasks on unrelated operations need at most 0.7 of the steps they needed at 0.01, but still more than separate networks (ratio at least 1.0), and the ratio of compute stays above 1.",
    prediction={"all": [{"measure": "stage_steps_ratio", "arm": "hf_ops16", "is": "<", "than_arm": "lo_ops16", "times": 0.7},
                        {"measure": "stage_steps_ratio", "arm": "hf_ops16", "is": ">=", "value": 1.0},
                        {"measure": "ratio_sep", "arm": "hf_ops16", "is": ">", "value": 1.0},
                        {"measure": "all_right", "arm": "hf_nested", "is": ">=", "value": 1.0, "stat": "min"}]},
    command="cd growing_networks/work/copyadapt && taskset -c 1 ../../../.venv/bin/python crun.py nested 4 300,...,309 copy_relsub_hf hf '" + HP + "'; ladder 16 likewise; ops 4, 8, 16 on seeds 300-304 with tag unrel (then report6.py)",
    arms={"lo_ops16": "cp005's copy_relsub (step size 0.01 everywhere)", "hf_ops16": "copy_relsub_hf (0.1 for fresh neurons and head, 0.01 for copies)", "hf_nested": "same on B1..B4"}))
print("ok")

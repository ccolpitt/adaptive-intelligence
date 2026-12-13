import sys
sys.path.insert(0, "/local/home/cmcol/projects/adaptive-intelligence/swarm")
import protocol
HP = '{"all": {"lr_copy": 0.01, "lr_fresh_copy": 0.01, "n0_copy": 16, "window_copy": 1}, "copy_relsub_hf_cc": {"frac": 0.5}}'
protocol.register(dict(agent="copyadapt", representation="as cp005", components={}, budget={"max_steps_per_stage": 4000, "core": "1"}, source="cp005, cp007", tasks=["c_ops 8/16; B1..B4; ladder"],
    seeds=list(range(300, 305)), script="growing_networks/work/copyadapt/crun.py", follows=["cp007-same-step-size-for-fresh-neurons"],
    notes="cp007's accounting showed that choosing (the ridge probe over every old task, and switching neurons off on 64 questions) is 24, 60 and 88 percent of the bill of copy_relsub_hf at 4, 8 and 16 unrelated tasks. This arm (cc = cheap choosing) probes only the four most recent tasks and switches neurons off on 16 questions; the probe's forward pass is charged only over those four tasks' networks. Seeds 300-304 on ops 8 and 16 and on B1..B4 and ladder (to see what cheaper choosing costs where relatedness matters). Same ledger as cp001.",
    id="cp008-cheaper-choosing",
    question="Is the rise of the copy arm's ratio against separate networks on unrelated tasks (2.7, 5.9, 18.8 at 4, 8, 16) caused by the cost of choosing what to copy, and does cheaper choosing keep it flat without hurting B1..B4 and the ladder?",
    hypothesis="Yes. With choosing limited to the four latest tasks, the ratio at 16 unrelated tasks falls below 6 and is less than twice the ratio at 8; B1..B4 stay right with compute within 1.3 times cp007's.",
    prediction={"all": [{"measure": "ratio_sep", "arm": "cc_ops16", "is": "<", "value": 6.0},
                        {"measure": "ratio_sep", "arm": "cc_ops16", "is": "<", "than_arm": "cc_ops8", "times": 2.0},
                        {"measure": "all_right", "arm": "cc_ops16", "is": ">=", "value": 1.0, "stat": "min"},
                        {"measure": "all_right", "arm": "cc_nested", "is": ">=", "value": 1.0, "stat": "min"},
                        {"measure": "ratio_sep", "arm": "cc_nested", "is": "<", "than_arm": "hf_nested", "times": 1.3}]},
    command="cd growing_networks/work/copyadapt && for n in 8 16; do taskset -c 1 ../../../.venv/bin/python crun.py ops $n 300,301,302,303,304 fresh_w,copy_relsub_hf_cc cc '" + HP + "'; done; nested 4 and ladder 16 likewise (then report7.py)",
    arms={"cc_ops8": "copy_relsub_hf_cc on 8 unrelated tasks", "cc_ops16": "same on 16", "cc_nested": "same on B1..B4", "hf_nested": "cp007's copy_relsub_hf on B1..B4"}))
print("ok")

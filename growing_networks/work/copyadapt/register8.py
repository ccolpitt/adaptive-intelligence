import sys
sys.path.insert(0, "/local/home/cmcol/projects/adaptive-intelligence/swarm")
import protocol
HP = '{"all": {"lr_copy": 0.01, "lr_fresh_copy": 0.01, "n0_copy": 16, "window_copy": 1}, "copy_relsub_hf_pc": {"frac": 0.5}, "copy_relsub_hf_cc_pc": {"frac": 0.5}}'
protocol.register(dict(agent="copyadapt", representation="as cp005", components={}, budget={"max_steps_per_stage": 4000, "core": "1"}, source="cp007, cp008", tasks=["c_ops 4/8/16; B1..B4; ladder"],
    seeds=list(range(300, 305)), script="growing_networks/work/copyadapt/crun.py", follows=["cp008-cheaper-choosing"],
    notes=("The earlier ledger (cp001 to cp008) charges every forward pass over the full closure of the blocks a copy reads, including old blocks that the copied neurons read through weights set to zero (columns masked off, because an earlier copy replaced them). "
           "Those blocks' outputs are never used, so a real implementation would skip them. _pc = prune charge: the forward pass over old neurons, the probe and the switching-off test are charged only over blocks reachable through non-zero columns (nothing else changes: same runs, same numbers of steps, same seeds). "
           "Runs are repeated, not recomputed, so a different ledger can be read against the same learner. Seeds 300-304 on ops 4, 8, 16; 300-304 on B1..B4 and the ladder."),
    id="cp009-charge-only-what-is-used",
    question="Is the rise of the copy arm's ratio on unrelated tasks (cp007: 2.7, 5.9, 18.8 at 4, 8, 16) partly an artifact of charging forward passes over old blocks whose outputs are never used?",
    hypothesis="Yes. Charging only used blocks, with cheap choosing, the ratio at 16 unrelated tasks falls below 6 and below 2 times the ratio at 8; B1..B4 and the ladder move by under 10 percent.",
    prediction={"all": [{"measure": "ratio_sep", "arm": "pc_cc_ops16", "is": "<", "value": 6.0},
                        {"measure": "ratio_sep", "arm": "pc_cc_ops16", "is": "<", "than_arm": "pc_cc_ops8", "times": 2.0},
                        {"measure": "all_right", "arm": "pc_cc_ops16", "is": ">=", "value": 1.0, "stat": "min"},
                        {"measure": "ratio_sep", "arm": "pc_cc_nested", "is": ">", "than_arm": "cc_nested", "times": 0.9},
                        {"measure": "ratio_sep", "arm": "pc_cc_ladder", "is": ">", "than_arm": "cc_ladder", "times": 0.9}]},
    command="cd growing_networks/work/copyadapt && for n in 4 8 16; do taskset -c 1 ../../../.venv/bin/python crun.py ops $n 300,301,302,303,304 fresh_w,copy_relsub_hf_pc,copy_relsub_hf_cc_pc pc '" + HP + "'; done; nested 4 and ladder 16 likewise (then report8.py)",
    arms={"pc_cc_ops8": "copy_relsub_hf_cc_pc on 8 unrelated tasks", "pc_cc_ops16": "same on 16", "cc_nested": "cp008's cheap-choosing arm, full-closure ledger", "pc_cc_nested": "same learner, pruned ledger"}))
print("ok")

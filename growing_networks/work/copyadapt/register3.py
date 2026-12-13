import sys
sys.path.insert(0, "/local/home/cmcol/projects/adaptive-intelligence/swarm")
import protocol
HP = '{"all": {"lr_copy": 0.01, "lr_fresh_copy": 0.01, "n0_copy": 16, "window_copy": 1}, "frozen": {"lr_copy": 0.03, "lr_fresh_copy": 0.03}, "copy_related": {"frac": 0.5}, "copy_related_fc": {"frac": 0.5}, "copy_frozenrel": {"lr_copy": 0.03, "lr_fresh_copy": 0.03}}'
C = dict(agent="copyadapt", representation="the 16 rungs of the task ladder in binary (growing_networks/work/tasks/r3_climb.py, as used by ladder16 and deepladder), decide's blocks of tanh neurons", components={}, budget={"max_steps_per_stage": 4000, "core": "1"},
         source="swarm/ROUND9.md; dl-001..dl-004; cp001", tasks=["copy", "not", "and", "or", "same", "different", "expr3", "equal", "less", "one_more", "add", "calc", "B1", "B2", "B3", "B4"],
         script="growing_networks/work/copyadapt/crun.py", follows=["cp001-brackets-four-arms", "cp004-copy-less"],
         notes=("Same ledger as cp001 (decide's). Separate = fresh_w (a fresh protected block per task, warm-up, growth), the same kind of neuron as the copy arm. The 0.65 figure of round eight is one open-weights network against tuned separate networks in deepladder's ledger; "
                "that reference is re-run on the same seeds in its own ledger (ladder_ref.py) and reported next to these ratios, because the two ledgers differ (deepladder's has direct input-to-answer links and tuned sizes). "
                "A warm head is used only when the old head beats a blank head (loss under ln 2) on the new task. Seeds 300-309; copy_allhidden and copy_lastnetr only on seeds 300-302 (about 80 s a run)."))
protocol.register(dict(C, id="cp003-ladder-copy",
    question="On the whole 16-task ladder, does the copy arm cost less than separate networks of the same kind of neuron (round eight's figure to beat was about 0.65 times), and are all tasks right with no lessons?",
    hypothesis="No. Copying only the neurons of the most related old task keeps every task right on every seed, but on the ladder most rungs are easy alone (25 steps) so every copied or read neuron is pure extra cost: the ratio against separate networks is above 1, and memory is more than 3 times separate. Copying all old neurons does not complete the ladder.",
    prediction={"all": [{"measure": "ratio_sep", "arm": "copy_related", "is": ">=", "value": 0.65},
                        {"measure": "ratio_sep", "arm": "copy_related", "is": ">", "value": 1.0},
                        {"measure": "all_right", "arm": "copy_related", "is": ">=", "value": 1.0, "stat": "min"},
                        {"measure": "memory_ratio", "arm": "copy_related", "is": ">", "value": 3.0},
                        {"measure": "b3_steps", "arm": "copy_related", "is": "<", "than_arm": "fresh_w", "times": 1.0}]},
    seeds=list(range(300, 310)),
    command="cd growing_networks/work/copyadapt && taskset -c 1 ../../../.venv/bin/python crun.py ladder 16 300,...,309 fresh_w,frozen,copy_frozenrel,copy_related,copy_related_fc lad '" + HP + "'  (then report3.py)",
    arms={"fresh_w": "separate, every trick", "copy_related": "copy the neurons the most related old task relies on, read only that task's neurons", "copy_frozenrel": "read the most related old task's neurons, frozen, no copies", "frozen": "read all old neurons frozen",
          "copy_allhidden": "copy all old hidden neurons (seeds 300-302 only)", "copy_lastnetr": "copy the last task's whole network (seeds 300-302 only)"}))
print("ok")

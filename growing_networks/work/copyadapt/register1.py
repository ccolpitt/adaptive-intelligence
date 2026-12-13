import sys
sys.path.insert(0, "/local/home/cmcol/projects/adaptive-intelligence/swarm")
import protocol
HP = '{"all": {"lr_copy": 0.01, "lr_fresh_copy": 0.01, "n0_copy": 16, "window_copy": 1}, "frozen": {"lr_copy": 0.03, "lr_fresh_copy": 0.03}, "copy_allmerge": {"eps": 0.5}}'
C = dict(agent="copyadapt", representation="decide's blocks of tanh neurons (cdl.py: copy of decide/dl.py with a column mask), one private answer block per task, bracket tasks B1..B4 of round three, cross-entropy, Adam full batch",
         components={}, budget={"max_steps_per_stage": 4000, "core": "1"},
         source="swarm/ROUND9.md; swarm/agents/copyadapt/brief.md; d001-d006; K1",
         tasks=["B1", "B2", "B3", "B4"],
         notes=("Compute = decide's ledger: a training step on q questions costs 3 x connections x q, a test connections x q; failed attempts, the 10-step warm-up on 32 questions, "
                "growth, the one forward pass over old neurons, and any choosing (ridge probe, switching neurons off) are counted. Memory = stored numbers (connections) of all blocks including the originals. "
                "separate (fresh_w) = a fresh protected block per task with the same warm-up and growth (every trick). open = round seven/eight's shared network with lessons (teach_sequence, N=64, lr 0.03, "
                "tuned by earlier agents). frozen = read frozen old neurons plus 16 fresh, new head starts as the most related old head. copy_* = changeable copies of old neurons, originals frozen, same warm head. "
                "Copy settings (lr 0.01 for copies and fresh neurons, 16 fresh neurons, grow when loss stalls) chosen on tuning seeds 100-102; test seeds 300-309."))
protocol.register(dict(C, id="cp001-brackets-four-arms",
    question="On B1..B4, does a new task that starts from its own changeable copy of ALL old neurons learn as fast as with open weights, with old tasks untouched, and what does it cost in compute and memory?",
    hypothesis="Copy-all reaches B3 in about as many steps as open weights (within 1.5 times), every task is right on every seed with no lessons, but because every step also trains the copies, total compute stays above separate networks and above open weights, and memory is at least three times separate networks.",
    prediction={"all": [{"measure": "b3_steps", "arm": "copy_all", "is": "<", "than_arm": "open", "times": 1.5},
                        {"measure": "all_right", "arm": "copy_all", "is": ">=", "value": 1.0, "stat": "min"},
                        {"measure": "ratio_sep", "arm": "copy_all", "is": ">", "value": 1.0},
                        {"measure": "ratio_sep", "arm": "copy_all", "is": ">", "than_arm": "open", "times": 1.0},
                        {"measure": "memory_ratio", "arm": "copy_all", "is": ">", "value": 3.0},
                        {"measure": "b3_steps", "arm": "copy_all", "is": "<", "than_arm": "frozen", "times": 1.0}]},
    seeds=list(range(300, 310)),
    command="cd growing_networks/work/copyadapt && taskset -c 1 ../../../.venv/bin/python crun.py nested 4 300,301,...,309 s1,fresh_w,shared,frozen,copy_all,copy_allhidden,copy_lastnet,copy_allmerge main '" + HP + "'  (then report1.py)",
    script="growing_networks/work/copyadapt/crun.py",
    arms={"open": "weights left open with lessons (shared network N=64)", "frozen": "frozen old neurons read, 16 fresh, warm head", "copy_all": "changeable copy of all old neurons (blocks of every kind) plus 16 fresh, originals frozen, warm head",
          "separate": "fresh_w: fresh protected block per task with warm-up and growth"}))
protocol.register(dict(C, id="cp002-reuse-or-warm-start",
    question="Is the copy arm's gain on B3 and B4 due to reusing what B1 and B2 taught, or only to starting from a trained, larger network?",
    hypothesis="With B1 and B2 learned on shuffled answers (answers permuted over questions, so their neurons carry no meaning for B3), copy-all needs at least 1.5 times the B3 steps it needs after the real B1 and B2.",
    prediction={"all": [{"measure": "b3_steps", "arm": "copy_all_shuffled_rows", "is": ">", "than_arm": "copy_all_real", "times": 1.5},
                        {"measure": "b3_steps", "arm": "copy_all_shuffled_values", "is": ">", "than_arm": "copy_all_real", "times": 1.0}]},
    seeds=list(range(300, 310)),
    command="cd growing_networks/work/copyadapt && taskset -c 1 ../../../.venv/bin/python crun.py shuf 4 300,...,309 fresh_w,copy_all main '" + HP + "' ; the same with shufv (then report1.py)",
    script="growing_networks/work/copyadapt/crun.py",
    arms={"copy_all_real": "cp001's copy_all on B1..B4", "copy_all_shuffled_rows": "B1 and B2 trained on answers shuffled over questions, then real B3 and B4", "copy_all_shuffled_values": "B1 and B2 with the 13 answer values permuted among the answer nodes"}))
print("ok")

import sys
sys.path.insert(0, "/local/home/cmcol/projects/adaptive-intelligence/swarm")
import protocol
protocol.register(dict(agent="decide", id="d006-choose-cheap-read-of-old-answers",
    question="When tasks truly build on earlier answers (a chain of eight nested tasks), does a learner that may read old answer neurons, with no new neurons at first, beat separate networks, and what does that option cost on tasks that do not build on each other?",
    hypothesis="Reading the frozen answer neurons of earlier tasks and adding neurons only when stuck costs under half of separate networks on the eight-task chain. The short trial cannot tell nested from unrelated tasks, so on four and eight different operations the same rule costs more than the fresh-only learner.",
    prediction={"all": [{"measure": "ratio_s1", "arm": "b0_chain8", "is": "<", "value": 0.5},
                        {"measure": "ratio_s1", "arm": "b0_ops8", "is": ">", "than_arm": "fresh_ops8", "times": 1.0},
                        {"measure": "ratio_s1", "arm": "b0_mixed8", "is": ">", "than_arm": "fresh_mixed8", "times": 1.0}]},
    arms={"b0_*": "rule b0: trial between fresh neurons (16) and reading the frozen answer neurons of all old tasks with 0 new neurons, reuse only if its loss fall per work is 1.5 times better, a reuse attempt is abandoned after 400 steps; fresh neurons grown by the stall rule", "fresh_*": "fresh_w, separate everything"},
    representation="as d001", components={}, seeds=list(range(200, 210)), budget={"max_steps_per_stage": 4000, "core": "0"},
    command="cd growing_networks/work/decide && ./chain4.sh", script="growing_networks/work/decide/run_main.py", tasks=["see arms"], source="d002 finding; sweep4.py on tuning seeds 100-102 (not on test seeds)",
    notes="Registered after the runs were started but before their results were read; the design (ans0 option, margin 1.5, cap 400) was chosen on tuning seeds 100-102 after rule b, as registered in d002, failed to pick reuse on the chain."))
print("ok")

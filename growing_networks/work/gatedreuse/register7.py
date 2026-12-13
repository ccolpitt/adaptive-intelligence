import sys
sys.path.insert(0, "/local/home/cmcol/projects/adaptive-intelligence/swarm")
import protocol
protocol.register(dict(agent="gatedreuse", id="gr007-price-fresh-neurons-too",
    question="If fresh neurons of the new task also sit behind hard gates and cost more per open gate (0.1) than an old neuron (0.02), does one setting stay at or below separate networks on the chain, different operations and mixed tasks?",
    hypothesis="Pricing fresh neurons above old ones lets the chain close its fresh neurons and read old answers (chain below 0.6 times separate networks), while on different operations the old gates stay closed and fresh neurons stay open (below 1).",
    prediction={"all": [{"measure": "ratio_s1", "arm": "P_chain8", "is": "<", "value": 0.6},
                        {"measure": "ratio_s1", "arm": "P_ops8", "is": "<", "value": 1.0},
                        {"measure": "ratio_s1", "arm": "P_mixed8", "is": "<", "value": 1.0},
                        {"measure": "ratio_s1", "arm": "P_nested4", "is": "<", "value": 1.0}]},
    arms={"P_<family>": "answers only; old gates cost 0.02 each, fresh neurons cost 0.1 each; gates screened on a 60-step warm-up on 32 questions; if the attempt is not right after 150 steps, reopen everything without a price on fresh neurons and start again (both attempts charged)"},
    representation="decide's families: one-hot number slots, bracket and logic inputs; blocks of tanh neurons, log loss, Adam, full batch",
    components={}, seeds=list(range(200, 210)), budget={"max_steps_per_task": 4000, "core": "0"},
    command="cd growing_networks/work/gatedreuse && taskset -c 0 ../../../.venv/bin/python run2.py FAM N 200,...,209 'af@0.02@{...}' main2  (see main2.sh)",
    script="growing_networks/work/gatedreuse/gr2.py", source="swarm/ROUND9.md; gr001-gr006 (this agent)", tasks=["see arms"],
    notes="Added after the first six experiments were reported: settings (lam 0.02, fresh-neuron price 0.1, warm-up 60 steps, fallback 150) were chosen on tuning seeds 100-102 where the chain gave 0.36-0.39 and operations 5-7. Test seeds 200-209."))
print("registered")

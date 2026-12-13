import sys
sys.path.insert(0, "/local/home/cmcol/projects/adaptive-intelligence/swarm")
import protocol
C = dict(agent="gatedreuse",
         representation="decide's families: one-hot number slots, bracket and logic inputs; blocks of tanh neurons, one answer neuron per value, log loss, Adam, full batch",
         components={}, seeds=list(range(200, 210)), budget={"max_steps_per_task": 4000, "core": "0"},
         command="cd growing_networks/work/gatedreuse && taskset -c 0 ../../../.venv/bin/python run.py FAM N 200,...,209 VARIANTS main  (then report.py)",
         script="growing_networks/work/gatedreuse/gr.py", source="swarm/ROUND9.md; d001-d006; exp-117 (hard gates)",
         tasks=["see arms"],
         notes=("Gated reader = a new task's block reads every old neuron through one hard gate (forward value exactly 0 or 1, gradient through a sigmoid), loss = log loss + lam x number of open gates, old neurons frozen. "
                "Arms: A = answer neurons only, lam 0.002; A2 = answers only, lam 0.008; B = answers only, lam 0.03 (gates start half open, screened on the 32-question warm-up, 25 steps, closed gates then not computed); "
                "H = hidden and answer neurons, lam 0.002; H3 = hidden and answer, lam 0.03; AC = answers only, gates start closed, lam 0.002, no screen. Compute = decide's count (3 x connections x questions per step, test = connections x questions, warm-up, "
                "forward pass over the old neurons read, growth and failed attempts all counted). S1 = separate one-hidden-layer networks tuned per task (decide). fresh_w = separate fresh neurons with warm-up and growth. "
                "Settings chosen on tuning seeds 100-102 (logs tune*.log); test seeds 200-209."))
fams = ["chain8", "ops8", "mixed8", "nested4"]
protocol.register(dict(C, id="gr001-gates-open-by-family",
    question="Without being told which tasks are related, does a gated reader leave more of the old answer neurons open on the chain of nested tasks than on different operations?",
    hypothesis="Gates stay open where old answers help (chain) and close where they do not (different operations), so the share of old answer neurons left open per later task is higher on the chain.",
    prediction={"all": [{"measure": "open_share", "arm": "A_chain8", "is": ">", "than_arm": "A_ops8", "times": 1.5},
                        {"measure": "open_share", "arm": "A2_chain8", "is": ">", "than_arm": "A2_ops8", "times": 1.5},
                        {"measure": "open_share", "arm": "B_chain8", "is": ">", "than_arm": "B_ops8", "times": 1.5}]},
    arms={"<cfg>_<family>": "open gates / old answer neurons readable, mean over the later tasks of a run"}))
protocol.register(dict(C, id="gr002-ratio-low-cost-per-gate",
    question="With a small cost per open gate (0.002), is the gated reader at or below separate networks (S1) on the chain, different operations, mixed tasks and nested brackets?",
    hypothesis="A small cost keeps the helpful gates open (chain well below 1) and the closed ones keep the other families near the cost of fresh neurons.",
    prediction={"all": [{"measure": "ratio_s1", "arm": f"A_{f}", "is": "<", "value": 1.0} for f in fams]},
    arms={"A_<family>": "answers only, lam 0.002"}))
protocol.register(dict(C, id="gr003-ratio-high-cost-per-gate",
    question="With a larger cost per open gate (0.03), is the gated reader at or below separate networks (S1) on all four families?",
    hypothesis="A larger cost closes the unhelpful gates on different operations and mixed tasks while the chain still pays.",
    prediction={"all": [{"measure": "ratio_s1", "arm": f"B_{f}", "is": "<", "value": 1.0} for f in fams]},
    arms={"B_<family>": "answers only, lam 0.03"}))
protocol.register(dict(C, id="gr004-no-single-cost-works",
    question="Is there one cost per gate (0.002, 0.008, 0.03) for which, on the same seed, the largest of the four family ratios (chain, operations, mixed, nested) is below 1?",
    hypothesis="No: tuning seeds showed the cost that keeps the chain gates open leaves the operations gates open, and the cost that closes them closes the chain gates too. So for every cost the median over seeds of the worst family ratio is above 1.",
    prediction={"all": [{"measure": "worst_family_ratio_s1", "arm": a, "is": ">", "value": 1.0} for a in ("A", "A2", "B")]},
    arms={"A": "lam 0.002", "A2": "lam 0.008", "B": "lam 0.03"}))
protocol.register(dict(C, id="gr005-against-best-fixed-way",
    question="How close does the best gated setting for each family come to the best of the three fixed ways (fresh neurons with warm-up; reading old answers; reading old answers with a cheap trial) chosen after the fact for that family?",
    hypothesis="Within 1.25 times the best fixed way on every family, with the setting itself chosen after the fact among A, A2, B, H, H3, AC.",
    prediction={"all": [{"measure": "ratio_to_best_fixed", "arm": f, "is": "<", "value": 1.25} for f in fams]},
    arms={f: "ratio of the (after-the-fact best gated setting's) compute to the best fixed way's compute, same seed" for f in fams}))
protocol.register(dict(C, id="gr006-hidden-neurons-nested-brackets",
    question="Does letting the new task read old hidden neurons as well as old answer neurons make the nested bracket tasks (B1 to B4) cheaper than reading answers only?",
    hypothesis="Yes, at the same cost per gate: H is below 0.9 times A and below fresh neurons with warm-up on nested 4.",
    prediction={"all": [{"measure": "ratio_s1", "arm": "H_nested4", "is": "<", "than_arm": "A_nested4", "times": 0.9},
                        {"measure": "ratio_s1", "arm": "H_nested4", "is": "<", "than_arm": "fresh_w_nested4", "times": 1.0}]},
    arms={"H_nested4": "hidden and answer neurons, lam 0.002", "A_nested4": "answers only, lam 0.002", "fresh_w_nested4": "fresh neurons with warm-up"}))
print("registered")

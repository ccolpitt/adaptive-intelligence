import sys
sys.path.insert(0, "/local/home/cmcol/projects/adaptive-intelligence/swarm")
import protocol
C = dict(agent="decide", representation="one-hot number slots and bracket/logic inputs of round seven's `unrelated` families; one hidden layer of tanh neurons per block, answer node per value, cross-entropy, Adam, full batch",
         components={}, seeds=list(range(200, 210)), budget={"max_steps_per_stage": 4000, "core": "0"},
         command="cd growing_networks/work/decide && taskset -c 0 ../../../.venv/bin/python run_main.py FAM N  (then agg.py main)",
         script="growing_networks/work/decide/run_main.py", source="swarm/ROUND8.md; ur001-ur005; r001-r005",
         tasks=["see arms"],
         notes="Ratio = learner compute / compute of separate networks, same seed, same ledger (3 x connections x questions per step, connections x questions per test, failed attempts, trials and growth counted). S1 = one hidden layer per task, size and step size tuned on seeds 100-103, only the final run charged. S7 = round seven's tuned two-layer separate networks (only where tuned). Tuning seeds 100-103, test seeds 200-209.")
protocol.register(dict(C, id="d001-two-extremes-one-code-base",
    question="Measured on the same count, how do share-everything (round seven's open-weights learner) and separate-everything (fresh protected neurons per task) compare with round seven's separate networks?",
    hypothesis="Share-everything is below 1 for nested tasks and far above 1 for different operations, rising with tasks. Separate-everything with growth and freezing stays near separate networks whatever the tasks.",
    prediction={"all": [{"measure": "ratio_s7", "arm": "shared_nested4", "is": "<", "value": 1.0},
                        {"measure": "ratio_s7", "arm": "shared_ops4", "is": ">", "value": 2.0},
                        {"measure": "ratio_s7", "arm": "shared_ops8", "is": ">", "than_arm": "shared_ops4", "times": 1.5},
                        {"measure": "ratio_s7", "arm": "fresh_ops4", "is": "<", "value": 1.5},
                        {"measure": "ratio_s7", "arm": "fresh_ops8", "is": "<", "value": 1.5}]},
    arms={"shared_*": "round seven's learner (teach_sequence, tuned size)", "fresh_*": "separate everything: a fresh block per task grown by the stall rule, frozen afterwards, private answer weights, short warm-up trial"}))
protocol.register(dict(C, id="d002-hybrid-ratio-as-tasks-added",
    question="Does a learner that chooses per task between reusing old neurons and taking fresh protected ones stay at or below separate networks for nested, unrelated and mixed tasks, and is the ratio flat as tasks are added?",
    hypothesis="The choosing learner (b: short trial of each option, judged by loss fall per work) costs no more than separate networks (S1) on every family at 4 and 8 tasks, and its ratio at 16 tasks is within 10 percent of its ratio at 4.",
    prediction={"all": [{"measure": "ratio_s1", "arm": "b_ops8", "is": "<", "value": 1.0},
                        {"measure": "ratio_s1", "arm": "b_nested4", "is": "<", "value": 1.0},
                        {"measure": "ratio_s1", "arm": "b_mixed8", "is": "<", "value": 1.0},
                        {"measure": "ratio_s1", "arm": "b_ops16", "is": "<", "than_arm": "b_ops4", "times": 1.1},
                        {"measure": "ratio_s1", "arm": "b_mixed16", "is": "<", "than_arm": "b_mixed4", "times": 1.1}]},
    arms={"b_<family><n>": "rule b at n tasks (families ops, nested, mixed)"}))
protocol.register(dict(C, id="d003-what-did-it-choose",
    question="Without being told which tasks are nested, does rule b read more old neurons on nested tasks than on unrelated ones?",
    hypothesis="Reuse is chosen more often for nested tasks than for different operations.",
    prediction={"measure": "share_of_stages_reusing", "arm": "b_nested4", "is": ">", "than_arm": "b_ops4", "times": 1.0},
    arms={"b_nested4": "B1..B4", "b_ops4": "four operations on the same two numbers"}))
protocol.register(dict(C, id="d004-cost-per-question-and-memory",
    question="After learning, is the per-question cost and the stored numbers of rule b at most those of separate networks?",
    hypothesis="Because a task reading nothing old computes only its own block, per-question cost and memory are at most 1.1 times S1 for ops 8 and mixed 8.",
    prediction={"all": [{"measure": "per_question_ratio", "arm": "b_ops8", "is": "<", "value": 1.1},
                        {"measure": "memory_ratio", "arm": "b_ops8", "is": "<", "value": 1.1},
                        {"measure": "per_question_ratio", "arm": "b_mixed8", "is": "<", "value": 1.1},
                        {"measure": "memory_ratio", "arm": "b_mixed8", "is": "<", "value": 1.1}]},
    arms={"b_ops8": "rule b, 8 operations", "b_mixed8": "rule b, mixed 8"}))
protocol.register(dict(C, id="d005-freezing-against-lessons",
    question="Replacing freezing by lessons with old weights left open, which costs less?",
    hypothesis="Freezing costs less than lessons (open) on nested and mixed families, because lessons pay for tests and lessons on every old task.",
    prediction={"all": [{"measure": "ratio_s1", "arm": "open_nested4", "is": ">", "than_arm": "b_nested4", "times": 1.0},
                        {"measure": "ratio_s1", "arm": "open_mixed8", "is": ">", "than_arm": "b_mixed8", "times": 1.0}]},
    arms={"open_*": "new block reads everything old, old weights open, lessons on slipped old tasks, no switch", "b_*": "rule b (frozen)"}))
print("ok")

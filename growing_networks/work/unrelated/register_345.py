import sys
sys.path.insert(0, "/local/home/cmcol/projects/adaptive-intelligence/swarm")
import protocol
COMMON = dict(agent="unrelated", representation="as ur001", components={}, budget={"max_steps_per_stage": 4000, "core": "1"}, tasks=["see arms"], source="brief round seven")
protocol.register(dict(COMMON, id="ur003-mixed-curriculum", seeds=list(range(200, 210)),
    question="After other skills came in between, is the second task of a skill cheaper to teach than the first?",
    hypothesis="Tasks of one skill share an input block and an answer family, so a second number-relation or logic task should reuse some of what the first built even after another skill came between. The cost of a stage is measured as its compute divided by the compute of the same task alone at its own tuned size.",
    prediction={"all": [{"measure": "stage_ratio", "arm": "second_of_skill_mixed", "is": "<", "than_arm": "first_of_skill_mixed", "times": 1.0},
                        {"measure": "stage_ratio", "arm": "second_of_skill_mixed", "is": "<", "than_arm": "second_of_skill_grouped", "times": 1.0}]},
    arms={"first_of_skill_mixed": "order R_add, L_parity6, B1, R_max, L_xor_and_or, B2, R_absdiff, L_dnf; mean over the first R, L and B task", "second_of_skill_mixed": "mean over the second R, L and B task (R_max, L_xor_and_or, B2)",
          "first_of_skill_grouped": "order R_add, R_max, R_absdiff, L_*, B1, B2: the first of each skill", "second_of_skill_grouped": "the second of each skill, taught right after the first"},
    command="taskset -c 1 .venv/bin/python growing_networks/work/unrelated/ur003_mixed.py", script="growing_networks/work/unrelated/ur003_mixed.py",
    notes="Shared size and step size tuned on seeds 100-103 per order; measured on 200-209."))
protocol.register(dict(COMMON, id="ur004-cheap-predictor", seeds=list(range(300, 310)),
    question="Can the loss on task B after 20 training steps on B, on the network so far against a fresh network of the same size, predict how much B costs in sequence against alone?",
    hypothesis="If B reuses what the network has, its loss falls faster there than on a fresh network, and the stage then costs less. The rank correlation between the loss ratio and the stage cost ratio should be clearly positive within each family.",
    prediction={"all": [{"measure": "spearman_within_family", "arm": "loss_ratio_after_20_steps", "is": ">=", "value": 0.3}]},
    arms={"loss_ratio_after_20_steps": "loss on B after 20 steps from the current network divided by the same from a fresh network (same size); one rank correlation per family (a_brackets, c_ops 8, b_overlap 8, e_pairs 8, e_same_pair 8, d_mixed 8), stages 2 onward"},
    command="taskset -c 1 .venv/bin/python growing_networks/work/unrelated/ur004_predict.py", script="growing_networks/work/unrelated/ur004_predict.py",
    notes="Median over the six families of the within-family Spearman correlation."))
protocol.register(dict(COMMON, id="ur005-which-neurons", seeds=list(range(300, 310)),
    question="In a family that pays (nested) and one that does not (different operations), which hidden neurons does each task rely on, and how much do tasks overlap?",
    hypothesis="In the nested family later tasks rely on the neurons earlier tasks use, so overlap is above the chance level for sets of the same sizes. In the different-operations family overlap is no higher than chance.",
    prediction={"all": [{"measure": "mean_overlap", "arm": "a_brackets", "is": ">", "than_arm": "a_brackets_chance", "times": 1.2},
                        {"measure": "mean_overlap", "arm": "c_ops", "is": "<", "than_arm": "c_ops_chance", "times": 1.2}]},
    arms={"a_brackets": "overlap (intersection over union of the sets of neurons each task relies on), mean over task pairs", "a_brackets_chance": "same with random sets of the same sizes", "c_ops": "as a_brackets for the 4 operations", "c_ops_chance": "chance level"},
    command="taskset -c 1 .venv/bin/python growing_networks/work/unrelated/ur005_firing.py", script="growing_networks/work/unrelated/ur005_firing.py",
    notes="A task relies on a neuron if switching that neuron off alone lowers the task's fraction of fully right questions by at least 0.05."))
print("ok")

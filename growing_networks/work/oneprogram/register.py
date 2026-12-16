import sys
sys.dont_write_bytecode = True
sys.path.insert(0, "/local/home/cmcol/projects/adaptive-intelligence/swarm")
import protocol
REP = ("bank tasks; question = thermometer code of each field in its own block (unused positions 0); instruction = word counts of the task's "
       "written sentence (bank Spec.doc) on instruction input neurons; one shared answer neuron per answer word (no, yes, each whole number); "
       "see growing_networks/work/oneprogram/op.py")
C = dict(agent="oneprogram", representation=REP, components=protocol.component_versions(), script="growing_networks/work/oneprogram/exp.py",
         follows=["nh002-one-program-brackets"])
PIL = (" Before registering, the program was run on pilot seed 12490 only (never reported): two bugs were fixed there (unused input positions "
       "were -1 and saturated the neurons; a newly grown neuron closed the task's other neurons). No setting was tuned on results; the settings "
       "are those of op.py HP, copied from nohands and joinsmall. The pilot showed the brackets learning compute ratio near 4, so the brackets "
       "prediction was written after seeing one pilot run.")
ARMS = {"full": "the whole program: quick test of when to share, own choice of next task, practice of slipped tasks, switches set by neurons, growth, give-up, removal",
        "no_quick_test": "every new task opens every existing neuron (always share)", "never_share": "every new task gets its own new neurons",
        "given_order": "tasks taken in menu order, not chosen", "no_practice": "slipped old tasks are not practised",
        "no_switches": "the instruction is ordinary extra inputs and every neuron is always on", "sep": "one separate network per task, same rules, given only the inputs and answer neurons its task uses"}
w = sys.argv[1]
if w == "brackets":
    protocol.register(dict(C, id="op001-one-program-brackets", seeds=list(range(12400, 12410)), tasks=["B1", "B2", "B3", "B4"],
        question="Do the quick test of when to share (P1), the self-run learner (P2) and switches set by neurons from a written instruction (P3), joined in one PyTorch module and one loop under the rule of no outside hands, learn all four bracket tasks, and what are the learning compute ratio (formula and seconds), the memory ratio and the exposures against separate networks given the same rules?",
        hypothesis="Finding P1 got 0.85 to 0.88 times the cheapest separate networks, but with a per-task answer head picked by the program. Finding P4's rule-abiding program cost 2.1 times separate networks in seconds. With shared answer neurons and switches computed from the instruction, the program learns every task, and its learning compute ratio is above 2 by formula (it pays for computing all neurons in training, all input positions and the quick tests). The trained network reloads with identical answers." + PIL,
        prediction={"all": [{"measure": "all_right", "arm": "full", "is": ">=", "value": 1.0, "stat": "min"},
                            {"measure": "learn_ratio_formula", "arm": "full", "is": ">", "value": 2.0},
                            {"measure": "reload_identical", "arm": "full", "is": ">=", "value": 1.0, "stat": "min"}]},
        arms=ARMS, budget="3000 steps per task, at most 400 neurons", command="growing_networks/work/oneprogram/run.sh brackets 12400,...,12409"))
if w == "ladder":
    protocol.register(dict(C, id="op002-one-program-ladder16", seeds=list(range(12410, 12420)),
        tasks=["copy", "not", "and", "or", "same", "different", "and_then_or", "n_equal", "n_less", "n_plus_one_check", "n_add", "c_all_ops", "B1", "B2", "B3", "B4"],
        question="On the 16-task ladder, taken from the task bank, does the one program learn all 16 tasks, and what are its three ratios and its exposures against 16 separate networks given the same rules?",
        hypothesis="Round eleven's self-paced learner (P2) learned the ladder with a per-task answer head picked by the program. With one shared answer layer and switches from written instructions, the program still learns all 16 on most runs (at least 8 of 10), and the learning compute ratio by formula is above 2." + PIL,
        prediction={"all": [{"measure": "all_right", "arm": "full", "is": ">=", "value": 0.8, "stat": "mean"},
                            {"measure": "learn_ratio_formula", "arm": "full", "is": ">", "value": 2.0}]},
        arms=ARMS, budget="3000 steps per task, at most 400 neurons", command="growing_networks/work/oneprogram/run.sh ladder 12410,...,12419"))
if w == "chain":
    protocol.register(dict(C, id="op003-one-program-counting-chain", seeds=list(range(12420, 12430)),
        tasks=["count2", "count3", "count4", "count5", "count6", "half6"],
        question="On a chain of six task-bank tasks where each builds on the one before (count how many of 2, 3, 4, 5, 6 switches are on; then: are at least half of 6 on), does sharing in the one program cut the exposures to learn, against separate networks, and does teaching the chain in its own order need fewer exposures than the same tasks in a shuffled order?",
        hypothesis="Each counting task builds on the one before (wiki/The task bank.md), so neurons that count fewer switches should be reusable. The full program needs fewer than 0.8 times the exposures of separate networks (sum over tasks of showings times questions, for the new task only), and the given chain order needs fewer exposures than a shuffled given order (registered with op004).",
        prediction={"measure": "expo_ratio", "arm": "full", "is": "<", "value": 0.8},
        arms=ARMS, budget="3000 steps per task", command="growing_networks/work/oneprogram/run.sh chain 12420,...,12429"))
if w == "chain_shuffled":
    protocol.register(dict(C, id="op004-chain-order-vs-shuffled", seeds=list(range(12420, 12430)),
        tasks=["count2", "count3", "count4", "count5", "count6", "half6"],
        question="With the order given (not chosen by the learner), do the six counting tasks need fewer exposures in their chain order than in a shuffled order?",
        hypothesis="If earlier counting tasks are reused by later ones, the chain order gives each task a head start, so the shuffled order needs more than 1.2 times the exposures of the chain order (median over 10 runs, same seeds, the shuffled order drawn from each seed).",
        prediction={"measure": "expo_new", "arm": "shuffled", "is": ">", "than_arm": "chain_order", "times": 1.2},
        arms={"chain_order": "given order count2..count6, half6 (arm given_order of op003)", "shuffled": "given order, a random permutation per seed"},
        budget="3000 steps per task", command="growing_networks/work/oneprogram/run.sh chain_shuffled 12420,...,12429"))
if w == "ablate":
    protocol.register(dict(C, id="op005-pieces-taken-out", seeds=list(range(12400, 12420)), tasks=["brackets (12400-12409)", "ladder (12410-12419)"],
        question="What is each piece of the one program worth? Each arm takes out one piece (quick test, own order, practice, switches) on the brackets and the ladder runs of op001 and op002.",
        hypothesis="The quick test is what keeps sharing from disturbing old tasks: taking it out (always share) raises the learning compute by formula on the ladder by more than 1.2 times. Taking out the switches makes every neuron run for every task, so the answering cost per question (switches computed once per task) on the ladder is more than 2 times the full program's.",
        prediction={"all": [{"measure": "ladder_learn_formula", "arm": "no_quick_test", "is": ">", "than_arm": "full", "times": 1.2},
                            {"measure": "ladder_answer_amort", "arm": "no_switches", "is": ">", "than_arm": "full", "times": 2.0}]},
        arms=ARMS, budget="as op001, op002", command="same runs as op001 and op002"))
print("registered", w)
if w == "skip":
    protocol.register(dict(C, id="op006-train-only-open-neurons", seeds=list(range(12400, 12420)), tasks=["brackets (12400-12409)", "ladder (12410-12419)"],
        script="growing_networks/work/oneprogram/exp6.py",
        question="The one program computes every neuron during learning, even those the switches close for every question in the batch. If learning computes only the neurons open for at least one question of the batch (a change to the code, not to any rule), how much do the learning compute by formula and the measured seconds fall on the ladder?",
        hypothesis="On the ladder of op002 a task keeps open about a fifth of the neurons (median open share 0.19), so the formula count of learning falls to under 0.6 times that of the unchanged program, and the measured seconds fall too (under 0.9 times), because PyTorch then multiplies smaller matrices. The answers learned can differ (indexing changes rounding) but every task is still learned. The ledger of both arms in this run also charges the switches once per distinct instruction in a batch.",
        prediction={"all": [{"measure": "ladder_ledger", "arm": "train_skip", "is": "<", "than_arm": "full", "times": 0.6},
                            {"measure": "ladder_seconds", "arm": "train_skip", "is": "<", "than_arm": "full", "times": 0.9},
                            {"measure": "ladder_all_right", "arm": "train_skip", "is": ">=", "value": 0.8, "stat": "mean"}]},
        arms={"full": "op.py as in op002 (ledger: switches charged per instruction in the batch)", "train_skip": "the same, learning computes only neurons open for the batch"},
        budget="as op002", command="growing_networks/work/oneprogram/run6.sh"))
    print("registered skip")
if w == "diag":
    protocol.register(dict(C, id="op007-sharing-and-durability", seeds=list(range(12430, 12440)), tasks=["brackets", "ladder", "chain"],
        script="growing_networks/work/oneprogram/exp7.py",
        question="In the one program, which tasks does the quick test send to share, how often do old tasks slip, and how durable is learning when there is no practice (durability = share of an old task's questions still right after the later tasks, wiki/Formal definitions.md 2a)?",
        hypothesis="In op002 taking out practice made the learner give up most tasks, because its own test of 'learned' also asks that old tasks are still right, so that arm mixed two things. Here a cleaner arm takes out practice and counts a task learned when its own questions are right. When tasks share neurons, later tasks disturb earlier ones: on the ladder the mean durability over all 16 tasks at the end is below 0.9 without practice, and with no sharing at all (never_share_newonly) it is 1.0 on every run because a task's neurons are closed to every later task. The output neurons are shared, but a closed neuron gives them nothing, so only sharing can disturb.",
        prediction={"all": [{"measure": "ladder_durability", "arm": "no_practice_newonly", "is": "<", "value": 0.9},
                            {"measure": "ladder_durability", "arm": "never_share_newonly", "is": ">=", "value": 1.0, "stat": "min"}]},
        arms={"full": "op002's program, logging quick-test losses and slips", "no_practice_newonly": "no practice, a task is learned when its own questions are right",
              "never_share_newonly": "the same and never share"},
        budget="as op002", command="growing_networks/work/oneprogram/run7.sh"))
    print("registered diag")
if w == "q128":
    protocol.register(dict(C, id="op008-quick-test-128-questions", seeds=list(range(12440, 12450)), tasks=["B1", "B2", "B3", "B4"],
        script="growing_networks/work/oneprogram/exp8.py",
        question="On the bracket tasks the quick test never chose to share (op007: its loss was 1.6 to 1.8 times the loss of always giving the commonest answer, because a head fitted on 32 questions does not carry to 32 others). If the quick test fits and judges on up to 128 questions each, does it share, and does the learning compute ratio fall below op001's 3.9?",
        hypothesis="Finding P1 found sharing among the bracket tasks worth 12 to 15% of learning compute. With 128 questions the quick test sees enough of each task to judge reuse: the median run shares at least one bracket task, and the learning compute ratio by formula is below 3.5. The quick test costs more, so the gain could be eaten; that would refute it.",
        prediction={"all": [{"measure": "shared_tasks", "arm": "full", "is": ">=", "value": 1},
                            {"measure": "learn_ratio_formula", "arm": "full", "is": "<", "value": 3.5}]},
        arms={"full": "op001's program with the quick test on up to 128 + 128 questions", "q32": "op001's program unchanged (32 + 32)", "sep": "separate networks"},
        budget="as op001", command="growing_networks/work/oneprogram/run8.sh"))
    print("registered q128")

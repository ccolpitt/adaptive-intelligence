import sys
sys.dont_write_bytecode = True
sys.path.insert(0, "/local/home/cmcol/projects/adaptive-intelligence/swarm")
import protocol
REP = ("37 taught tasks: 34 from the task bank (15 yes-or-no, 14 whole numbers never negative, 5 whole numbers that can be negative), 2 left-or-right push tasks, "
       "and three in a row (300 positions taught, 150 held back, seen from the player to move: +1 own, -1 other). Input = the question's numbers (/7; board cells +-1) in 9 slots + a bag of the words of the task's sentence. "
       "Hidden 128-128 tanh. Output channels: number (1), yesno (1), act (9 slots), plus 3 'answering here' neurons. See growing_networks/work/channels/ch.py")
PIL = (" The program was run once on pilot seed 13490 (never reported) with every arm to find bugs; no setting was tuned on its results, but it was seen that "
       "the sampled-reward arm learned all tasks in 585 rounds and the single-number-neuron arm did not (35 of 37 by 1500 rounds).")
C = dict(agent="channels", representation=REP, components=protocol.component_versions(), script="growing_networks/work/channels/ch.py")
ARMS = {"right": "round-twelve scheme (finding Q4): a channel is sampled from the answering-here neurons, its readout is taught the true value if acceptable, the answering-here neurons by REINFORCE with reward 1 iff the answer was right",
        "form": "as right but the reward is 1 iff the sampled channel is an acceptable form (the evaluator says only right form or not)",
        "full": "the evaluator marks all three channels acceptable or not on every question and the answering-here neurons learn it by sigmoid cross entropy",
        "fixed": "CONTROL, outside hand: the program writes the true value on the kind's channel and teaches answering-here toward it",
        "onech": "ABLATION: one number neuron for every kind of answer (yes=1, no=0, action slot=its index), no answering-here neurons"}
w = sys.argv[1]
if w == "c1":
    protocol.register(dict(C, id="ch001-three-channels", seeds=list(range(13400, 13410)), tasks=["37 tasks, see representation"],
        question="Is a network with only three output channels (a number neuron, a yes-or-no neuron, nine action slots) plus three answering-here neurons enough for 37 taught tasks of the task bank, the left-or-right push tasks and three in a row, does it learn without any program naming the channel, and does it answer on an acceptable channel for tasks never taught?",
        hypothesis="Finding Q4 (round twelve) found the network sometimes stuck on a habit channel (fingers) when a task accepted only the number neuron. With exactly one acceptable channel for each kind of answer (no fingers), nothing can be a habit that is wrong for a task, so the learned choice should be reliable. The choice follows the instruction's words, so untaught tasks with similar words should be answered on an acceptable channel more often than with the words set to zero (Q4: 0.88 and 0.70 against 0.53 and 0.37)." + PIL,
        prediction={"all": [{"measure": "all_learned", "arm": "right", "is": ">=", "value": 0.8, "stat": "mean"},
                            {"measure": "acceptable_share", "arm": "right", "is": ">=", "value": 0.99},
                            {"measure": "rounds_all", "arm": "right", "is": "<", "than_arm": "fixed", "times": 1.5},
                            {"measure": "untaught_gain", "arm": "right", "is": ">=", "value": 0.2},
                            {"measure": "game_hold_acc", "arm": "onech", "is": "<", "than_arm": "right", "times": 0.8}]},
        arms=ARMS, budget="up to 3000 rounds (a round shows every taught question once), stop when all 37 tasks are right at once",
        command="taskset -c 4 env OMP_NUM_THREADS=1 .venv/bin/python growing_networks/work/channels/run_c.py c1 right,form,full,fixed,onech 13400,13401,13402,13403,13404,13405,13406,13407,13408,13409"))
if w == "c2":
    A = {"right": "three channels, scheme right (as in ch001)", "right+f": "four channels: the same plus ten finger neurons, accepted for any task whose true numbers are all 0 to 10 (the round-twelve set of forms), scheme right",
         "form+f": "four channels with fingers, scheme form"}
    protocol.register(dict(C, id="ch002-fingers-habit", seeds=list(range(13400, 13410)), tasks=["37 tasks, see representation"],
        question="Does keeping a second acceptable form for whole numbers (ten fingers beside the number neuron, as in round twelve) make learning slower or leave tasks stuck, compared with one channel per kind of answer?",
        hypothesis="In finding Q4 two forms were acceptable for small counts, the network put all such tasks on one form as a habit, and a task that accepted only the number neuron sometimes stuck. If so, adding fingers should leave more tasks unlearned within 3000 rounds, or need more rounds, than the three-channel scheme." + PIL,
        prediction={"all": [{"measure": "all_learned", "arm": "right+f", "is": "<", "than_arm": "right", "times": 1.0, "stat": "mean"},
                            {"measure": "rounds_all", "arm": "right+f", "is": ">", "than_arm": "right", "times": 1.0}]},
        arms=A, budget="up to 3000 rounds, stop when all 37 tasks are right at once",
        command="taskset -c 4 env OMP_NUM_THREADS=1 .venv/bin/python growing_networks/work/channels/run_c.py c2 right,right+f,form+f 13400,...,13409"))
if w == "c4":
    A = {"shared_vs_sep128": "the shared network of ch001 arm right against one separate network per task (128-128 hidden, 'fixed' control channel, same rules, same optimiser, a person picked the channel), stop when its task is learned",
         "shared_vs_sep32": "the same against separate networks with 32-32 hidden", "shared_vs_sep16": "the same against separate networks with 16-16 hidden"}
    protocol.register(dict(C, id="ch003-ratios-against-separate", seeds=list(range(13400, 13405)), tasks=["37 tasks, see representation"],
        question="What are the learning compute ratio, the memory ratio and the exposure ratio of the shared three-channel network (arm right of ch001) against 37 separate small networks, one per task?",
        hypothesis="The shared network must keep showing early-learned tasks until the slowest task is right, and it is larger than one small network, so by formula it should cost more learning compute than separate networks (ratio above 1) but far less memory (ratio below 0.3 against 37 networks of width 32)." + PIL,
        prediction={"all": [{"measure": "learn_ratio", "arm": "shared_vs_sep32", "is": ">", "value": 1.0},
                            {"measure": "memory_ratio", "arm": "shared_vs_sep32", "is": "<", "value": 0.3}]},
        arms=A, budget="separate networks up to 3000 rounds each", command="taskset -c 4 env OMP_NUM_THREADS=1 .venv/bin/python growing_networks/work/channels/run_c.py c4 h128,h32,h16 13400,13401,13402,13403,13404"))

if w == "c5":
    A = {"base": "the 37 taught tasks of ch001, arm right", "checks": "the same plus three yes-or-no tests on arithmetic whose sentences begin 'Is a ... equal to ...': Is a + b equal to c, Is a x b equal to c, Is a + b + c equal to d (40 taught tasks)"}
    protocol.register(dict(C, id="ch004-checks-fix-routing", seeds=list(range(13410, 13420)), tasks=["37 or 40 tasks, see arms"],
        question="Untaught yes-or-no tests on arithmetic ('Is a - b equal to c?') were sent to the number neuron by the 37-task network (ch001 table of untaught tasks). Does teaching three other yes-or-no tests on arithmetic fix this, and so is the routing of untaught tasks a matter of how many different sentences of each kind the network has seen?",
        hypothesis="The choice follows the overlap of the instruction's words with taught sentences (ch001: 'a - b equal to c' shares + - a b c with number tasks and no taught yes-or-no test on arithmetic). Teaching three tests whose words are the same kind should send untaught tests (a - b equal to c; can the player win with a pile of stones; any-of-three) to the yes-or-no neuron." + PIL,
        prediction={"all": [{"measure": "untaught_yn_accept", "arm": "base", "is": "<", "value": 0.5},
                            {"measure": "untaught_yn_accept", "arm": "checks", "is": ">=", "value": 0.7}]},
        arms=A, budget="up to 3000 rounds", command="taskset -c 4 env OMP_NUM_THREADS=1 .venv/bin/python growing_networks/work/channels/run_c.py c5 base,checks 13410,...,13419"))

if w == "c6":
    A = {"right": "three channels (number, yes-or-no, action), scheme right", "right+f": "four channels with ten fingers accepted for numbers 0 to 10 (the round-twelve set of forms), scheme right"}
    protocol.register(dict(C, id="ch005-stuck-replication", seeds=list(range(13420, 13432)), tasks=["the 11 tasks of finding Q4: n_add, count4, n_sub, add3, n_max, n_less, n_equal, parity3, majority3, go_to_target, stay_inside"],
        question="Is the round-twelve habit failure (finding Q4: a - b, which accepts only the number form, sometimes stayed stuck or slow because the network had settled on fingers for other tasks) reproduced on the same 11 tasks with four channels, and does it go away with three channels where each kind of answer has exactly one acceptable channel?",
        hypothesis="Q4 saw a - b not learned within 600 rounds in 2 of 6 runs and in 3 of 12 overall, with the finger form acceptable for four other tasks. With one acceptable channel for each kind there is no form to settle on wrongly, so a - b should be learned in every run within 1500 rounds, while the four-channel network should leave it unlearned in at least one run of 12. No game is taught here (the board needs 9 action slots; the action tasks use 2)." + PIL,
        prediction={"all": [{"measure": "nsub_learned", "arm": "right", "is": ">=", "value": 1.0, "stat": "min"},
                            {"measure": "nsub_learned", "arm": "right+f", "is": "<", "value": 1.0, "stat": "min"}]},
        arms=A, budget="1500 rounds, a-b etc. with 11 tasks, 4 steps per round", command="taskset -c 4 env OMP_NUM_THREADS=1 .venv/bin/python growing_networks/work/channels/run_c.py c6 right,right+f 13420,...,13431"))
if w == "c7":
    A = {"right": "scheme right (reward 1 iff the answer was right), three channels", "form": "scheme form (reward 1 iff the sampled channel is an acceptable form)", "full": "scheme full (the evaluator marks all three channels on every question)"}
    protocol.register(dict(C, id="ch006-stuck-on-wrong-channel", seeds=list(range(13420, 13432)), tasks=["the 11 tasks of finding Q4, see ch005"],
        question="In ch005 the three-channel network with scheme right left a whole task answered on the wrong channel in 3 of 12 runs (n_max on yes-or-no twice, majority3 on number once), so the stuck failure of finding Q4 is not fixed by dropping fingers. Do schemes that tell the network whether the form was acceptable, whether or not the value was right (form, full), remove it?" ,
        hypothesis="In scheme right the reward for a channel is 1 only if the value on it is also right, so a task whose value has not been learned yet gives no signal about which channel is right, and a wrong habit can persist. In scheme form the reward does not wait for the value, so the channel should be found independently of learning the value. Written after ch005's results were seen (3 stuck of 12 for right; ch001 with 37 tasks had none)." + PIL,
        prediction={"all": [{"measure": "wrong_channel_tasks", "arm": "right", "is": ">", "value": 0.0, "stat": "mean"},
                            {"measure": "wrong_channel_tasks", "arm": "form", "is": "<=", "value": 0.0, "stat": "max"},
                            {"measure": "wrong_channel_tasks", "arm": "full", "is": "<=", "value": 0.0, "stat": "max"}]},
        arms=A, budget="1500 rounds", command="taskset -c 4 env OMP_NUM_THREADS=1 .venv/bin/python growing_networks/work/channels/run_c.py c7 right,form,full 13420,...,13431"))
if w == "c8":
    A = {"right": "scheme right, three channels", "form": "scheme form, three channels"}
    protocol.register(dict(C, id="ch007-stuck-more-runs", seeds=list(range(13432, 13464)), tasks=["the 11 tasks of finding Q4, see ch005"],
        question="On 32 fresh random starts, does scheme form (reward for an acceptable form whether or not the value is right) leave no task on a wrong channel, while scheme right leaves one in a share of runs near the 3 of 12 seen in ch005 and ch006?",
        hypothesis="ch006 found 0 of 12 runs with a wrong-channel task under form and under full, against 3 of 12 under right; with 12 runs this difference is not statistically firm (Fisher exact test, two-sided, p about 0.2), so it is repeated on 32 fresh starts." + PIL,
        prediction={"all": [{"measure": "wrong_channel_tasks", "arm": "right", "is": ">", "value": 0.0, "stat": "mean"},
                            {"measure": "wrong_channel_tasks", "arm": "form", "is": "<=", "value": 0.0, "stat": "max"}]},
        arms=A, budget="1500 rounds", command="taskset -c 4 env OMP_NUM_THREADS=1 .venv/bin/python growing_networks/work/channels/run_c.py c8 right,form 13432,...,13463"))

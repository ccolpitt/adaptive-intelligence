import sys
sys.path.insert(0, "/local/home/cmcol/projects/adaptive-intelligence/swarm")
import protocol
SEEDS = list(range(200, 210))
C = dict(agent="nohands", seeds=SEEDS, representation="one-hot instruction slot on input neurons + question inputs; shared answer neurons; see growing_networks/work/nohands/onenet.py",
         components=protocol.component_versions() if hasattr(protocol, "component_versions") else {},
         script="growing_networks/work/nohands/nh_exp.py")
TUNE = (" Tuning: the program was run first on seeds 100 and 101 (never reported) to choose one global setting (remove idle neurons every 4 tasks, step size 0.05, grow by 2); "
        "no setting is chosen per task. The prediction was written after those pilots, so the verdicts are weak evidence and the numbers are what count.")
which = sys.argv[1]
if which == "e1":
    protocol.register(dict(C, id="nh001-one-program-32-tables",
        question="Rebuilt as one ordinary PyTorch program under the rule of no outside hands (finding J4's setting: 32 random truth tables on 5 true-or-false inputs, taught one after another), does one network still keep every task, and what does it cost to teach compared with 32 separate networks grown by the same rules?",
        hypothesis="Finding J4 says one shared answer layer with a task-driven gate keeps every task on 10 of 10 runs, at 10 to 40 times the compute of separate networks. With the task given as a one-hot instruction on input neurons, gates computed by connections from it, growth/removal/practice chosen by rules inside the loop, it still keeps every task but costs more than 2 times as much to teach (a count of multiplications and additions added up by formula)." + TUNE,
        prediction={"all": [{"measure": "all_right", "arm": "shared", "is": ">=", "value": 1.0, "stat": "min"},
                            {"measure": "learn_ratio_ledger", "arm": "shared", "is": ">", "value": 2.0}]},
        arms={"shared": "one OneNet, instruction slots, hard gates, lessons, growth, removal, own choice of next task", "sep": "32 networks, one per task, same learner without instruction or gates"},
        tasks=["random truth table x32"], budget="3000 steps per task, 32 tasks", command="growing_networks/work/nohands/t.sh nh_exp.py e1 200,201,202,203,204,205,206,207,208,209"))
if which == "e2":
    protocol.register(dict(C, id="nh002-one-program-brackets",
        question="Rebuilt as one ordinary PyTorch program under the rule of no outside hands, the four bracket tasks B1 to B4 taught by one network that chooses its own order: is every task learned, and what are the learning, answering and memory ratios against four separate networks (each given only its own question inputs and answer nodes, grown from small, same removal rule)?",
        hypothesis="Findings N4 and O1 say a shared network grown from small costs about 2.6 times as much to teach as the best separate networks. The same holds here (learning compute ratio above 2), answering is dearer than on a separate network (answering ratio above 1) because the shared network is wider, and every task is learned." + TUNE,
        prediction={"all": [{"measure": "all_right", "arm": "shared", "is": ">=", "value": 1.0, "stat": "min"},
                            {"measure": "learn_ratio_ledger", "arm": "shared", "is": ">", "value": 2.0},
                            {"measure": "answer_ratio", "arm": "shared", "is": ">", "value": 1.0}]},
        arms={"shared": "one OneNet for B1..B4", "sep": "four separate networks"}, tasks=["B1", "B2", "B3", "B4"], budget="3000 steps per task",
        command="growing_networks/work/nohands/t.sh nh_exp.py e2 200,201,202,203,204,205,206,207,208,209"))
if which == "e3":
    protocol.register(dict(C, id="nh003-grown-from-small-sums",
        question="In one ordinary PyTorch program, does a network grown from one neuron (one neuron added whenever learning stalls, stopped at the first size that fits the training sums) answer sums it never saw, when the numbers are written as scalars so that adding is within reach of one neuron, and does it fail to when they are written as one-hot digits?",
        hypothesis="Finding M2 says growth from small answers unseen questions where a rule is within reach and does not where none is. Here, with scalar inputs and thermometer answers, the grown network answers at least half of the 21 held-back sums on the median run; with one-hot digits it answers under a fifth." + TUNE,
        prediction={"all": [{"measure": "heldback_right", "arm": "grown_num", "is": ">=", "value": 0.5},
                            {"measure": "heldback_right", "arm": "grown_onehot", "is": "<", "value": 0.2}]},
        arms={"grown_num": "grown from 1 neuron, scalar numbers", "big_num": "64 neurons fixed, scalar numbers", "grown_onehot": "grown, one-hot digits", "big_onehot": "64 neurons fixed, one-hot"},
        tasks=["sum of two digits 0..7"], budget="4000 steps", command="growing_networks/work/nohands/t.sh nh_exp.py e3 200,201,202,203,204,205,206,207,208,209"))
if which == "e4":
    protocol.register(dict(C, id="nh004-silent-neurons-timed",
        question="With 32 truth-table tasks on one network and a small cost on open gates, how much of the network does a task keep open, and when the module really skips closed neurons, is answering faster in seconds (not only in a count)?",
        hypothesis="Finding L5 says a task can switch off most of a shared network. Here, with gates computed from the instruction, a task keeps open at most half of the neurons on the median run, and skipping the closed neurons answers questions in less than 0.8 of the seconds of computing all neurons when 4096 questions are answered at once. The second part is doubtful: on networks this small the cost of indexing may be larger than the saving." + TUNE,
        prediction={"all": [{"measure": "open_frac_mean", "arm": "shared", "is": "<=", "value": 0.5},
                            {"measure": "skip_over_full_big", "arm": "shared", "is": "<", "value": 0.8}]},
        arms={"shared": "OneNet with gate cost 0.02 on open gates of right tasks"}, tasks=["random truth table x32"], budget="3000 steps per task",
        command="growing_networks/work/nohands/t.sh nh_exp.py e4 200,201,202,203,204,205,206,207,208,209"))
print("registered", which)

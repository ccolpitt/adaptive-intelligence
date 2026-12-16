import sys
sys.dont_write_bytecode = True
sys.path.insert(0, "/local/home/cmcol/projects/adaptive-intelligence/swarm")
import protocol
REP = ("bank tasks (growing_networks/work/taskbank/bank.py); question = thermometer code of each field in its own block (unused positions 0); "
       "instruction = word counts of the task's written sentence on instruction neurons (used as plain extra inputs in the 'faithful' arms, as switches in 'full'); "
       "one shared answer neuron per answer word; code growing_networks/work/recheck/rcop.py (a copy of oneprogram/op.py plus knobs wd and practise_all)")
PIL = (" Before registering, the runner was run on pilot seed 13790 only (never reported) to find bugs and time it. The pilot showed (a) with old weights moving at "
       "the full step the ladder got dearer, so both settings (old weights at 0.3 of the step, the program's setting, and at 1.0, K1's 'weights left open') are arms; "
       "(b) in E1's pool two of six tasks were not learned in the shared network on the pilot sequence. No other setting was tuned. The settings of op.py HP are unchanged.")
C = dict(agent="recheck", representation=REP, components=protocol.component_versions(), script="growing_networks/work/recheck/rc.py")
w = sys.argv[1]
SEP = ("sep = one separate network per task, trained by the same Learner, given only the input positions and answer neurons its task uses (a person-chosen "
       "choice that favours it); sep_all = the same but given every input position and every answer neuron of the menu (nothing chosen by a person).")
if w == "k1":
    protocol.register(dict(C, id="rc01-k1-brackets", seeds=list(range(13700, 13710)), tasks=["B1", "B2", "B3", "B4"],
        question="Finding K1 said one network taught the four nested bracket tasks in turn costs 0.71 to 0.85 times four separate networks. Does it still, when rebuilt in the one program with a written instruction and shared answer neurons?",
        hypothesis="K1 (wiki/Findings.md) rested on a ledger in which the program picked the answer group and the separate networks got their own inputs, and on separate networks of fixed size. The audit (finding P4) marked it a serious break. Round twelve's one program cost 1.4 times (seconds) and 3.9 times (formula) separate networks on the same tasks (finding Q3). I expect K1 does NOT hold: in the arm that copies K1's design (one network, all neurons open to every task, order easy to hard, all weights free, slipped tasks practised) the learning compute ratio in measured seconds has a median above 1, and teaching in reversed order costs more than easy-to-hard by formula (K1's order control, 1.42 times) by more than 1.2 times." + PIL,
        prediction={"all": [{"measure": "ratio_seconds_vs_sep", "arm": "faithful", "is": ">", "value": 1.0},
                            {"measure": "all_right", "arm": "faithful", "is": ">=", "value": 1.0, "stat": "min"},
                            {"measure": "ledger_total", "arm": "faithful_reversed", "is": ">", "than_arm": "faithful", "times": 1.2}]},
        arms={"full": "the one program as built: quick test, own choice of order, switches", "faithful": "K1's design: instruction as extra inputs, every neuron always open, menu order easy to hard, share always, practice of slipped tasks, old weights at 0.3 of the step",
              "faithful_open": "the same with old weights at the full step", "faithful_reversed": "faithful, tasks taught B4 first", "sep": SEP.split(";")[0], "sep_all": "see sep; all inputs and answers"},
        budget="3000 steps per task, at most 400 neurons", command="growing_networks/work/recheck/run.sh k1 13700,...,13709"))
if w == "l4":
    protocol.register(dict(C, id="rc02-l4-ladder", seeds=list(range(13700, 13710)), tasks=["16-task ladder"],
        question="Finding L4 said one network taught all 16 ladder tasks in turn costs about 0.85 times 16 tuned separate networks, and that a random order costs 2.24 times. Does it still, in the one program?",
        hypothesis="Same grounds as rc01. Round twelve measured 2.5 times in seconds and 20 times by formula on the ladder (finding Q3). I expect L4 does NOT hold: the faithful arm's learning compute ratio in measured seconds has a median above 1, and the random order costs more than 1.5 times the easy-to-hard order by formula (L4: 2.24 times; this part I expect to hold)." + PIL,
        prediction={"all": [{"measure": "ratio_seconds_vs_sep", "arm": "faithful", "is": ">", "value": 1.0},
                            {"measure": "all_right", "arm": "faithful", "is": ">=", "value": 0.8, "stat": "mean"},
                            {"measure": "ledger_total", "arm": "faithful_random", "is": ">", "than_arm": "faithful", "times": 1.5}]},
        arms={"full": "the one program", "faithful": "L4's design as rc01", "faithful_open": "old weights at the full step", "faithful_random": "faithful with a random order per seed", "sep": "as rc01", "sep_all": "as rc01"},
        budget="3000 steps per task, at most 400 neurons", command="growing_networks/work/recheck/run.sh l4 13700,...,13709"))
if w == "k3":
    protocol.register(dict(C, id="rc03-k3-choosing-order", seeds=list(range(13700, 13710)), tasks=["16-task ladder"],
        question="Finding K3 said a learner that chooses its own next task learns the ladder for less compute than a fixed order (30 of 30 runs), and that most of the saving comes from skipping tasks that are already right. Does it in the one program, whose chooser is the quick test of finding P1?",
        hypothesis="Finding K3's chooser used learning progress with a per-task answer group; the audit marked it a break. In the one program the next task is the one with the lowest quick-test loss (finding P2), and op005 found choosing worth about 12% on the ladder. I expect choosing still beats the menu order by formula (chosen below 1.0 times menu order's ledger, median), beats a random order clearly (below 0.8 times), and that skipping is NOT the source: the median number of tasks that are already right when their turn comes is 0, because each task here starts its own neurons or opens chosen ones." + PIL,
        prediction={"all": [{"measure": "ledger_total", "arm": "chosen", "is": "<", "than_arm": "menu_order", "times": 1.0},
                            {"measure": "ledger_total", "arm": "chosen", "is": "<", "than_arm": "random_order", "times": 0.8},
                            {"measure": "skipped", "arm": "chosen", "is": "<", "value": 1}]},
        arms={"chosen": "the one program's own choice (lowest quick-test loss)", "menu_order": "menu order easy to hard, everything else as the program", "random_order": "a random order per seed, given", "hard_to_easy": "reversed menu order"},
        budget="3000 steps per task, at most 400 neurons", command="growing_networks/work/recheck/run.sh k3 13700,...,13709"))
if w == "e1":
    protocol.register(dict(C, id="rc04-e1-going-back-only-to-slipped", seeds=list(range(13710, 13740)), tasks=["6 of 12 three-input yes-or-no tasks, drawn per seed"],
        question="Finding E1 said that practising only a task that has slipped learns as many tasks as practising every old task at every step, for about a fifth of the compute, and that never going back learns far fewer. Does it in the one program?",
        hypothesis="E1 (40 paired sequences of six three-input tasks, one network adding a neuron when stuck) was marked grey by the audit only because the program tested old tasks by name; the one program's practice rule is the same idea with its tests charged (finding P2). I expect it holds: the share of the six tasks right at the end with slipped-only practice is within 0.05 of practising everything (mean over 30 sequences), the compute (formula) is below 0.6 times, and never going back ends with a share below 0.7 times that of slipped-only practice." + PIL,
        prediction={"all": [{"measure": "share_right", "arm": "slipped_only", "is": ">=", "than_arm": "practise_everything", "times": 0.93, "stat": "mean"},
                            {"measure": "ledger_total", "arm": "slipped_only", "is": "<", "than_arm": "practise_everything", "times": 0.6},
                            {"measure": "share_right", "arm": "never_go_back", "is": "<", "than_arm": "slipped_only", "times": 0.7, "stat": "mean"}]},
        arms={"slipped_only": "practise the slipped old tasks (all of them if several) and look at old tasks every third test (every 30 steps)", "slipped_only_look_every_test": "the same, looking every test (every 10 steps)",
              "practise_everything": "every learned task is in every training batch", "never_go_back": "no practice and no check of old tasks"},
        budget="3000 steps per task, at most 400 neurons; start 2 neurons, add 1 when stalled", command="growing_networks/work/recheck/run.sh e1 13710,...,13739"))
if w == "c2":
    protocol.register(dict(C, id="rc05-c2-grow-when-stuck", seeds=list(range(13740, 13760)), tasks=["and", "or", "same", "different", "same_ab", "and_then_or", "parity3"],
        question="Finding C2 said a network that adds a hidden neuron when learning stalls learns tasks that a plain network of one neuron cannot, and that deleting what is idle afterwards (retrain at most 300 steps; keep a deletion only if every question is still right) reached the smallest known network on 180 of 180 runs. Does it, in a torch network whose answer neurons have no direct connection from the inputs?",
        hypothesis="C2 was rated met by the audit and needs only a port. In the one program's network the answers read only the hidden neurons, so 'and' and 'or' need one hidden neuron and the xor-like tasks need two or three. I expect growth to hold (on the four tasks that one neuron cannot learn - same, different, same_ab and parity3 - the grown network learns on at least 0.9 of runs and a fixed single neuron on at most 0.2), and the pruning claim to hold only in part: the share of (task, run) pairs ending with the smallest size any run reached is at least 0.9." + PIL,
        prediction={"all": [{"measure": "hard_learned_share", "arm": "grow", "is": ">=", "value": 0.9, "stat": "mean"},
                            {"measure": "hard_learned_share", "arm": "fixed1", "is": "<=", "value": 0.2, "stat": "mean"},
                            {"measure": "pruned_at_smallest_share", "arm": "grow", "is": ">=", "value": 0.9, "stat": "mean"}]},
        arms={"grow": "start 1 hidden neuron, add 1 when the loss has not fallen to 0.9 of its value 20 steps earlier, then delete idle neurons", "fixed1": "one hidden neuron, no growth", "fixed2": "2 hidden neurons fixed (used to find the smallest size)", "fixed3": "3 fixed", "fixed4": "4 fixed"},
        budget="3000 steps", command="growing_networks/work/recheck/run.sh c2 13740,...,13759"))
if w == "m2":
    protocol.register(dict(C, id="rc06-m2-small-grown-held-back", seeds=list(range(13760, 13780)), tasks=["add3", "addsub", "n_compare", "c_all_ops"],
        question="Finding M2 said a network grown from one neuron with weight decay and stopped at the first size that fits answers far more held-back questions (sums 0.35 to 0.46 against 0.03 to 0.05 for 20 hidden neurons; comparisons 0.90 to 0.94 against 0.75 to 0.79), and that where no rule is in reach nothing helped. Does it, in the one program's network?",
        hypothesis="M2 is rated met; its size sweep is outside the loop but not used to pick the network. The pilot (one seed) gave sums 0.24 to 0.33 for the grown network against 0.19 to 0.24 for 20 neurons, a gain much smaller than M2's. I expect M2 holds in part: on sums (add3, addsub; third of questions held back, a different third each run) the median gain of the grown network with weight decay 0.001 over 20 hidden neurons with no decay is below 0.10 (M2: about 0.3), and on comparisons (n_compare) it is below 0.05. The weight decays 0, 0.001, 0.01 were fixed before the runs and all are reported." + PIL,
        prediction={"all": [{"measure": "gain_sums", "arm": "grown_wd1e-3", "is": "<", "value": 0.10},
                            {"measure": "gain_compare", "arm": "grown_wd1e-3", "is": "<", "value": 0.05}]},
        arms={"large20": "20 hidden neurons, no weight decay", "large20_wd1e-3": "20 hidden, Adam L2 decay 0.001", "grown": "start 1 neuron, add 1 when stalled, stop at the first size that fits, no decay", "grown_wd1e-3": "the same with decay 0.001", "grown_wd1e-2": "the same with decay 0.01"},
        budget="3000 steps", command="growing_networks/work/recheck/run.sh m2 13760,...,13779"))
if w == "tuned":
    protocol.register(dict(C, id="rc07-k1-l4-separate-side-tuned", seeds=list(range(13780, 13790)), tasks=["4 bracket tasks", "16-task ladder"],
        question="In rc01 and rc02 the one network never cost less than separate networks that the same learner grew from 4 neurons. Findings K1 and L4 compared with separate networks of fixed size, tuned for each task. If the separate side is given K1's own conditions (each separate network a fixed size picked from 4, 8, 12, 16, 24, 32, 48, 64 hidden neurons as the cheapest that learns every question, tuning cost not charged), does the one network of K1's design cost less than they do?",
        hypothesis="Findings M4 and N4 already showed that the margin of K1 and L4 depends on how the separate networks are built. If the rc01 and rc02 ratios above 1 come only from growing the separate networks from small, then tuned fixed-size separate networks (cheaper for them to train) would make the ratio smaller, and might bring it below 1. I expect it does NOT: the median learning compute ratio by formula stays above 1 on both the brackets and the ladder, because training in the one network computes all its hidden neurons on all input positions, and the separate networks read only their own inputs. (Whichever way it goes decides which label K1 and L4 get: 'the agent made an assumption that does not hold' if the ratio drops below 1, 'the agent was wrong' if it stays above 1 even under the original conditions.)" + PIL,
        prediction={"all": [{"measure": "ratio_formula_brackets", "arm": "faithful", "is": ">", "value": 1.0},
                            {"measure": "ratio_formula_ladder", "arm": "faithful", "is": ">", "value": 1.0}]},
        arms={"faithful": "the one network of K1's design (rc01 'faithful') against separate networks of tuned fixed size"},
        budget="3000 steps per task", command="growing_networks/work/recheck/run.sh tuned 13780,...,13789"))
if w == "tuned1":
    protocol.register(dict(C, id="rc08-k1-l4-both-sides-fixed-size", seeds=list(range(13780, 13790)), tasks=["4 bracket tasks", "16-task ladder"],
        question="rc07 gave the separate networks fixed, tuned sizes but left the one network to grow from 4 neurons, which is not K1's and L4's condition: there the one network also had a fixed size picked by tuning. With both sides at a fixed size picked as the cheapest that learns every question (one network from 16, 24, 32, 48, 64, 96, 128 hidden neurons; separate networks from rc07), is the one network cheaper than the separate networks?",
        hypothesis="rc07 showed the tuned separate side is 2 times cheaper than the grown separate side (ratios 13 and 46 against 6.7 and 22.8). If the one network also gains from a fixed tuned size, the ratio falls; if K1 and L4 hold under their own conditions it falls below 1. Training in the one network computes all its hidden neurons on all input positions and the instruction inputs, while each separate network reads only its own inputs, so I expect the ratio by formula to stay above 1 on the brackets and on the ladder (K1 0.71 to 0.85; L4 about 0.85). Tuning cost is charged to neither side, which favours both equally. The separate side is the same as rc07's and its numbers are read from rc07's rows." + PIL,
        prediction={"all": [{"measure": "ratio_formula_brackets", "arm": "faithful", "is": ">", "value": 1.0},
                            {"measure": "ratio_formula_ladder", "arm": "faithful", "is": ">", "value": 1.0}]},
        arms={"faithful": "one network at a fixed tuned size, K1's design, old weights at 0.3 of the step", "open": "the same with old weights at the full step"},
        budget="3000 steps per task", command="growing_networks/work/recheck/run.sh tuned1 13780,...,13789"))
if w == "c2b":
    protocol.register(dict(C, id="rc09-c2-removal-with-longer-retraining", seeds=list(range(13740, 13760)), tasks=["same", "different", "same_ab", "parity3"],
        question="In rc05 the grown network was cut back to the smallest size any run reached (2 hidden neurons) on only 9 of 20 runs for same, different and same_ab, and 5 of 20 for parity3, with 300 retraining steps allowed after each deletion (C2's budget). Is the shortfall from that budget? Same grown networks (the same seeds and rules give the same growth), retraining allowed up to 1000 steps.",
        hypothesis="C2's rule keeps a deletion only if the smaller network is right again within 300 steps. A 2-neuron network for an xor-like task may need more than 300 steps from the weights left by a 3-neuron network. If so, the share of (task, run) pairs ending at the smallest size rises with 1000 steps. I expect it rises above 0.6 (rc05: 0.46 averaged over these four tasks), at several times the removal compute." + PIL,
        prediction={"measure": "pruned_at_smallest_share", "arm": "prune1000", "is": ">", "value": 0.6, "stat": "mean"},
        arms={"prune1000": "grow from 1 neuron, then removal with up to 1000 retraining steps after each deletion (rc05 used 300)"},
        budget="3000 steps for growth; 1000 per deletion", command="growing_networks/work/recheck/run.sh c2b 13740,...,13759"))
print("registered", w)

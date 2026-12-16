"""Registers durable's round-twelve experiments, once each. Usage: .venv/bin/python growing_networks/work/durable/register.py <id>"""
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from swarm import protocol
comp = protocol.component_versions(["network", "task ladder", "representation", "evaluator", "experiment protocol", "verdict calculator"])
PRE = "OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 taskset -c 1 .venv/bin/python -W ignore growing_networks/work/durable/run.py"
D = "growing_networks/work/durable/"
ARMS = {"a": "practise only a task a test found wrong (round eleven's rule)", "b25": "as a, plus every learned task shown again (one changing step) every 25 steps",
        "b100": "as a, plus every learned task shown again every 100 steps", "c25": "as b, but a task's interval starts at 25 steps and doubles each time the showing finds it still right (a slip resets it)",
        "d10": "as a, and a task is counted learned only after 10 more changing steps straight after it first has every question right", "d30": "as d10 with 30 more steps",
        "e": "no tests, no practice: a task is trained until its own training pass is right and then left alone (the control that shows how much is forgotten)"}
def gt(m, arm, other, times=1.0, op="<", stat="median"):
    return {"measure": m, "arm": arm, "is": op, "than_arm": other, "times": times, "stat": stat}
def val(m, arm, v, op, stat="median"):
    return {"measure": m, "arm": arm, "is": op, "value": v, "stat": stat}
REC = {
 "dp001-ladder-slips-by-arm": dict(
    question="On the 16-task ladder, one shared network of 40 neurons, does showing already-learned tasks again (every 25 or 100 steps, or at intervals that double while the task stays right) make the self-paced learner slip less than practising only after a test finds a slip? Does training a task for extra steps past 'every question right' help? How much is forgotten with no tests and no practice at all?",
    hypothesis="Finding E1 (practising only tasks a test found wrong matches practising all of them at a fifth of the work) and finding M7 suggest practice is only worth paying for where a slip is likely. A slip happens when a step on a later task moves the shared neurons. A rehearsal step on a learned task pushes its answers further from the threshold (the loss is still above zero when every question is right), so later steps on other tasks need to move farther to flip it. I expect: shown again every 100 steps or at doubling intervals, the true number of slips (counted by an uncharged monitor every 25 steps; the learner never sees it) falls to under 0.8 of arm a's; extra steps straight after learning (d30) do not, because they push only one task at the moment when the shared neurons are about to move again; with no tests and no practice (e) the network ends with at most 8 of its 16 tasks right and costs under 0.9 of arm a. I have run one pilot seed (12190, outside the registered seeds) to check the code reproduces round eleven's learner exactly (it did: same work 4.17 billion, same slips 131) and saw each arm's number once.",
    prediction={"all": [gt("true_slips", "b100", "a", 0.8), gt("true_slips", "c25", "a", 0.8), gt("true_slips", "d30", "a", 0.8, op=">"),
                        val("n_right", "e", 8, "<="), gt("work", "e", "a", 0.9), val("solved", "a", 1, ">=", "min"), val("solved", "b100", 1, ">=", "min"), val("solved", "c25", 1, ">=", "min")]},
    arms=ARMS, seeds=list(range(12100, 12110)),
    command=PRE + " growing_networks/work/durable/dp001.json full ladder 40 12100-12109 a,b25,b100,c25,d10,d30,e",
    notes="true_slips counts transitions from right to wrong seen by an uncharged check of every learned task every 25 steps (the same for every arm; for arm a it is lower than the slips the learner's own tests report). n_right = tasks right at the end, of 16. Exposure = one showing of one question in a step that changes the network."),
 "dp002-ladder-durability": dict(
    question="On the ladder, if the first 8 tasks (copy, not, and, or, same, different, expr3, equal) are taught with each practice arm and then the other 8 are taught with no tests and no practice of the first 8, how much of the first 8 is still right (durability), how much cheaper is it to learn them again (relearning saving), and which arm gives the most durable learning per exposure spent?",
    hypothesis="Same reasoning as dp001: rehearsal pushes a task's answers away from the threshold, and the later tasks then have to move farther to break it. Because the phase that teaches the second half is the same for every arm (arm e's rule), any difference in what remains comes from how the first half was taught. I expect durability (share of the first 8 tasks' questions right after the second 8 are taught) to be higher for b100 and c25 than for a, with a above e (a's tests repair slips during the first phase), and relearning saving (1 minus showings to learn again over showings to learn the first time) to be above 0.5 in arm a. Pilot: none on this protocol.",
    prediction={"all": [gt("D_share", "b100", "a", 1.0, ">"), gt("D_share", "c25", "a", 1.0, ">"), gt("D_share", "a", "e", 1.0, ">="), val("R_mean", "a", 0.5, ">")]},
    arms=ARMS, seeds=list(range(12100, 12110)),
    command=PRE + " growing_networks/work/durable/dp002.json two ladder 40 12100-12109 a,b25,b100,c25,d10,d30,e",
    notes="D_share = mean over the 8 first-half tasks of the share of questions right after the second half. R_mean = mean over first-half tasks of 1 - (showings of each question to learn again alone from the end state) / (showings to learn it first time in phase 1, counted up to its first moment with every question right); tasks learned at once are skipped."),
 "dp003-ladder-durability-second-half-learned": dict(
    question="dp002 left the second half of the ladder not learned (arm e's rule stops each task at its first right pass, and the bracket tasks undo one another). Redo the durability test with the second 8 tasks taught by round eleven's own rules among themselves (tests and practice on those 8 tasks only, none on the first 8): after the first 8 tasks were taught with each arm, how much of them is still right, and how much cheaper to learn again?",
    hypothesis="dp002 (D_share per arm, first-half share of questions right after: a 0.82, b25 0.93, c25 0.93, d10 0.97, d30 0.97, e 0.81) showed extra steps straight after learning (d10, d30) and frequent rehearsal (b25, c25) beat a, with b100 equal to a because the first phase is too short for a rehearsal to fall due (about 300 steps). I expect the same order when the second half is learned properly: D_share of d10, c25, b25 above arm a's, relearning saving R_mean of d10 above a's, and every arm finishing with the second half learned (phase2_ok). I have seen dp002's numbers; this is the same protocol except for the second phase's rule.",
    prediction={"all": [gt("D_share", "d10", "a", 1.0, ">"), gt("D_share", "c25", "a", 1.0, ">"), gt("D_share", "b25", "a", 1.0, ">"), gt("R_mean", "d10", "a", 1.0, ">"),
                        val("phase2_ok", "a", 1, ">=", "min"), val("phase2_ok", "d10", 1, ">=", "min")]},
    arms=ARMS, seeds=list(range(12100, 12110)),
    command=PRE + " growing_networks/work/durable/dp003.json two ladder 40 12100-12109 a,b25,b100,c25,d10,d30,e {} 0.02 8 a",
    notes="Phase 1: copy, not, and, or, same, different, expr3, equal (n1 = 8) taught with the arm. Phase 2: less, one_more, add, calc, B1, B2, B3, B4 taught by arm a restricted to these 8 tasks. Same measures as dp002."),
 "dp004-ladder-durability-twelve-first": dict(
    question="As dp003, but with the first 12 tasks (up to calc) as phase 1, so that phase 1 is long enough for rehearsal at 100 steps to fall due, and the four bracket tasks B1 to B4 as phase 2.",
    hypothesis="Phase 1 of 12 tasks lasts about ten times longer than one of 8 tasks, so b100 and c25 should show an effect that dp002 and dp003 could not. The four bracket tasks take about 98 percent of all work on the ladder (round eleven) and move the shared neurons most, so forgetting of the first 12 should be larger than in dp003 and arm e (no tests) should end with a lower share right than arm a. I expect D_share of b100, c25 and d10 above a's; and the arm that gives the most durability per extra exposure to be d10 (cheapest extra exposures). I have seen dp002 and dp001 and no result on this split.",
    prediction={"all": [gt("D_share", "b100", "a", 1.0, ">"), gt("D_share", "c25", "a", 1.0, ">"), gt("D_share", "d10", "a", 1.0, ">"), gt("D_share", "a", "e", 1.0, ">="),
                        val("phase2_ok", "a", 1, ">=", "min")]},
    arms=ARMS, seeds=list(range(12100, 12110)),
    command=PRE + " growing_networks/work/durable/dp004.json two ladder 40 12100-12109 a,b25,b100,c25,d10,d30,e {} 0.02 12 a",
    notes="Phase 1: the first 12 ladder tasks (through calc); phase 2: B1, B2, B3, B4 taught by arm a restricted to those four."),
 "dp005-bank-slips-by-arm": dict(
    question="On the first 24 tasks of the task bank in order C (mixed across skills), taught to one network that starts with 16 neurons and adds 4 when stuck, does showing learned tasks again make the self-paced learner slip less, as on the ladder (dp001)?",
    hypothesis="dp001 (ladder, 40 neurons): true slips 88 for practising only slipped tasks, 55 shown every 100 steps, 36 at doubling intervals from 25 steps, 19.5 every 25 steps, 77.5 with 30 extra steps after learning, 14.5 with no tests. Order C puts tasks of different skills side by side, which on the ladder is the harder case for sharing, so I expect the same direction and a similar size. Pilot on seed 12190 (outside the registered seeds) with the same settings showed true slips 111 (a), 39 (b25), 84 (b100), 62 (c25), 121 (d10), 137 (d30), and the no-test arm leaving 1 of 24 tasks right; I chose 16 starting neurons with 4 added and step size 0.02 from two pilot runs on that seed (step size 0.1 cost twice the work).",
    prediction={"all": [gt("true_slips", "b25", "a", 0.6), gt("true_slips", "b100", "a", 0.9), gt("true_slips", "c25", "a", 0.8), gt("true_slips", "d30", "a", 0.9, op=">"),
                        val("n_right", "e", 12, "<="), val("solved", "a", 1, ">=", "min"), val("solved", "b25", 1, ">=", "min"), val("solved", "c25", 1, ">=", "min")]},
    arms=ARMS, seeds=list(range(12100, 12110)),
    command=PRE + " growing_networks/work/durable/dp005.json full bank 16 12100-12109 a,b25,b100,c25,d10,d30,e {\"grow\":4,\"win\":30}",
    notes="Tasks: and n_compare n_add c_all_ops B1 f_equal P1 and3 add3 add3_check minus_one mid4 push_speed grid_lit beep_count4 rem3 stones_move2 copy n_max n_mul c_plus_minus B2 f_less count2 (the first 24 of order C), inputs padded with zeros to the widest task. All the bank's answers are generated by the rules the bank checks, so every answer is true."),
 "dp006-bank-durability": dict(
    question="On the same 24 bank tasks, if the first 12 (and to mid4) are taught with each arm and the other 12 are then taught by round eleven's rules among themselves, how much of the first 12 remains right and how much cheaper is it to learn it again?",
    hypothesis="dp003 and dp004 on the ladder: extra steps straight after learning (d10, d30) and frequent rehearsal (b25, c25) left more of the first tasks right than practising only slipped tasks, at a cost of 0 to 54 percent more exposures in the first phase. Pilot on seed 12190: arm a left 0.73 of questions right and relearning saving 0.87. I expect the same order on the bank: D_share of d10, b25 and c25 above a's, and a at or above e.",
    prediction={"all": [gt("D_share", "d10", "a", 1.0, ">"), gt("D_share", "b25", "a", 1.0, ">"), gt("D_share", "c25", "a", 1.0, ">"), gt("D_share", "a", "e", 1.0, ">="), val("phase2_ok", "a", 1, ">=", "min")]},
    arms=ARMS, seeds=list(range(12100, 12110)),
    command=PRE + " growing_networks/work/durable/dp006.json two bank 16 12100-12109 a,b25,b100,c25,d10,d30,e {\"grow\":4,\"win\":30} 0.02 12 a",
    notes="Phase 1: the first 12 tasks of the 24 (through mid4). Phase 2: the other 12 with arm a restricted to them. Same measures as dp002."),
 "dp007-hand-set-numbers": dict(
    question="Which of the self-paced learner's hand-set numbers change its cost when halved or doubled one at a time, on the 16-task ladder?",
    hypothesis="Round eleven found tests are 1 percent of the work and that the work is in the bracket tasks, so the numbers that govern how fast training goes (step size) and how fast neurons are added (neurons per addition, the window that decides 'stuck') should change the work by a quarter or more, and the numbers that govern tests and the choice of task (test period, share of questions tested, share of random choices) and the caps that rarely bind (neuron cap, the share of loss a give-up needs) should change it by under 15 percent. Rounds before tuned only the number of neurons added, the stall window, the test period and two step sizes, so this is a first test of the rest. No pilot.",
    prediction={"all": [gt("work", "lr=0.01", "base", 1.25, ">"), gt("work", "tau0=12", "base", 1.15, "<"), gt("work", "tau0=50", "base", 1.15, "<"), gt("work", "tau0=12", "base", 0.85, ">"), gt("work", "tau0=50", "base", 0.85, ">"),
                        gt("work", "eps=0.05", "base", 1.15, "<"), gt("work", "eps=0.2", "base", 1.15, "<"), gt("work", "park_drop=0.1", "base", 1.15, "<"), gt("work", "park_drop=0.4", "base", 1.15, "<"),
                        gt("work", "hmax=320", "base", 1.15, "<"), gt("work", "hmax=80", "base", 1.15, "<"), val("solved", "base", 1, ">=", "min")]},
    arms={"base": "start 8 neurons, add 4 when stuck, window 30, drop 0.05, 4 visits progress window, 10 percent random, test every 25, step size 0.02, cap 160 neurons, give up after 3 additions with loss not down 20 percent, initial hidden weights spread 0.5", "<name>=<value>": "that one number changed, all else as base"},
    seeds=list(range(12150, 12155)),
    command="OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 taskset -c 1 .venv/bin/python -W ignore growing_networks/work/durable/hyper.py growing_networks/work/durable/dp007.json 12150-12154",
    notes="Numbers: lpw (visits in each half of the progress window), eps (share of random choices), tau0 (test period), win (stall window), drop (loss fall that counts as not stuck), grow (neurons per addition), hmax (neuron cap), park_n (additions before giving up), park_drop (loss fall that stops a give-up), frac (share of questions in a test), lr (step size), H (starting neurons), w_scale (spread of initial hidden weights). Halved and doubled values listed in hyper.py. Not varied: the 30000-step cap (never reached), Adam's betas, the answer groups' initial spread 0.1, the multiplier 3 for a changing step in the work count."),
}
i = sys.argv[1]
protocol.register(dict(id=i, agent="durable", tasks=["ladder"], representation="binary (3 nodes per number, +1/-1 digits)",
    budget={"lr": 0.02, "core": 1, "cap_steps": 30000}, components=comp, script=D + "dp.py", **REC[i]))
print("registered", i)

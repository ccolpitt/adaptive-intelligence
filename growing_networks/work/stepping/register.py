"""Registers the stepping experiments (round twelve, 20261216) BEFORE the registered runs. usage: register.py st001 [st002 st003]
Honest note: the learner (st.py) was written, then checked only on alone-learning of every task (calibration seeds 12290-12299, cal_all.json) and a
timing pilot of three links on seeds 12290-12291 (pilot_timing.jsonl) whose numbers I glanced at (durability low, relearning saving near 0).
No two-arm result on seeds 12200-12211 had been seen when these predictions were written. Predictions are my expectations from findings B1, B2, O1, P1, P7."""
import sys
sys.path.insert(0, "/local/home/cmcol/projects/adaptive-intelligence/swarm")
import protocol
SEEDS = list(range(12200, 12212))
C = dict(agent="stepping", representation="bank 'ordered' input code, left-aligned and zero-padded; shared output slots per (kind, value); one hidden layer of tanh neurons, all weights open, grows by 8 on stall; cross-entropy, full-batch Adam",
         components={}, budget={"max_steps_child": 4000, "max_steps_later_task": 1500, "core": "2"}, seeds=SEEDS,
         source="swarm/ROUND12.md; swarm/agents/stepping/brief.md; findings B1, B2, L6, O1, P1, P7; wiki/Formal definitions.md section 2a",
         notes=("Exposure = one showing of one question; one step shows every training question once. Arms: A child from nothing; B parent (all its questions) then child; "
                "C an unrelated task of about the parent's exposures, then child; chain: every earlier task of the chain, then child. The child is taught on two thirds of its questions; "
                "durability = share of those training questions still right after three fixed later tasks (rem4, minus_one, all_same3) taught with no practice. Per-link numbers are medians over 12 random starts."))
CMD = "cd growing_networks/work/stepping && OMP_NUM_THREADS=1 taskset -c 2 ../../../.venv/bin/python -W ignore run.py rows_main.jsonl 12200-12211 ; then python analyse.py"
which = sys.argv[1:]
if "st001" in which:
    protocol.register(dict(C, id="st001-two-arm-links", tasks=["70 links of the task bank, see links.py"],
        question="On how many links of the task bank does teaching the simpler task first reduce the exposures needed for the complex task, and does it make the complex task's learning more durable?",
        hypothesis=("The simpler task helps only where the hidden neurons it builds can be read directly by the complex task (finding B1) and not where a new neuron is needed (B2). "
                    "So the help should be real but partial: fewer exposures on a minority of links, and no clear gain in durability, because three later tasks overwrite the shared neurons."),
        prediction={"all": [
            {"measure": "ratio_B_over_A", "arm": "links", "is": "<", "value": 0.95, "stat": "median"},
            {"measure": "helped_B", "arm": "links", "is": ">=", "value": 0.3, "stat": "mean"},
            {"measure": "ratio_B_minus_C", "arm": "links", "is": "<", "value": 0.0, "stat": "median"},
            {"measure": "hurt_B", "arm": "links", "is": ">=", "value": 0.05, "stat": "mean"},
            {"measure": "durability_gain_B_minus_A", "arm": "links", "is": "<", "value": 0.1, "stat": "median"}]},
        arms={"A": "child from nothing", "B": "parent first", "C": "unrelated task first"},
        command=CMD, script="growing_networks/work/stepping/st.py"))
if "st002" in which:
    protocol.register(dict(C, id="st002-chains", tasks=["9 chains of three or more tasks, see links.py"],
        question="When a chain of three or more tasks is taught in order, does the last task need fewer exposures than after its direct parent alone?",
        hypothesis="No clear gain from the longer run-up: the parent holds almost everything the child can use (findings P7, L6), so the whole chain costs about the same as the parent alone.",
        prediction={"all": [{"measure": "ratio_chain_over_B", "arm": "chains", "is": ">", "value": 0.8, "stat": "median"},
                            {"measure": "ratio_chain_over_A", "arm": "chains", "is": "<", "value": 1.0, "stat": "median"}]},
        arms={"B": "direct parent first", "chain": "whole chain first"}, command=CMD, script="growing_networks/work/stepping/st.py"))
if "st003" in which:
    protocol.register(dict(C, id="st003-quick-test", tasks=["70 links of the task bank, see links.py"],
        question="Does the quick test of findings O1 and P1 (a few questions of the complex task answered once, loss read, after a fresh head trained for 5 steps) tell beforehand which links the simpler task helps?",
        hypothesis="The loss after the parent is lower than for a network taught nothing on the links where the parent helps, but the absolute threshold of 0.2 times ln 2 is rarely met because the child's answers need a new head.",
        prediction={"all": [{"measure": "probe_lower_on_helped", "arm": "links", "is": ">=", "value": 0.7, "stat": "mean"},
                            {"measure": "below_threshold_on_helped", "arm": "links", "is": "<", "value": 0.5, "stat": "mean"}]},
        arms={"quick_test": "probe loss and copy loss on 16 child questions after the parent"}, command=CMD, script="growing_networks/work/stepping/st.py"))
if "st004" in which:
    protocol.register(dict(C, id="st004-replicate-candidates", seeds=list(range(12220, 12260)), tasks=["17 child tasks picked from the first run, see CHILDREN in notes.md"],
        question="On fresh random starts, do the links where the parent beat the unrelated first task in the first 12 starts still show a saving, and does the simpler task also make the child more durable?",
        hypothesis=("The first run (starts 12200-12211) picked these links because B beat C there, so some of the gain is selection. If the specific help is real, on 40 new starts the median ratio of "
                    "exposures B/A stays below 0.9 on most of these links and below the C/A ratio; durability gain stays small (under 0.1), because three later tasks overwrite shared neurons whatever came first."),
        prediction={"all": [{"measure": "ratio_B_over_A", "arm": "links", "is": "<", "value": 0.95, "stat": "median"},
                            {"measure": "ratio_B_minus_C", "arm": "links", "is": "<", "value": 0.0, "stat": "median"},
                            {"measure": "durability_gain_B_minus_A", "arm": "links", "is": "<", "value": 0.1, "stat": "median"}]},
        arms={"A": "child from nothing", "B": "parent first", "C": "unrelated task first", "chain": "whole chain first"},
        command="OMP_NUM_THREADS=1 taskset -c 2 ../../../.venv/bin/python -W ignore run.py rows_rep.jsonl 12220-12259 n_equal,count4,count6,parity4,abs_diff,max4,equal3,any_row_full,mirror_lr,echo,count5,and4,or4,add4,within_one,right4,three_steps", script="growing_networks/work/stepping/st.py",
        notes="Selected after seeing the first run's results (selection effect), replication on fresh starts 12220-12259 (40 starts)."))

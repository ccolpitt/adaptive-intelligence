import sys; sys.path.insert(0, "/local/home/cmcol/projects/adaptive-intelligence/swarm")
import protocol
protocol.register(dict(
 id="gr05-pushing-sums", agent="growrules",
 question="Can held-back sums (questions a plus b or a minus b on digits 0 to 7 that were left out of training) be pushed well beyond the 0.59 that weight decay 0.01 with a wait of 1,000 steps reached, by stronger weight decay (a pull of every first-layer weight toward zero in proportion to its size) or a longer wait before adding?",
 hypothesis="Finding M2 and the gr04 pilot: weight decay 0.01 with wait 1,000 grows 2 neurons and answers about 0.59 of held-back sums. If stronger decay pushes the network toward the simplest rule it can hold, 0.03 with wait 3,000 should answer at least 0.65. I expect decay 0.1 to stop the network from fitting its training questions on some runs.",
 prediction={"all":[{"measure":"held:sumdiff_a","arm":"decay0.03_w3000_R1","is":">=","value":0.65},
                    {"measure":"held:sumdiff_a","arm":"decay0.03_w1000_R1","is":">=","than_arm":"decay0.01_w1000_R1","times":1.05}]},
 arms={"decayD_wW":"grown, weight decay D, wait W steps","_R1":"after removal"},
 tasks=["sumdiff"], representation="as gr04", seeds=list(range(9600,9606)),
 budget={"max_steps":"8000+16*wait","lr":0.03},
 command="cd growing_networks/work/growrules && OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 taskset -c 1 .venv/bin/python -W ignore exp.py gr05 --seeds 9600 9601 9602 9603 9604 9605",
 script="growing_networks/work/growrules/exp.py", components={}, notes="held = share of held-back questions right among runs that learned every training question (others None, infinite for tests)."))
print("ok")

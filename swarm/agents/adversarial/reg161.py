import sys; sys.path.insert(0,"/local/home/cmcol/projects/adaptive-intelligence")
from swarm.protocol import register, component_versions
print(register(dict(id="exp-161", agent="adversarial",
 question="Can the two true parts of four in a row (a line of four exists; a line of four can be made next move) be taught with so few showings that parts plus game together cost less than the game from nothing?",
 hypothesis="Finding Q8: parts taught the round-twelve way cost 303,104 showings and the game then 6,960, against 105,600 for the game from nothing. A larger batch with a larger learning rate, and drawing half of each batch from the questions the network still gets wrong, should reach 0.95 right on held-back questions in a third of the showings or less. Not tuned before this record; settings chosen by guess.",
 prediction={"all":[{"measure":"parts_exposures","arm":"P3","is":"<","value":100000},{"measure":"part_plus_game","arm":"P3","is":"<","than_arm":"A","times":1.0}]},
 arms={"A":"four in a row from nothing","P0":"parts as in round twelve (batch 64, rate 0.002), cap 150,000","P1":"batch 256, rate 0.005","P2":"batch 64 with half of each batch from questions still wrong","P3":"batch 256, rate 0.005 and focus on wrong questions"},
 tasks=["d44k4 parts","d44k4"], representation="board planes, MixNet 16/32 with two-output part layer",
 seeds=[13620,13621,13622,13623], budget="parts cap 150,000 showings; game cap 12,000 games",
 command="cd .worktrees/games/growing_networks/work/adversarial && OMP_NUM_THREADS=1 taskset -c 7 .venv/bin/python run161.py SEED ARM",
 components=component_versions(), script=".worktrees/games/growing_networks/work/adversarial/run161.py")))

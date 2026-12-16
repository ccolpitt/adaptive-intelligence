import sys; sys.path.insert(0,"/local/home/cmcol/projects/adaptive-intelligence")
from swarm.protocol import register, component_versions
print(register(dict(id="exp-160", agent="adversarial",
 question="Does showing learned games again at growing intervals (spaced revisits) let one network hold four small games at 0.90 at the same time in fewer games than the chooser of finding Q8, and how do interleaving (round robin) and four separate networks compare?",
 hypothesis="Spaced revisits cut forgetting on exact tasks (finding Q2). In the games of round twelve the fixed small-to-large order learned every game but never held all four at once, and the chooser held them only after 2.4 to 4.9 times the separate networks' compute. A revisit schedule that is fixed in advance (no scoring of all four games every block) should repair the forgetting more cheaply than the chooser but not beat separate networks, which never forget. I have not tuned the gaps (4, 8, 16 blocks of 320 games) before this record.",
 prediction={"all":[{"measure":"all_games","arm":"spaced","is":"<","than_arm":"chooser","times":0.8},{"measure":"all_games","arm":"spaced","is":">","than_arm":"alone","times":1.0}]},
 arms={"alone":"four separate networks, games added up","fixed":"one network, small to large, no revisits","spaced":"fixed order plus revisits at gaps 4, 8, 16 blocks, then repair of the lowest game","rr":"interleaving: one block per game in turn","chooser":"round-twelve chooser, cap 40,000 games"},
 tasks=["ttt","d43k3","d44k3","d44k4"], representation="board planes, board-size-independent convolution network (MixNet 16/32)",
 seeds=[13600,13601,13602,13603], budget="alone: 20,000 games per game; one-network arms: 40,000 games in all; one block = 320 games",
 command="cd .worktrees/games/growing_networks/work/adversarial && OMP_NUM_THREADS=1 taskset -c 7 .venv/bin/python run160.py SEED MODE",
 components=component_versions(), script=".worktrees/games/growing_networks/work/adversarial/run160.py")))

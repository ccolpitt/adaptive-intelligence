import sys; sys.path.insert(0,"/local/home/cmcol/projects/adaptive-intelligence")
from swarm.protocol import register, component_versions
print(register(dict(id="exp-163", agent="adversarial",
 question="Do the two rules that helped on the smaller games in exp-162 (random opening plies, and an opponent pool of older copies) also help on the larger game, four in a row on a 4 by 4 board?",
 hypothesis="Exp-162 (seen before this record) showed random opening plies reaching 0.90 faster on three in a row on 3 by 4 (median 1,600 games against 2,400 for plain self-play) and keeping more strength on openings never trained on both games; the pool gave no gain in speed. A rule that holds at small scale should hold on the game with the larger cost (about 7,000 games from nothing in round twelve). This is a check of the scale-up question of the project owner. Settings are those of exp-162, not retuned.",
 prediction={"all":[{"measure":"games_to_090","arm":"opening","is":"<","than_arm":"base","times":0.9},{"measure":"held_points","arm":"opening","is":">","than_arm":"base","times":1.0}]},
 arms={"base":"plain self-play","pool":"opponent pool","opening":"two random opening plies","openpool":"both"},
 tasks=["d44k4"], representation="board planes, MixNet 16/32",
 seeds=[13630,13631,13632,13633,13634,13635], budget="part A cap 12,000 games to 0.90; second game (three in a row) cap 6000; part B 6400 games",
 command="cd .worktrees/games/growing_networks/work/adversarial && OMP_NUM_THREADS=1 taskset -c 7 .venv/bin/python run163.py SEED d44k4 RULE",
 components=component_versions(), script=".worktrees/games/growing_networks/work/adversarial/run163.py")))

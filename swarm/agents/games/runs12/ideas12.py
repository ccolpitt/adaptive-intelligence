import sys
sys.path.insert(0, "/local/home/cmcol/projects/adaptive-intelligence")
from swarm import ideas
kw = dict(agent="games", stream="games")
ideas.add(text="Teach the parts of four in a row with far fewer exposures. In exp-141 the parts needed 303,000 exposures to reach 0.95 of held-back questions right; 100,000 gave 0.89 and halved the game exposures; 30,000 gave no help (exp-143). Try a part network that sums four cells along each direction, or teach the parts on a list of all positions instead of random ones, to see whether the parts can cost under 20,000 exposures.", source="exp-141, exp-143", cost="medium", **kw)
ideas.add(text="A self-paced chooser that picks the game whose score rose most in its last block of 320 games got stuck on tic-tac-toe for 75,000 of 80,000 games in a first version (its score creeps up a little every block). Try a rule that compares the rise per game played, or stops a game after its rise stays under a small threshold for several blocks.", source="exp-142 discarded first version", cost="small", **kw)
ideas.add(text="In a fixed order small to large, the first games are forgotten: tic-tac-toe falls from 0.95 to about 0.84 after three later games. Measure how often a revisit block of 320 games keeps all four games above 0.90, and whether a revisit trigger of a fall by 0.01 is better than 0.02.", source="exp-142", cost="small", **kw)
print("ok")

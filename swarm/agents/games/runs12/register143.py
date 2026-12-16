import sys
sys.path.insert(0, "/local/home/cmcol/projects/adaptive-intelligence")
from swarm import protocol
NET = "same network, game, part tasks and settings as exp-141-games-parts-first-four-in-a-row"
protocol.register(dict(agent="games", representation="rel (two planes: my pieces, their pieces)", components=protocol.component_versions([]),
    id="exp-143-games-how-few-part-exposures",
    question="In exp-141 the parts first cut the game exposures to learn four in a row (to exact score 0.90) from about 106,000 to about 7,000, but the parts themselves took 303,000 exposures, so the two together cost three times more than the game alone. How few part exposures still give most of the saving, and is there an amount for which parts plus game cost less than the game alone?",
    hypothesis="The head start comes from the detector of a line of four and of a threat to make four, which are simple; they should be mostly learned in the first tens of thousands of exposures, even though the last points of held-back accuracy (0.95 to 0.98) take most of the 303,000. Prediction made after seeing exp-141 and before running this. " + NET,
    prediction={"all": [
        {"measure": "game_rows_to_090", "arm": "B100k", "is": "<", "than_arm": "A_from_nothing", "times": 0.3},
        {"measure": "game_rows_to_090", "arm": "B30k", "is": "<", "than_arm": "A_from_nothing", "times": 0.6},
        {"measure": "total_rows_to_090", "arm": "B30k", "is": "<", "than_arm": "A_from_nothing", "times": 1.0}]},
    arms={"A_from_nothing": "four in a row from nothing", "B10k": "part exposures capped near 10,000 (rounded up to a multiple of 8,192), then the game",
          "B30k": "capped near 30,000", "B100k": "capped near 100,000"},
    tasks=["parts of four in a row", "d44k4 to 0.90"], seeds=[12620, 12621, 12622, 12623, 12624, 12625],
    budget={"games_cap": 12000}, command="cd /local/home/cmcol/projects/adaptive-intelligence/.worktrees/games/growing_networks/work/gamesmix && OMP_NUM_THREADS=1 taskset -c 6 /local/home/cmcol/projects/adaptive-intelligence/.venv/bin/python run_two_arm.py 12620 B30 /tmp/exp143test",
    script="growing_networks/work/gamesmix/run_two_arm.py"))

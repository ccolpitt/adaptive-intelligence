import sys
sys.path.insert(0, "/local/home/cmcol/projects/adaptive-intelligence")
from swarm import protocol
protocol.register(dict(agent="games", representation="rel (two planes: my pieces, their pieces)", components=protocol.component_versions([]),
    id="exp-144-games-wider-network-for-four-games",
    question="In exp-142 one network of 16 convolution neurons per layer and 32 hidden neurons often could not hold all four games at exact score 0.90 at once under the self-paced chooser (and under the fixed order it forgot the early games). Is the size of the network the cause?",
    hypothesis="If four games compete for the same few neurons, a network with twice as many convolution neurons (32) and twice as many hidden neurons (64) should keep all four above 0.90 at once and need fewer games in all than the small network. Written after seeing the exp-142 results of seeds 12610 to 12613 (all-four-at-0.90 reached in 2 of 4 runs of the small network, median 36,480 games). Same chooser rule, games, cap (80,000 games, 20,000 per game) as exp-142.",
    prediction={"all": [
        {"measure": "games_all_four_090", "arm": "chooser_wide", "is": "<", "value": 80000},
        {"measure": "games_all_four_090", "arm": "chooser_wide", "is": "<", "than_arm": "chooser_small", "times": 1.0}]},
    arms={"chooser_small": "exp-142 chooser, 16 and 32 neurons, seeds 12610 to 12613", "chooser_wide": "same rule, 32 convolution neurons per layer and 64 hidden neurons, seeds 12630 to 12633"},
    tasks=["ttt", "d43k3", "d44k3", "d44k4"], seeds=[12630, 12631, 12632, 12633], budget={"games_cap_per_run": 80000},
    command="cd /local/home/cmcol/projects/adaptive-intelligence/.worktrees/games/growing_networks/work/gamesmix && OMP_NUM_THREADS=1 taskset -c 6 /local/home/cmcol/projects/adaptive-intelligence/.venv/bin/python run_multi.py 12630 chooser090w /tmp/exp144test",
    script="growing_networks/work/gamesmix/run_multi.py"))

"""Register exp-140 to exp-142 (round twelve, games). exp-140 is registered after its no-thinking half was seen (said in its notes)."""
import sys
sys.path.insert(0, "/local/home/cmcol/projects/adaptive-intelligence")
from swarm import protocol

BASE = "/local/home/cmcol/projects/adaptive-intelligence"
COMMON = dict(agent="games", representation="rel (two planes: my pieces, their pieces)", components=protocol.component_versions([]))
NET = ("network: the round-ten board-size-independent network (three 3x3 convolution layers of 16 neurons, mean and max over all cells, "
       "one hidden layer of 32, one value output) with a second small output layer used only for the part tasks; self-play value learning, "
       "32 games per round, exact score = share of all reachable positions where the chosen move keeps the perfect-play result, scored every 320 games")


def reg(**kw):
    if kw["id"] in protocol.experiments():
        print("already", kw["id"]); return
    protocol.register({**COMMON, **kw})


reg(id="exp-140-games-mastery-vs-perfect-play",
    question="Does the Connect Four champion, choosing each move with one look and no thinking ahead, beat a perfect-play program that looks 6 moves ahead, and one that looks 8 moves ahead? (the owner's definition of 'mastered', 15 December 2026)",
    hypothesis="The champion scores 0.705 against solvers of 1 to 6 moves on the standard openings but 0.600 on fresh ones, and a solver looking 8 moves ahead scores 0.717 and 0.737 on the same yardsticks (finding G1), so the champion probably beats the 6-move program and does not beat the 8-move program. NOTE: the no-thinking games against depth 6 and 8 were played before this record was written (results seen: 0.524 and 0.448 of points over all 268 games); only the thinking (200 positions) comparison was still unseen.",
    prediction={"all": [
        {"measure": "points_share_all_games", "arm": "think0_vs_depth6", "is": ">", "value": 0.5},
        {"measure": "points_share_all_games", "arm": "think0_vs_depth8", "is": "<", "value": 0.5},
        {"measure": "points_share_all_games", "arm": "think200_vs_depth8", "is": ">", "value": 0.5}]},
    arms={"think0_vs_depth6": "champion, one look, vs perfect-play program with 6 plies of lookahead", "think0_vs_depth8": "same vs 8 plies",
          "think200_vs_depth6": "champion examining up to 200 positions per move (comparison only), vs 6 plies", "think200_vs_depth8": "same vs 8 plies"},
    tasks=["connect4 (6x7, 4 in a row), 14 standard openings + 120 fresh openings, each opening from both seats"], seeds=[0],
    budget={"games": 268}, command="cd /local/home/cmcol/projects/adaptive-intelligence && OMP_NUM_THREADS=1 taskset -c 6 .venv/bin/python .worktrees/games/growing_networks/work/gamesmix/mastery.py 6 0 /tmp/m.json standard",
    script="growing_networks/work/gamesmix/mastery.py")

reg(id="exp-141-games-parts-first-four-in-a-row",
    question="Does teaching the true parts of four in a row first (is there a line of four; can the next player make four) cut the games and exposures needed to learn four in a row to an exact score of 0.90, and does it make that learning last through a later game and come back faster?",
    hypothesis="The one thing four in a row needs that three in a row does not (finding P7: a longer line was not carried over from the shorter game) is to see lines of four and to notice a four that can be made next move. Teaching exactly these as exact tasks first should give a head start and fewer game exposures. A control that shows the same number of part exposures with coin-flip answers shows what mere training does. " + NET,
    prediction={"all": [
        {"measure": "game_rows_to_090", "arm": "B_parts_first", "is": "<", "than_arm": "A_from_nothing", "times": 0.8},
        {"measure": "game_rows_to_090", "arm": "C_coinflip_parts", "is": ">", "than_arm": "A_from_nothing", "times": 0.9},
        {"measure": "score_after_later_game", "arm": "B_parts_first", "is": ">", "than_arm": "A_from_nothing", "times": 1.0}]},
    arms={"A_from_nothing": "four in a row on 4x4 from a network taught nothing", "B_parts_first": "the two part tasks to 0.98 held-back, then four in a row",
          "C_coinflip_parts": "control, thrown-away network: same number of part exposures with coin-flip answers, then four in a row"},
    tasks=["parts of four in a row (4x4)", "d44k4 to 0.90", "later: d44k3 (three in a row, 4x4) to 0.90, no practice of d44k4", "d44k4 again to 0.90"],
    seeds=[12600, 12601, 12602, 12603, 12604, 12605], budget={"games_first_stage_cap": 12000, "games_later_cap": 5000, "part_exposures_cap": 300000},
    command="cd /local/home/cmcol/projects/adaptive-intelligence/.worktrees/games/growing_networks/work/gamesmix && OMP_NUM_THREADS=1 taskset -c 6 /local/home/cmcol/projects/adaptive-intelligence/.venv/bin/python run_two_arm.py 12600 B /tmp/exp141test",
    script="growing_networks/work/gamesmix/run_two_arm.py")

reg(id="exp-142-games-several-games-one-network",
    question="With one network and four games (tic-tac-toe; three in a row on 3x4 and on 4x4; four in a row on 4x4), do all four reach an exact score of 0.90, then 0.95, in fewer games when the learner chooses which game to play next (by where its score is rising fastest, returning to a game whose score has slipped) than in a fixed order from small to large, or learned alone?",
    hypothesis="On the logic tasks a learner that chose its next task used about 0.7 times the work of a fixed order (findings K3 and P2). Games share the skill of reading lines, so one network should need fewer games in all than four separate networks (finding of round ten: 0.42 to 0.74 for pairs), and the chooser should beat the fixed order, because the fixed order forgets the earlier games when it moves on. " + NET,
    prediction={"all": [
        {"measure": "games_all_four_090", "arm": "chooser", "is": "<", "than_arm": "fixed_order", "times": 0.9},
        {"measure": "games_all_four_090", "arm": "chooser", "is": "<", "than_arm": "alone_sum", "times": 1.0}]},
    arms={"alone_sum": "four networks, each game from nothing; games added up", "fixed_order": "one network; tic-tac-toe, 3x4, 4x4 three in a row, 4x4 four in a row each to 0.95 (cap) in turn, no revisits",
          "chooser": "one network; blocks of 320 games on the game chosen by the largest recent rise of its score, a game below 0.90 after having reached it is revisited first"},
    tasks=["ttt", "d43k3", "d44k3", "d44k4"], seeds=[12610, 12611, 12612, 12613],
    budget={"games_cap_per_run": 80000},
    command="cd /local/home/cmcol/projects/adaptive-intelligence/.worktrees/games/growing_networks/work/gamesmix && OMP_NUM_THREADS=1 taskset -c 6 /local/home/cmcol/projects/adaptive-intelligence/.venv/bin/python run_multi.py 12610 chooser /tmp/exp142test",
    script="growing_networks/work/gamesmix/run_multi.py")
print("registered")

"""Register exp-120 to exp-125 before any run (round ten, transfer)."""
import sys
sys.path.insert(0, "/local/home/cmcol/projects/adaptive-intelligence")
from swarm import protocol

CMD = "cd .worktrees/games/growing_networks/work/transfer && taskset -c 5,6,7,13,14,15 bash ../../../../swarm/agents/transfer/run_all.sh"
SC = "growing_networks/work/transfer/run_jobs.py"
COMMON = dict(agent="transfer", representation="rel (two planes: my pieces, their pieces)", seeds=[0, 1, 2, 3, 4, 5],
              command=CMD, components=protocol.component_versions([]), script=SC)
NET = ("network: three 3x3 convolution layers (16 channels) then mean and max over all cells then one hidden layer of 32 "
       "and one output, weights independent of board size; self-play value learning, 32 games per round, exact score "
       "(share of positions where the chosen move keeps the perfect-play result) on a fixed sample of up to 20,000 positions, "
       "scored every 320 games")


def reg(**kw):
    if kw["id"] in protocol.experiments():
        print("already", kw["id"])
        return
    protocol.register({**COMMON, **kw})


reg(id="exp-120-transfer-yardstick-from-nothing",
    question="How many games does a network need, from nothing, to reach exact scores 0.80, 0.90, 0.95 on each small game, and how far apart are six runs of the same kind?",
    hypothesis="Games with more in a row to win and a larger board need more games; the spread between six runs of one kind is the yardstick below which a difference between arms is not reported as real. " + NET,
    prediction={"all": [
        {"measure": "games_to_095", "arm": "scratch_d44k3", "is": "<", "value": 10000},
        {"measure": "games_to_095", "arm": "scratch_d44k4", "is": ">", "than_arm": "scratch_d44k3", "times": 1.5}]},
    arms={f"scratch_{g}": f"from nothing on {g}" for g in ["ttt", "d43k3", "d44k3", "d45k3", "d44k4"]},
    tasks=["ttt (3x3, 3 in a row, free placement)", "d43k3 (3 rows x 4 columns, 3 in a row, pieces fall)", "d44k3 (4x4, 3 in a row, fall)", "d45k3 (4x5, 3, fall)", "d44k4 (4x4, 4 in a row, fall)"],
    budget={"games_per_run": 20000})
reg(id="exp-121-transfer-pairs",
    question="Does a network that has learned one game (to exact score 0.95) reach set scores on a second game in fewer games than from nothing, by more than the range between runs? Does the gain survive counting the first game?",
    hypothesis="Learning three-in-a-row lines with a smaller board or free placement makes the larger or falling-piece game cheaper (finding B3); the gain is smaller than the first game's cost once that is counted (finding J8); the same game twice is the upper limit. " + NET,
    prediction={"all": [
        {"measure": "games_to_095", "arm": "rule_ttt_to_d44k3", "is": "<", "than_arm": "scratch_d44k3", "times": 0.8},
        {"measure": "games_to_095", "arm": "size_d43k3_to_d44k3", "is": "<", "than_arm": "scratch_d44k3", "times": 0.8},
        {"measure": "games_to_095", "arm": "k_d44k3_to_d44k4", "is": "<", "than_arm": "scratch_d44k4", "times": 0.8},
        {"measure": "total_to_095", "arm": "rule_ttt_to_d44k3", "is": ">=", "than_arm": "scratch_d44k3", "times": 0.9}]},
    arms={"scratch_d44k3": "from nothing", "scratch_d44k4": "from nothing", "scratch_d45k3": "from nothing", "scratch_d43k3": "from nothing",
          "size_d43k3_to_d44k3": "first 3x4 board then 4x4, both 3 in a row", "size_d44k3_to_d45k3": "first 4x4 then 4x5",
          "rule_ttt_to_d44k3": "first tic-tac-toe (free placement) then 4x4 falling", "rule_ttt_to_d43k3": "tic-tac-toe then 3x4 falling",
          "k_d44k3_to_d44k4": "first 3 in a row then 4 in a row, same 4x4 board", "same_d44k3_twice": "same game again (upper limit)", "same_d44k4_twice": "same game again"},
    tasks=["first game to 0.95 (cap 20,000 games), then second game"], budget={"games_second_game": 20000, "games_first_game_cap": 20000})
reg(id="exp-122-transfer-random-winner-control",
    question="Is the gain from an earlier game real transfer, or only a head start from training the same length? The earlier game is played with the winner decided at random.",
    hypothesis="A network trained as long on a game whose winner is random learns nothing true, so it gives much less gain than the real first game. " + NET,
    prediction={"all": [
        {"measure": "games_to_095", "arm": "rand_ttt_to_d44k3", "is": ">", "than_arm": "rule_ttt_to_d44k3", "times": 1.0},
        {"measure": "games_to_095", "arm": "rand_d44k3_to_d44k4", "is": ">", "than_arm": "k_d44k3_to_d44k4", "times": 1.0}]},
    arms={"rand_ttt_to_d44k3": "random-winner tic-tac-toe, same number of games as the real pretraining, then 4x4 falling", "rand_d43k3_to_d44k3": "random-winner 3x4 then 4x4",
          "rand_d44k3_to_d44k4": "random-winner 4x4 3-in-a-row then 4-in-a-row", "rule_ttt_to_d44k3": "real (from exp-121)", "k_d44k3_to_d44k4": "real (from exp-121)",
          "scratch_d44k3": "from nothing", "scratch_d44k4": "from nothing"},
    tasks=["random-winner first game, then second game"], budget={"games_second_game": 20000})
reg(id="exp-123-transfer-which-part-carries",
    question="Which layers hold the gain: only the first layer, the first two, the three convolution layers, or only the output layers; and does locking carried layers help or hurt?",
    hypothesis="The early layers (small line detectors) carry the gain; locking everything hurts because the late layers must be refitted to the new game. " + NET,
    prediction={"all": [
        {"measure": "games_to_095", "arm": "carry_body_c1c2c3__d44k3_to_d44k4", "is": "<", "than_arm": "scratch_d44k4", "times": 0.9},
        {"measure": "games_to_095", "arm": "carry_head_only__d44k3_to_d44k4", "is": ">", "than_arm": "carry_body_c1c2c3__d44k3_to_d44k4", "times": 1.0}]},
    arms={"carry_*": "only the named layers copied (c1 = first convolution, c1c2, body = all three convolutions, head = hidden and output layers)",
          "frozen_*": "all copied; the named layers locked (not trained) on the second game"},
    tasks=["tic-tac-toe -> d44k3 and d44k3 -> d44k4"], budget={"games_second_game": 20000})
reg(id="exp-124-transfer-first-game-survives",
    question="After the second game is learned, what is the exact score on the first game, with and without one round (32 games) of practice on the first game after every 320 games of the second?",
    hypothesis="Without practice the first game score falls by more than 0.05; practice keeps it within 0.05 of its starting value at the cost of 10 percent more games. " + NET,
    prediction={"all": [
        {"measure": "first_after", "arm": "plain_d44k3_to_d44k4", "is": "<", "value": 0.90},
        {"measure": "first_after", "arm": "practice_d44k3_to_d44k4", "is": ">", "than_arm": "plain_d44k3_to_d44k4", "times": 1.0}]},
    arms={"plain_*": "no practice (from exp-121)", "practice_*": "one round of the first game after each evaluation"},
    tasks=["first game then second game, first game scored throughout"], budget={"games_second_game": 20000})
reg(id="exp-125-transfer-three-games",
    question="Is a third game in a row cheaper again than a second?",
    hypothesis="Each earlier related game helps, so the third game needs fewer games than the second did. " + NET,
    prediction={"all": [
        {"measure": "games_to_095", "arm": "three_ttt_d43k3_to_d44k3", "is": "<", "than_arm": "rule_ttt_to_d44k3", "times": 1.0},
        {"measure": "games_to_095", "arm": "four_ttt_d43k3_d44k3_to_d44k4", "is": "<", "than_arm": "k_d44k3_to_d44k4", "times": 1.0}]},
    arms={"three_ttt_d43k3_to_d44k3": "tic-tac-toe, 3x4, then 4x4", "three_d43k3_d44k3_to_d44k4": "3x4, 4x4, then 4 in a row",
          "four_ttt_d43k3_d44k3_to_d44k4": "tic-tac-toe, 3x4, 4x4, then 4 in a row"},
    tasks=["chains of games each learned to 0.95"], budget={"games_second_game": 20000})
print("registered")

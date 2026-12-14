"""Register exp-130 to exp-133 before any run (round eleven, linelength). Predictions are written before any result
was seen; the only thing run beforehand was a 640-game speed test of each network (t_time.py)."""
import sys
sys.path.insert(0, "/local/home/cmcol/projects/adaptive-intelligence")
from swarm import protocol

CMD = "cd .worktrees/games/growing_networks/work/linelength && EXPS='exp130 exp131 exp132 exp133' bash run_all.sh   # seeds 10 to 15"
SC = "growing_networks/work/linelength/llib.py"
COMMON = dict(agent="linelength", representation="rel (my pieces, their pieces) plus, except in `plain`, a constant plane k/4",
              seeds=[10, 11, 12, 13, 14, 15], command=CMD, components=protocol.component_versions([]), script=SC)
NET = ("Games: 4x4 board, pieces fall, k in a row to win (k=2,3,4), solved exactly; exact score = share of positions where the "
       "chosen move keeps the perfect-play result. Self-play learner of round ten (32 games per round, scored every 320 games). "
       "Earlier stages are taught until exact score 0.95 (0.90 if the stage has four in a row), cap 9,000 games per game; target runs 9,000 games.")


def reg(**kw):
    if kw["id"] in protocol.experiments():
        print("already", kw["id"]); return
    protocol.register({**COMMON, **kw})


reg(id="exp-130-linelength-limit-reproduced",
    question="On new random starts, does a network taught three in a row on 4x4 (told nothing about length) still gain nothing on four in a row?",
    hypothesis="Finding O3: what is learned is 'three' and 'line' together, so the carried network scores about 0.81 on four in a row before playing and needs as many games as from nothing. " + NET,
    prediction={"all": [
        {"measure": "zero", "arm": "plain_k3_to_k4", "is": "<", "value": 0.88},
        {"measure": "games_to_090", "arm": "plain_k3_to_k4", "is": ">=", "than_arm": "plain_scratch_k4", "times": 0.8}]},
    arms={"plain_scratch_k4": "from nothing, four in a row", "plain_k3_to_k4": "taught three in a row to 0.95, then four in a row",
          "plain_rwk3_to_k4": "control: three-in-a-row games with a coin-flip winner, same number of games, then four in a row"},
    tasks=["3 in a row (4x4)", "4 in a row (4x4)"], budget={"games_target": 9000, "games_stage_cap": 9000})
reg(id="exp-131-linelength-length-as-input",
    question="If the network is given the winning length k as an input, does what it learned at k=3 (alone, or with k=2 first, or k=2 and k=3 taught in alternation) carry to k=4: a better score before playing and fewer games to 0.90?",
    hypothesis="With k as an input the network can in principle keep length apart from line; taught only k=3 it cannot (it has seen one value), taught two values it may learn how the answer depends on k and extrapolate. Weak belief (about 30%) that it does. " + NET,
    prediction={"all": [
        {"measure": "zero", "arm": "kin_mix23_to_k4", "is": ">", "value": 0.90},
        {"measure": "games_to_090", "arm": "kin_mix23_to_k4", "is": "<", "than_arm": "kin_scratch_k4", "times": 0.8},
        {"measure": "games_to_090", "arm": "kin_mix23_to_k4", "is": "<", "than_arm": "kin_rwmix23_to_k4", "times": 0.8}]},
    arms={"kin_scratch_k4": "network with length input, from nothing, four in a row", "kin_k3_to_k4": "length input; taught k=3 then k=4",
          "kin_k2then3_to_k4": "length input; taught k=2, then k=3, then k=4", "kin_mix23_to_k4": "length input; k=2 and k=3 games taught in alternation, then k=4",
          "kin_rwmix23_to_k4": "control: as mix23 but coin-flip winners"},
    tasks=["2 in a row", "3 in a row", "4 in a row (4x4)"], budget={"games_target": 9000, "games_stage_cap": 9000})
reg(id="exp-132-linelength-line-and-length-apart",
    question="Do a network whose pattern detectors are applied again to their own output (rec), a network with a layer that counts how many in a row a learned detector has seen along each of four directions (run), or the same layer that also compares the count with k inside the layer (runk), carry k=2,3 teaching to k=4?",
    hypothesis="A counted run, compared with k inside the layer, separates 'line' from 'length' by construction, so runk should score above 0.90 on four in a row before playing and need fewer games; rec and run have no such comparison and may not. About 40% belief for runk. " + NET,
    prediction={"all": [
        {"measure": "zero", "arm": "runk_mix23_to_k4", "is": ">", "value": 0.90},
        {"measure": "games_to_090", "arm": "runk_mix23_to_k4", "is": "<", "than_arm": "runk_scratch_k4", "times": 0.8},
        {"measure": "games_to_090", "arm": "runk_mix23_to_k4", "is": "<", "than_arm": "runk_rwmix23_to_k4", "times": 0.8}]},
    arms={"rec_*": "repeated-detector network", "run_*": "run-counting layer, count passed on as numbers", "runk_*": "run-counting layer with the count compared with k (k, k-1, k-2 long)",
          "*_scratch_k4": "from nothing", "*_mix23_to_k4": "k=2 and k=3 taught in alternation, then k=4", "runk_rwmix23_to_k4": "control with coin-flip winners"},
    tasks=["2 in a row", "3 in a row", "4 in a row (4x4)"], budget={"games_target": 9000, "games_stage_cap": 9000})
reg(id="exp-133-linelength-length-never-asked",
    question="A network taught k=2 and k=4 in alternation (length given as input): does it play k=3, never asked, well before playing it and learn it faster?",
    hypothesis="Between two taught lengths the dependence on k is easier to find than beyond them; runk, which compares counts with k inside the layer, should score above 0.90 on k=3 untouched; kin may not. " + NET,
    prediction={"all": [
        {"measure": "zero", "arm": "runk_mix24_to_k3", "is": ">", "value": 0.90},
        {"measure": "zero", "arm": "runk_mix24_to_k3", "is": ">", "than_arm": "runk_k2only_to_k3", "times": 1.0},
        {"measure": "games_to_095", "arm": "runk_mix24_to_k3", "is": "<", "than_arm": "runk_scratch_k3", "times": 0.8}]},
    arms={"kin_mix24_to_k3": "length input; k=2 and k=4 in alternation, then k=3", "runk_mix24_to_k3": "runk network; same",
          "runk_k2only_to_k3": "control: runk network taught only k=2, then k=3", "kin_scratch_k3": "from nothing", "runk_scratch_k3": "from nothing"},
    tasks=["2 in a row", "4 in a row", "3 in a row (4x4)"], budget={"games_target": 9000, "games_stage_cap": 9000})
print("ok")
reg(id="exp-134-linelength-never-asked-controls",
    question="exp-133 found that runk taught k=2 and k=4 plays k=3 well before playing it. Is that from having been taught length 4 (so 'carry-over' is from a neighbouring length, not from a length never seen), or only from training for a while?",
    hypothesis="Added after seeing exp-133 (not before): if what carries is the separate idea of 'a run of the length I am told', then a network taught k=2 and k=4 should do better on k=3 than one taught only k=4, and much better than one whose k=2 and k=4 games had coin-flip winners. Belief about 60%. " + NET,
    prediction={"all": [
        {"measure": "zero", "arm": "runk_mix24_to_k3", "is": ">", "than_arm": "runk_k4only_to_k3", "times": 1.0},
        {"measure": "zero", "arm": "runk_mix24_to_k3", "is": ">", "than_arm": "runk_rwmix24_to_k3", "times": 1.0},
        {"measure": "games_to_090", "arm": "runk_mix24_to_k3", "is": "<", "than_arm": "runk_rwmix24_to_k3", "times": 0.8}]},
    arms={"runk_mix24_to_k3": "from exp-133", "runk_k4only_to_k3": "runk network taught only k=4 (to 0.90, cap 9,000 games), then k=3",
          "runk_rwmix24_to_k3": "k=2 and k=4 taught with coin-flip winners, then k=3"},
    tasks=["4 in a row (4x4)", "3 in a row (4x4)"], budget={"games_target": 9000, "games_stage_cap": 9000})

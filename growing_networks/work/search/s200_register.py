"""Registers s200 before the search (search3.py) and the held-back comparison (final3.py) run. Run once."""
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from swarm import protocol  # noqa: E402

prediction = {"all": [
    # an explicit reward for nodes two skills depend on gives more shared nodes than work alone
    {"measure": "shared_hb3", "arm": "top10_B", "is": ">", "than_arm": "top10_A", "times": 1.2},
    # something learns without gradient descent: the best strategy whose strengths never use a passed-back error
    # masters at least 90% of held-back three-input skills
    {"measure": "mastered_hb3", "arm": "best_no_backprop", "is": ">=", "value": 0.9},
    # the one local rule found on small networks keeps working on larger ones: on 4-input sequences of 8 skills
    # with twice the node allowance, the best local strategy keeps at least 90% of the best global strategy's mastery
    {"measure": "mastered_scale", "arm": "best_local", "is": ">=", "than_arm": "best_global", "times": 0.9},
]}
protocol.register(dict(
    id="s200-search-work-reuse-strength-rules-local", agent="search",
    question="Ranked on mastery first and then work (connection uses, tests included), with or without an extra "
             "reward per node two skills depend on: which shares more? Does any strategy learn without gradient "
             "descent? Does one local rule, applied at every node, keep working on larger networks?",
    hypothesis="Work already pushes toward small shared networks, and an explicit reward for shared nodes adds "
               "a little more sharing. Output-only error rules with random or perturbation-trained hidden nodes "
               "can master three-input skills because the network grows aligned nodes. A local rule loses some "
               "mastery when the network and tasks grow.",
    prediction=prediction,
    arms={"top10_A": "the 10 best by stage two under score A (mastery tier 0.02, then least work)",
          "top10_B": "the 10 best by stage two under score B (mastery tier, then least work x 0.8^shared nodes)",
          "best_no_backprop": "best by stage-two score A among strength rules 3, 4, 6 (no error passed back)",
          "best_local": "best by stage-two score A among strategies with the one local rule",
          "best_global": "best by stage-two score A among gradient strategies with the global stall test",
          "hand rules": "round two's renderings (grow-when-stuck, freeze-and-read, freeze-read-prune), gradient steps"},
    tasks=["found-on: seqs3.make_set(1, 3, [4,4,5,6,6,8])", "HB3: seqs3.make_set(21, 3, [4,5,6,6,7,8]) cap 300",
           "HB4: seqs3.make_set(22, 4, [4,6,8]) cap 600", "WALL: the 12 gr019 functions alone, cap 2000",
           "SCALE: seqs3.make_set(23, 4, [8,8,8]) cap 600, hmax doubled, up to 16 hidden nodes"],
    representation="signed (+1/-1 inputs and targets, one output node per skill)",
    seeds=[0, 1, 2, 3, 4],
    budget={"search": "about 50,000 random strategies, one network seed, cap 300 steps per skill",
            "stage two": "best 1000 by each score, 4 fresh network seeds", "held back": "5 network-seed replicates"},
    command="taskset -c 7 python growing_networks/work/search/search3.py 0 0 50 500 (and proc 1 on core 15); "
            "stage3.py; final3.py",
    script="growing_networks/work/search/search3.py",
    components=protocol.component_versions(["network", "task ladder", "representation", "evaluator",
                                            "experiment protocol", "verdict calculator"]),
    source="s100; ROUND3.md (work, reuse incentive, local rule theme); ideas i001, i003, i025",
))
print("registered")

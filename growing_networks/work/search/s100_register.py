"""Registers s100 before the held-back comparison (final2.py) runs. Run once."""
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from swarm import protocol  # noqa: E402

prediction = {"all": [
    # carry-over is learned: the best found strategy saves at least 30% of the examples on a related later task
    {"measure": "saving_hb3", "arm": "search_best", "is": ">=", "value": 0.3},
    # round one's best could never carry over (new node feeds only the task being learned, reads no old node)
    {"measure": "saving_hb3", "arm": "round1_best", "is": "<", "value": 0.1},
    # the best found strategy ties or beats the hand-written freeze-and-read rule on tasks still mastered
    {"measure": "mastered_hb3", "arm": "search_best", "is": ">=", "than_arm": "growth_freeze_read", "times": 0.98},
    # and beats round one's best on tasks still mastered, on four-input sequences it never saw
    {"measure": "mastered_hb4", "arm": "search_best", "is": ">", "than_arm": "round1_best", "times": 1.0},
]}
protocol.register(dict(
    id="s100-search-with-carry-over", agent="search",
    question="With carry-over in the score, a harder exam and a family that contains the hand-written rules, "
             "does random search beat, tie or rediscover the hand-written rules on held-back sequences?",
    hypothesis="Search will keep the cheap habits of round one (grow early, big or aligned start, prune) and add "
               "'a new skill may read old nodes, with the nodes it reads frozen'. Then it ties the hand-written "
               "freeze-and-read rule on tasks mastered and is not clearly better.",
    prediction=prediction,
    arms={"search_best": "best strategy by found-on fitness (3-input exam, cap 300 steps per task)",
          "round1_best": "round one's best strategy (reads no old node), re-scored on the same held-back sets",
          "growth_freeze_read": "growth's rule written in the family: new skill reads old nodes, freeze what old skills depend on, aligned node when the correction stops falling",
          "g000": "grow-when-stuck, the first hand-written rule"},
    tasks=["3-input related and unrelated sequences (fresh)", "4-input sequences (held back)",
           "length-4 and reversed sequences (held back)"],
    representation="signed",
    seeds=[0, 1, 2, 3, 4],
    budget={"found_on_cap_steps_per_task": 300, "held_back_cap": "300 (3-input), 600 (4-input)", "strategies": "about 70,000 random"},
    command="python growing_networks/work/search/final2.py",
    script="growing_networks/work/search/final2.py",
    components=protocol.component_versions(["network", "task ladder", "representation", "evaluator",
                                            "experiment protocol", "verdict calculator"]),
    source="round one s000; growth gr006 and gr008; language gnlang family",
))
print("registered")

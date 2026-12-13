"""w007: is it the predictor, or just having a model? Same watching as w005's learner b (same random pushes, same planning, same test),
but the model is a plain memory of the transitions seen: a (state, push) never seen goes nowhere. The predictor can answer questions it
was never shown; the memory cannot."""
from h import *
from control import *
import numpy as np

DT = {t: distances(TRUE_NX, TASKS[t]) for t in TASKS}
ST = {t: starts_of(TASKS[t], DT[t]) for t in TASKS}


def run_one(seed):
    solved, opt = table_model_learner(list(TASKS), ST, DT, seed)
    m = {"tries": solved["base"], "tries_optimal": opt["base"]}
    for t in ("new1", "new2", "new3"): m[f"watch_alone_{t}"] = solved[t]
    return {"memory_model": m}


def table(results):
    for arm, ms in results["arms"].items():
        print(arm, {m: med(v) for m, v in ms.items()})
        print("   never solved within 1200 watched steps:", {m: sum(x is None for x in v) for m, v in ms.items()})


EXP = dict(
    id="w007-memory-model-control", representation="state table of watched transitions (no network)",
    question="With the same random watching and the same planning, does a plain memory of the transitions seen need as little watching as the grown predictor to solve every start of the base control task?",
    hypothesis="Random watching sees each of the 336 questions only by chance, so a memory leaves holes where the plan needs a transition, and needs several hundred watched steps. The predictor fills the holes by generalising, so it needs fewer (the predictor's medians from w005 are 150 watched steps to solve every start and 650 to solve every start in the fewest steps; these two numbers are the thresholds below; on development seeds 100 to 102 the memory solved at 150 to 200, so this prediction is a close call).",
    prediction={"all": [
        {"measure": "tries", "arm": "memory_model", "is": ">", "value": 150},
        {"measure": "tries_optimal", "arm": "memory_model", "is": ">", "value": 650},
    ]},
    arms={"memory_model": "watch random pushes; plan over the transitions seen; unseen ones go nowhere"},
    tasks=["base: reach (11, stop) from every start"],
    budget={"max_watch": 1200, "episode_cap": 40, "starts": 111},
    source="control for w005",
    notes="The comparison with the predictor is across experiments (w005, same seeds and same stream of watched pushes). Never solved within 1200 counts as infinity.")

if __name__ == "__main__":
    main(EXP, run_one, table)

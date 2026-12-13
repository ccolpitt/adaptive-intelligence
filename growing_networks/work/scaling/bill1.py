"""Take the baseline bill apart (sc001). Prints a table and returns per-seed arrays for the registered prediction."""
import json, sys, numpy as np
from pathlib import Path
R = Path(__file__).resolve().parent / "res"
SEEDS = [0, 10**9]


def rows(n, arm="base", fam="c_ops", tag=""):
    out = [json.loads(l) for l in open(R / f"{fam}_{n}_{arm}{tag}.jsonl")]
    return [r for r in out if SEEDS[0] <= r["seed"] < SEEDS[1]]


def terms(n, arm="base", **kw):
    rs = rows(n, arm, **kw); out = {}
    st = lambda r, k: sum(s.get(k, 0) for s in r["stages"])
    out["new"] = [st(r, "train_new") for r in rs]; out["lessons"] = [st(r, "train_old") for r in rs]; out["tests"] = [st(r, "test") for r in rs]
    out["extra"] = [st(r, "extra") for r in rs]; out["total"] = [r["compute"] for r in rs]; out["sep"] = [r["sep"] for r in rs]
    out["slips"] = [r["slips"] for r in rs]; out["steps"] = [st(r, "steps") for r in rs]
    out["alone_steps"] = [st(r, "alone_steps") for r in rs]
    out["sepsteps"] = [sum(r["sepsteps"]) for r in rs]; out["C"] = [r["C"] for r in rs]; out["sepC"] = [np.mean(r["sepC"]) for r in rs]
    out["ok"] = [r["ok"] for r in rs]; out["ratio"] = [r["ratio"] for r in rs]
    return out


if __name__ == "__main__":
    SEEDS[:] = [600, 610]
    res = {}
    print("n | N C(shared) vs mean C(sep) | new | lessons | tests | total | sep | ratio | slips | steps shared / alone-same-size / sep | all ok")
    for n in [2, 4, 8, 16]:
        t = terms(n); m = lambda k: float(np.median(t[k]))
        print(f"{n} | C {m('C'):.0f} vs {m('sepC'):.0f} | new {m('new'):.2e} | lessons {m('lessons'):.2e} | tests {m('tests'):.2e} | total {m('total'):.2e} | sep {m('sep'):.2e} | ratio {m('ratio'):.1f} | slips {m('slips'):.0f} | steps {m('steps'):.0f} / {m('alone_steps'):.0f} / {m('sepsteps'):.0f} | {sum(t['ok'])}/10")
        res[n] = t
    # per stage slowdown at stage 16
    rs = rows(16); sl = [r["stages"][-1]["steps"] / max(1, r["stages"][-1]["alone_steps"]) for r in rs]
    print("stage16 step slowdown (shared steps / alone steps, same size):", np.round(sl, 1), "median", np.median(sl))
    res16 = [[s["steps"] for s in r["stages"]] for r in rs]; al = [[s["alone_steps"] for s in r["stages"]] for r in rs]
    print("median steps per stage shared:", np.median(res16, 0).astype(int).tolist()); print("median steps per stage alone  :", np.median(al, 0).astype(int).tolist())
    print("median slips per stage:", np.median([[s["slips"] for s in r["stages"]] for r in rs], 0).tolist())
    arms = {"new_task_16": res[16]["new"], "lessons_16": res[16]["lessons"], "tests_16": res[16]["tests"], "new_task_4": res[4]["new"], "lessons_4": res[4]["lessons"], "tests_4": res[4]["tests"], "stage16": sl}
    print(json.dumps({"arms": {k: {"compute" if k != "stage16" else "step_slowdown": [float(x) for x in v]} for k, v in arms.items()}})[:200])
    json.dump({"arms": {k: {"compute" if k != "stage16" else "step_slowdown": [float(x) for x in v]} for k, v in arms.items()}}, open(R / "sc001_results.json", "w"))

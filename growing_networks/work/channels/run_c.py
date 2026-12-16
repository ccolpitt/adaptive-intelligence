"""Runner for the channels experiments. Usage: run_c.py <exp> <arm> <seed> ...   Appends one json line per run to results/<exp>.jsonl (skips finished ones)."""
import sys, json, os
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
import ch
RES = Path(__file__).parent / "results"; RES.mkdir(exist_ok=True)
TR = ch.TRAIN_BANK + ch.TRAIN_ACTION
UN = ch.UNTAUGHT_BANK + ch.UNTAUGHT_ACTION

def done(exp):
    p = RES / f"{exp}.jsonl"
    return {(r["arm"], r["seed"], r.get("task")) for r in map(json.loads, p.read_text().splitlines())} if p.exists() else set()

def save(exp, r):
    r = {k: v for k, v in r.items() if k not in ("net", "data")}
    with open(RES / f"{exp}.jsonl", "a") as f:
        f.write(json.dumps(r, default=lambda o: o.item() if hasattr(o, "item") else str(o)) + "\n")

if __name__ == "__main__":
    exp = sys.argv[1]; arms = sys.argv[2].split(","); seeds = [int(x) for x in sys.argv[3].split(",")]
    cap = int(os.environ.get("CAP", 3000))
    d = done(exp)
    for seed in seeds:
        for arm in arms:
            if exp.startswith("c4"):
                hidden = int(arm.split("h")[1]); 
                tasks = TR + [ch.GAME]
                for t in tasks:
                    if (arm, seed, t) in d: continue
                    if t == ch.GAME:
                        r = ch.run(seed, "fixed", [], [], rounds=cap, hidden=hidden, with_game=True)
                    else:
                        r = ch.run(seed, "fixed", [t], [], rounds=cap, hidden=hidden, with_game=False)
                    r["arm"] = arm; r["task"] = t
                    r["train_final"] = {k: v["acc"] for k, v in r["train_final"].items()}
                    for k in ("hold", "untaught", "untaught_nowords", "train_nowords"): r.pop(k, None)
                    save(exp, r); print(exp, arm, seed, t, r["rounds_run"], flush=True)
                continue
            if (arm, seed, None) in d: continue
            if exp == "c5":
                U5 = [t for t in UN if t != "n_add_check"]
                tr = TR + (["n_add_check", "mul_check", "add3_check"] if arm == "checks" else [])
                r = ch.run(seed, "right", tr, U5, rounds=cap)
                r["arm"] = arm; r["task"] = None
                save(exp, r)
                print(exp, arm, seed, "rounds", r["rounds_run"], flush=True)
                continue
            if exp in ("c6", "c7", "c8") or exp.startswith("x"):
                T6 = ["n_add", "count4", "n_sub", "add3", "n_max", "n_less", "n_equal", "parity3", "majority3", "go_to_target", "stay_inside"]
                fing = arm.endswith("+f"); a = arm.replace("+f", "")
                r = ch.run(seed, a, T6, ["n_mul", "go_away", "n_plus_one_check"], rounds=1500, with_game=False, fingers=fing)
                r["arm"] = arm; r["task"] = None
                save(exp, r)
                print(exp, arm, seed, "rounds", r["rounds_run"], flush=True)
                continue
            fing = arm.endswith("+f"); a = arm.replace("+f", "")
            r = ch.run(seed, a, TR, UN, rounds=cap, fingers=fing)
            r["arm"] = arm; r["task"] = None
            save(exp, r)
            lr = r["learned_round"]
            print(exp, arm, seed, "rounds", r["rounds_run"], "learned", sum(v is not None for v in lr.values()), "/", len(lr), flush=True)

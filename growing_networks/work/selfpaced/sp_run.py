"""Usage: sp_run.py <out.json> <seeds comma> <H> <arms comma>   (resumable; one row per arm|seed|H)
arms: chooser_lp fixed_all fixed_slip sp_base sp_adapt sp_sample sp_topk sp_adapt_sample sp_grow ... (see ARMS)"""
import sys, json, time
sys.dont_write_bytecode = True
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import sp
import ch_run

ARMS = {
 "sp_base": dict(),                                              # tests of all believed-right tasks, every 25 steps, full
 "sp_adapt": dict(adaptive=True),                                # period 5..50: doubles after a clean test, resets after a slip / new task
 "sp_sample": dict(frac=0.25),
 "sp_topk": dict(topk=2, tau0=10),
 "sp_adapt_sample": dict(adaptive=True, frac=0.25),
 "sp_adapt_topk": dict(adaptive=True, topk=2),
 "sp_adapt_sample_topk": dict(adaptive=True, frac=0.25, topk=3),
 "sp_grow": dict(grow=4, win=30),
 "sp_t10": dict(tau0=10), "sp_t50": dict(tau0=50),
}

def run_arm(arm, seed, H, tasks=None, cap=None):
    tasks = tasks or sp.ladder_tasks()
    if arm == "chooser_lp":
        r = ch_run.run("lp", seed, H); r["arm"] = arm; r["slips"] = r["revisits"]; return r
    if arm == "fixed_all": return sp.run_fixed_all(tasks, seed, H)
    if arm == "fixed_slip": return sp.run_fixed_slip(tasks, seed, H)
    cfg = dict(ARMS[arm.split("+")[0]])
    for part in arm.split("+")[1:]:
        k, v = part.split("=")
        cfg[k] = (v == "True") if v in ("True", "False") else (float(v) if "." in v else int(v))
    r = sp.run_sp(tasks, seed, H, cfg, **({"cap": cap} if cap else {})); r["arm"] = arm; return r

if __name__ == "__main__":
    out = Path(sys.argv[1]); seeds = [int(s) for s in sys.argv[2].split(",")]; H = int(sys.argv[3]); arms = sys.argv[4].split(",")
    rows = json.loads(out.read_text()) if out.exists() else {}
    for a in arms:
        for s in seeds:
            k = f"{a}|{s}|{H}"
            if k in rows: continue
            t0 = time.time(); r = run_arm(a, s, H); r["secs"] = round(time.time() - t0, 1); rows[k] = r
            out.write_text(json.dumps(rows))
            print(k, "solved" if r["solved"] else "FAILED", "steps", r["steps"], "work %.3g" % r["work"], "slips", r["slips"], r["secs"], "s", flush=True)

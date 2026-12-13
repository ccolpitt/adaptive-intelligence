"""ladder round five runner. Each job is (arm, seed); results go to l6_results.json after every job (resumable).
Arms:  climb:<head>:<hid>[:<loss>]   one network, 16 tasks in order, binary numbers; <head>/<hid> = all|8|16|32|mass|none
       alone:<flat|deep>[:<loss>]    16 fresh networks, one task each (flat = new nodes read inputs only;
                                     deep = a task's later new nodes may read its own earlier new nodes)
       climbn:<head>:<hid>           as climb, but a new node may read only the kept earlier nodes, not the task's own earlier new nodes
       alone:<flat|deep>:ce:<cap>    as alone, with every task allowed <cap> steps (the default caps are 6000 for small tasks, 40000 for big)
       climbc / climbnc              as climb / climbn, with small tasks allowed 20000 steps (cap 6000 otherwise; a run that never reaches the cap is identical in both)
       shared:<head>:<hid>           the climb on one shared yes/no output and one shared number output (l6shared.py)
Usage: taskset -c 4 .venv/bin/python growing_networks/work/ladder/l6_run.py <seeds comma list> <arm> [<arm> ...]"""
import json, sys, time
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import l6core
OUT = HERE / "l6_results.json"


def pol(x):
    return x if x in ("all", "none", "mass") else int(x)


def run_job(arm, seed):
    p = arm.split(":")
    if p[0] == "shared":
        import l6shared
        _, rows = l6shared.climb("binary", seed, head_policy=pol(p[1]), hid_policy=pol(p[2]))
    elif p[0] in ("climb", "climbn", "climbc", "climbnc"):
        loss = p[3] if len(p) > 3 else "ce"
        _, rows = l6core.climb("binary", seed, loss=loss, head_policy=pol(p[1]), hid_policy=pol(p[2]),
                                own_src=(p[0] in ("climb", "climbc")),
                                max_steps=(20000 if p[0].endswith("c") else None))
    else:
        loss = p[2] if len(p) > 2 else "ce"
        cap = int(p[3]) if len(p) > 3 else None
        rows = []
        for r in l6core.RUNGS:
            _, rr = l6core.climb("binary", seed, rungs=[r], loss=loss, head_policy="all",
                                 hid_policy="none" if p[1] == "flat" else "all",
                                 max_steps=cap)
            rows.append(rr[0])
    return rows


if __name__ == "__main__":
    seeds = [int(s) for s in sys.argv[1].split(",")]
    for arm in sys.argv[2:]:
        for seed in seeds:
            done = json.loads(OUT.read_text()) if OUT.exists() else {}
            key = f"{arm}|{seed}"
            if key in done:
                continue
            t = time.time()
            rows = run_job(arm, seed)
            done = json.loads(OUT.read_text()) if OUT.exists() else {}
            done[key] = dict(rows=rows, secs=time.time() - t)
            OUT.write_text(json.dumps(done))
            print(key, round(time.time() - t), "s", flush=True)

"""f001: how does the expected cost to answer grow with the number of tasks on one network, and what do separate networks cost when the chooser is counted?
Usage: f001_growth.py [--dry] [--seeds 12500,12501,...] [--Ks 2,4,8,16,32,64]
--dry: does not register or report; rows go to f001_rows_dry.json. Resumable (rows already in the rows file are skipped)."""
import sys, json, time
from pathlib import Path
import numpy as np
from flib import *
from swarm import protocol

EID = "f001-growth-law"
dry = "--dry" in sys.argv
def opt(name, default):
    return sys.argv[sys.argv.index(name) + 1] if name in sys.argv else default
SEEDS = [int(s) for s in opt("--seeds", "12500,12501,12502,12503,12504,12505").split(",")]
KS = [int(k) for k in opt("--Ks", "2,4,8,16,32,64").split(",")]
ARMS = {"H128": lambda K: 128, "Hgrow": lambda K: int(min(256, max(16, 4 * K)))}
ROWS = HERE / ("f001_rows_dry.json" if dry else "f001_rows.json")
LAM = 0.01


def run(T, sep, s, arm, K):
    idx = draw(T, K, s * 1000 + K)
    S = subset(T, idx)
    H = ARMS[arm](K)
    net = ENet(H, 16, s * 31 + K)
    t0 = time.time()
    r = train(net, S["Y"], S["C"], lam_vector(np.full(K, 1.0 / K), LAM, 0), max_steps=8000)
    m = measure(net, S["Y"], S["C"])
    loop, setup = costs(net, m["nopen"])
    p = np.full(K, 1.0 / K)
    hid = np.array(sep["hidden"])[idx]
    sep_loop = 9.0 * hid + 1
    chooser = KI * K + K                                   # one layer: the instruction (15 numbers) into one neuron per network, then the largest wins
    fr = r["first_right"]
    tm = time_shared(net, S["C"]); ts = time_separate(hid)
    d = dict(seed=s, arm=arm, K=K, H=H, tasks=[S["names"][i] for i in range(K)], kept=m["kept"], all_right=int(m["kept"] == K), steps=r["steps"],
             exposures_median=float(np.median(fr[fr > 0])) if (fr > 0).any() else None, exposures_max=int(fr.max()) if (fr > 0).all() else None,
             train_compute=r["compute"], open_mean=float(m["nopen"].mean()), used=m["used"], tasks_per_used=float(m["nopen"].sum() / max(m["used"], 1)),
             loop_cost=expected(loop, p), batch_cost=expected(loop + setup / 256, p), single_cost=expected(loop + setup, p),
             sep_loop=expected(sep_loop, p), sep_chooser_single=float(chooser), sep_chooser_batch=chooser / 256,
             sep_batch_cost=expected(sep_loop, p) + chooser / 256, sep_single_cost=expected(sep_loop, p) + chooser,
             ratio_loop=expected(loop, p) / expected(sep_loop, p),
             ratio_batch=expected(loop + setup / 256, p) / (expected(sep_loop, p) + chooser / 256),
             ratio_single=expected(loop + setup, p) / (expected(sep_loop, p) + chooser),
             memory=net.memory(m["used"]), sep_memory=float(np.sum(10 * hid + 1) + KI * K + K), memory_ratio=net.memory(m["used"]) / float(np.sum(10 * hid + 1) + KI * K + K),
             sep_hidden_mean=float(hid.mean()),
             learn_ratio_final=r["compute"] / float(np.sum(np.array(sep["final"])[idx])), learn_ratio_search=r["compute"] / float(np.sum(np.array(sep["search"])[idx])),
             sec_shared=float(tm.mean()), sec_separate=float(ts.mean()), sec_ratio=float(tm.mean() / ts.mean()), secs=time.time() - t0,
             nopen=m["nopen"].tolist())
    return d


def main():
    sep = json.load(open(HERE / "sep_pool.json"))
    T = make_pool()
    rows = json.load(open(ROWS)) if ROWS.exists() else []
    done = {(r["seed"], r["arm"], r["K"]) for r in rows}
    for s in SEEDS:
        for K in KS:
            for arm in ARMS:
                if (s, arm, K) in done:
                    continue
                d = run(T, sep, s, arm, K)
                rows.append(d)
                json.dump(rows, open(ROWS, "w"))
                print(s, arm, K, {k: (round(v, 3) if isinstance(v, float) else v) for k, v in d.items() if k not in ("tasks", "nopen")}, flush=True)
    # ------------------------------------------------------------------ results for the verdict
    KEYS = ["kept", "all_right", "exposures_median", "open_mean", "loop_cost", "batch_cost", "single_cost", "ratio_loop", "ratio_batch", "ratio_single", "memory_ratio",
            "learn_ratio_final", "learn_ratio_search", "sec_ratio", "tasks_per_used"]
    res = {"arms": {}}
    for arm in ARMS:
        for K in KS:
            sel = [r for r in rows if r["arm"] == arm and r["K"] == K and r["seed"] in SEEDS]
            res["arms"][f"{arm}_K{K}"] = {k: [r[k] for r in sorted(sel, key=lambda r: r["seed"])] for k in KEYS}
        for kind in ("loop_cost", "batch_cost", "single_cost"):
            fits = []
            for s in SEEDS:
                sel = sorted([r for r in rows if r["arm"] == arm and r["seed"] == s], key=lambda r: r["K"])
                fits.append(fit_growth([r["K"] for r in sel], [r[kind] for r in sel]))
            res["arms"][f"fit_{arm}_{kind}"] = dict(sse_ratio=[f["sse_ratio_log_over_linear"] for f in fits], fits=fits)
    json.dump(res, open(HERE / ("f001_results_dry.json" if dry else "f001_results.json"), "w"))
    if not dry:
        pred = json.load(open(HERE / "f001_prediction.json"))
        j = protocol.judge(pred, res)
        print(j["verdict"], json.dumps(j["parts"]))
        protocol.report(EID, res, notes="Rows: growing_networks/work/frequency/f001_rows.json")


main()

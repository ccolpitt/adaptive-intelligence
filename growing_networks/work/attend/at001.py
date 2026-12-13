"""at001: does a network with an attention step over the window learn the arithmetic language (last symbol of all 235 sentences right)?
Cost against the window network (same code, no head) and the round-seven fixed-position network. Also the shares (step 5) and the
separate-scoring-weights-per-slot control (step 6, training cost only; held-back in at002).
Run: taskset -c 3 .venv/bin/python growing_networks/work/attend/at001.py [--dry] [--seeds ...]  (--dry registers and writes nothing registered)"""
import sys, json, argparse
sys.dont_write_bytecode = True
import numpy as np
D = __file__.rsplit("/", 1)[0]
sys.path.insert(0, D); sys.path.insert(0, D + "/../arith_language")
from att import *
import lang, reg9

ID = "at001-attention-learns-the-language"
ap = argparse.ArgumentParser()
ap.add_argument("--dry", action="store_true")
ap.add_argument("--seeds", type=int, nargs="*", default=list(range(9500, 9510)))
args = ap.parse_args()
CAP = 4000
from settings import ATT, WIN
ARMS = {"att": dict(h=ATT["h"], lr=ATT["lr"], kw=dict(heads=ATT["H"], dk=ATT["dk"], lag=ATT["lag"], qscale=ATT["qs"])),
        "att_sep": dict(h=ATT["h"], lr=ATT["lr"], kw=dict(heads=ATT["H"], dk=ATT["dk"], lag=ATT["lag"], qscale=ATT["qs"], sep=True)),
        "win4": dict(h=WIN["h"], lr=WIN["lr"], kw=dict(heads=0, win=True))}
pred = {"all": [
    {"measure": "mastered", "arm": "att", "is": ">=", "value": 0.9, "stat": "mean"},
    {"measure": "mastered", "arm": "win4", "is": ">=", "value": 0.9, "stat": "mean"},
    {"measure": "compute", "arm": "att", "is": ">", "than_arm": "win4", "times": 1.0},
    {"measure": "compute", "arm": "att", "is": "<", "than_arm": "fixed", "times": 6.0},
    {"measure": "mastered", "arm": "att_sep", "is": ">=", "value": 0.9, "stat": "mean"},
]}
reg9.register(ID, "Does a network that gives the answer through an attention step over the window of the last 4 symbols (a query-key product, a softmax, a weighted sum of symbol vectors, one scoring circuit reused at every slot) learn every one of 235 arithmetic sentences, and at what cost against a plain window and against fixed positions?",
    "The step is a part offered ready-made; it adds work per question (queries, keys, scores, weighted sum) that a plain window does not have, so it should cost more than the plain window (round eight: 1.14 times fixed positions) but learn the same sentences. Three heads can find the operator and the first and second numbers wherever they are in the window. I expect it to master 10 of 10 seeds at between 1 and 6 times the work of fixed positions, with separate scoring weights per slot mastering as well.",
    pred, {a: json.dumps(v) for a, v in ARMS.items()} | {"fixed": "round-seven fixed-position network (lang.Net, 24 hidden, lr 0.05)"},
    ["less", "add", "sub", "next", "max"], args.seeds,
    {"cap_steps": CAP, "embedding_dim": 4, "window": 4, "settings": "cheapest of a grid that mastered 3 of 3 on seeds 9100-9102 (tune1.py)", "loss": "last symbol only"},
    "taskset -c 3 .venv/bin/python growing_networks/work/attend/at001.py", "growing_networks/work/attend/at001.py", dry=args.dry,
    follows=["sm001-smallest-memory"])
S = all_rows(KINDS)
ids, y = make_windows(S, 4)
kinds = np.array([k for k in KINDS for _ in range(len(sentences(k)))])
cls = sorted(set(y.tolist()))
res = {"arms": {a: {"mastered": [], "steps": [], "compute": [], "stored": [], "per_question": []} for a in list(ARMS) + ["fixed"]}, "shares": {}}
frows = lang.all_rows(lang.KINDS)
for seed in args.seeds:
    for a, c in ARMS.items():
        net = Net(c["h"], 4, np.random.default_rng(seed), cls, 4, **c["kw"])
        s = net.train(ids, y, CAP, c["lr"])
        d = res["arms"][a]
        d["mastered"].append(int(s is not None)); d["steps"].append(s); d["compute"].append(net.done_compute if s is not None else None)
        d["stored"].append(net.stored()); d["per_question"].append(net.question_cost())
        if a == "att" and s is not None:
            sh = net.shares(ids)           # list over heads of (N,4)
            for k in KINDS:
                res["shares"].setdefault(k, []).append([np.round(h_[kinds == k].mean(0), 3).tolist() for h_ in sh])
    net = lang.Net(24, 4, np.random.default_rng(seed), lang.classes_of(frows))
    s = net.train(frows, CAP, 0.05)
    d = res["arms"]["fixed"]
    d["mastered"].append(int(s is not None)); d["steps"].append(s); d["compute"].append(net.compute if s is not None else None)
    d["stored"].append(None); d["per_question"].append(net.per_q())
    print("seed", seed, {a: (res["arms"][a]["steps"][-1], res["arms"][a]["compute"][-1]) for a in res["arms"]}, flush=True)
for a, d in res["arms"].items():
    ok = [c for c in d["compute"] if c is not None]
    print(f"{a:8s} mastered {np.mean(d['mastered']):.2f} median steps {np.median([x for x in d['steps'] if x is not None]) if ok else None} median compute {np.median(ok) if ok else None}")
print(reg9.report(ID, res, "Compute = multiply-adds (training 3x forward, one forward per mastery check every 10 steps); a plain window network and the attention network are charged for the one step that gives the answer. 'shares' = for each sentence kind, per head, the mean share on each window slot (slot 0 is the '=' just read, slot 1 the symbol before it, ...), one list per mastered seed.", dry=args.dry))
json.dump(res, open(D + "/" + ("at001_dry_results.json" if args.dry else "at001_results.json"), "w"))

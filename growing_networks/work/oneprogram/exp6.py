"""exp6.py (op006): does computing only the neurons open for the batch while learning cut the learning cost, in formula and in seconds?
Usage: exp6.py <brackets|ladder|chain> <seeds comma> <out.json>"""
import sys, os, json, time
sys.dont_write_bytecode = True
H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, H)
import op, exp

if __name__ == "__main__":
    which, seeds, path = sys.argv[1], [int(s) for s in sys.argv[2].split(",")], sys.argv[3]
    rows = json.load(open(path)) if os.path.exists(path) else {}
    for s in seeds:
        if str(s) in rows: continue
        tasks, D, K, vocab = op.build_menu(exp.SETS[which]); V = len(vocab); r = {}
        for arm, hp in (("full", {}), ("train_skip", {"train_skip": True})):
            L = op.Learner(tasks, D, K, V, s, hp); x = L.run(); x.pop("log")
            r[arm] = dict(all_ok=x["all_ok"], ledger=x["ledger_total"], seconds=x["seconds"], H=x["H"], expo_all=x["expo_all"])
        rows[str(s)] = r; json.dump(rows, open(path + ".tmp", "w")); os.replace(path + ".tmp", path)
        print(which, s, {a: (v["all_ok"], round(v["seconds"], 2), "%.3g" % v["ledger"]) for a, v in r.items()}, flush=True)

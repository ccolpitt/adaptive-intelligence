"""chains.py OUT.jsonl SEEDS  -- the snowball test: teach each chain in order on ONE network; for every position the exposures of that task
given the earlier tasks of the chain, against (a) the same task alone, (b) after unrelated tasks (one unrelated task per earlier chain task, stepping's choice of
the unrelated task by matched exposures), and (c) the same chain on a network that may not read (variant F: fresh and protected).  20261216"""
import sys, os, json, time
sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, "..", "stepping"))
import call, st, links, torch, numpy as np
CH = [list(c) for c in links.CHAINS] + [["copy", "count2", "count3", "count4", "count5", "count6"], ["copy", "count2", "count3", "count4", "count5", "count6", "parity6"],
      ["and", "and3", "and4", "echo"], ["n_plus_one", "plus_two", "plus_three", "plus_four"]]
CH[0] = ["count3", "count4", "count5", "count6"]
if __name__ == "__main__":
    out, s = sys.argv[1], sys.argv[2]
    ARMS = sys.argv[3].split(",") if len(sys.argv) > 3 else ["alone", "R", "F", "ctrl"]
    only = sys.argv[4].split(",") if len(sys.argv) > 4 else None
    seeds = list(range(int(s.split("-")[0]), int(s.split("-")[1]) + 1))
    cal = json.load(open(os.path.join(HERE, "..", "stepping", "cal_all.json")))
    done = set()
    if os.path.exists(out):
        for l in open(out):
            r = json.loads(l); done.add((r["chain"], r["seed"], r["arm"]))
    f = open(out, "a")


def seq(tasks, order, sd, read, freeze=True, ans_only=False):
    D = max(st.tdata(n)["width"] for n in order); net = call.CNet(D, sd, read=read, freeze=freeze, ans_only=ans_only); Es = []; Cs = []
    for t in tasks:
        td = st.tdata(t); c0 = net.compute
        r = call.learn(net, t, torch.tensor(st.padded(t, D)), torch.tensor(td["Y"]), np.arange(td["q"]), max_steps=6000)
        Es.append(r["E"] if r["ok"] else None); Cs.append(net.compute - c0)
    return Es, Cs, net.n_params()


if __name__ == "__main__":
    for ch in CH:
        key = "->".join(ch)
        if only and ch[-1] not in only: continue
        ctrl = []
        for i, t in enumerate(ch):
            pri = []
            for j in range(i):
                c = links.pick_c(ch[j], t, cal)
                if c not in pri: pri.append(c)
            ctrl.append(pri)
        order = list(dict.fromkeys(ch + [c for p in ctrl for c in p]))
        for sd in seeds:
            t0 = time.time()
            for arm in ARMS:
                if (key, sd, arm) in done: continue
                if arm == "alone":
                    res = [seq([t], order, sd, True) for t in ch]; Es = [r[0][0] for r in res]; Cs = [r[1][0] for r in res]; P = sum(r[2] for r in res)
                elif arm == "R": Es, Cs, P = seq(ch, order, sd, True)
                elif arm == "F": Es, Cs, P = seq(ch, order, sd, False)
                elif arm == "S": Es, Cs, P = seq(ch, order, sd, True, ans_only=True)
                elif arm == "ctrlS":
                    Es, Cs = [], []
                    for i, t in enumerate(ch):
                        e, c, _ = seq(ctrl[i] + [t], order, sd, True, ans_only=True); Es.append(e[-1]); Cs.append(c[-1])
                    P = None
                else:
                    Es, Cs = [], []
                    for i, t in enumerate(ch):
                        e, c, _ = seq(ctrl[i] + [t], order, sd, True); Es.append(e[-1]); Cs.append(c[-1])
                    P = None
                f.write(json.dumps(dict(chain=key, tasks=ch, seed=sd, arm=arm, E=Es, compute=Cs, params=P)) + "\n"); f.flush()
            print(key, sd, "%.0fs" % (time.time() - t0), flush=True)

"""Tasks 5 and 6: for the chosen shared network, train it on given seeds (rows are not saved), then
 (a) switch off each hidden neuron in turn and see which of B2, B3, B4 (and every other task) go wrong: a neuron is 'needed' by a task when
     switching it off makes at least one question of that task wrong;
 (b) multiplications to answer one question of each task: dense in the shared network, only the needed neurons of that task, and in the task's own
     separate network (setting from chosen.json arm sep_*).
Usage: analysis.py <shared_arm> <sep_arm> seed [seed ...]   (prints; results also appended to analysis_<shared_arm>.jsonl)"""
import json, os, sys, torch, statistics as st
import dl
H = os.path.dirname(os.path.abspath(__file__))
ch = json.load(open(os.path.join(H, "chosen.json")))["arms"]
sh, sp = ch[sys.argv[1]]["cfg"], ch[sys.argv[2]]["cfg"]
D = dl.data()


@torch.no_grad()
def wrong_masked(net, t, off):
    d = D[t]; x = d["X"]
    h = net._layer(x, net.W1, net.b1, net.V1, net.e1, net.p1)
    if net.n2:
        h2 = net._layer(torch.cat([x, h], 1), net.W2, net.b2, net.V2, net.e2, net.p2); h = torch.cat([h, h2], 1)
    if off is not None:
        h = h.clone(); h[:, off] = 0
    k = "k_" + net.hk(t)
    out = h @ net.Wo[k].T + net.bo[k] + x @ (net.Do[k] * d["act"]).T
    return int((((out > 0) != (d["tgt"] > 0)).any(1)).sum())


for seed in map(int, sys.argv[3:]):
    r = dl.fit_sequence(dl.ORDER, sh["N"], seed, layers=sh["layers"], pf=tuple(sh["pf"]), lr=sh["lr"], test_every=sh.get("test_every", 10), n_old=sh.get("n_old", 2))
    net = dl.LAST["net"]; N = net.N
    need = {}
    for t in dl.ORDER:
        base = wrong_masked(net, t, None)
        need[t] = [i for i in range(N) if wrong_masked(net, t, [i]) > base]
    row = dict(seed=seed, ok=r["ok"], work=r["work"], N=N, needed={t: len(v) for t, v in need.items()})
    for a, b in (("B2", "B3"), ("B2", "B4"), ("B3", "B4")):
        row["overlap_" + a + b] = len(set(need[a]) & set(need[b]))
    row["all3"] = len(set(need["B2"]) & set(need["B3"]) & set(need["B4"]))
    row["union_B"] = len(set(need["B2"]) | set(need["B3"]) | set(need["B4"]))
    row["never_needed_by_any_task"] = N - len(set().union(*[set(v) for v in need.values()]))
    # multiplications per question (forward pass, connections), dense / needed neurons only / separate network
    perq = {}
    for t in dl.ORDER:
        d = D[t]; q = d["q"]; dense = net.cost(t) // q
        k = sp[t]; alone = dl.Net([t], k["N"], k["layers"], tuple(k.get("pf", [0, 0])), 0).cost(t) // q
        n = len(need[t]); a = d["a"]
        sparse = n * (a + 1) + d["O"] * (n + a + 1) if net.n2 == 0 and net.p1 == 0 else None
        perq[t] = dict(dense=dense, needed_only=sparse, alone=alone)
    row["per_question"] = perq
    open(os.path.join(H, f"analysis_{sys.argv[1]}.jsonl"), "a").write(json.dumps(row) + "\n")
    print(seed, "ok", r["ok"], "needed", row["needed"], "overlaps", {k: v for k, v in row.items() if k.startswith("overlap") or k in ("all3", "union_B", "never_needed_by_any_task")}, flush=True)
    for t in dl.ORDER:
        print("  ", t, perq[t], flush=True)

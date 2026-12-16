"""20261216 hardware, hw02: time the trained one-program network (net_<seed>.pt from real_net.py) in several forms. One core, one thread."""
import sys, time, json, statistics
sys.dont_write_bytecode = True
sys.path.insert(0, "/local/home/cmcol/projects/adaptive-intelligence/growing_networks/work/oneprogram")
sys.path.insert(0, "/local/home/cmcol/projects/adaptive-intelligence/growing_networks/work/hardware")
import torch, op
from bench1 import timeit
torch.set_num_threads(1)
HERE = "/local/home/cmcol/projects/adaptive-intelligence/growing_networks/work/hardware/"
names = ["copy", "not", "and", "or", "same", "different", "and_then_or", "n_equal", "n_less", "n_plus_one_check", "n_add", "c_all_ops", "B1", "B2", "B3", "B4"]
tasks, D, K, vocab = op.build_menu(names)
out = {}
for seed in range(13800, 13805):
    net = op.load_artifact(HERE + f"net_{seed}.pt"); net.eval()
    H = net.H
    with torch.no_grad():
        gates = [((t["d"] @ net.G + net.gb) > 0) for t in tasks]
        comp = []
        for t, g in zip(tasks, gates):
            on = g.nonzero().squeeze(1); comp.append((net.W[on].detach().clone(), net.b[on].detach().clone(), net.Wo[:, on].detach().clone()))
        # correctness: all forms give the same answers
        for t, g, (Wk, bk, Wok) in zip(tasks, gates, comp):
            a = net.forward_answer(t["x"], t["d"]); m = (g.float() * torch.tanh(t["x"] @ net.W.T + net.b)) @ net.Wo.T; c = torch.tanh(t["x"] @ Wk.T + bk) @ Wok.T
            assert torch.allclose(a, m, atol=1e-5) and torch.allclose(a, c, atol=1e-5)
        def t_masked():
            for t, g in zip(tasks, gates): (g.float() * torch.tanh(t["x"] @ net.W.T + net.b)) @ net.Wo.T
        def t_masked_with_gate():   # includes finding the gate from the instruction
            for t in tasks:
                g = ((t["d"] @ net.G + net.gb) > 0).float(); (g * torch.tanh(t["x"] @ net.W.T + net.b)) @ net.Wo.T
        def t_gather():
            for t in tasks: net.forward_answer(t["x"], t["d"])
        def t_comp():
            for t, (Wk, bk, Wok) in zip(tasks, comp): torch.tanh(t["x"] @ Wk.T + bk) @ Wok.T
        tm = timeit(t_masked); tg = timeit(t_gather); tc = timeit(t_comp); tmg = timeit(t_masked_with_gate)
        # all 16 tasks at once, padded batched multiply
        Q = max(len(t["x"]) for t in tasks); kmax = max(len(c[1]) for c in comp)
        X = torch.zeros(16, Q, D); Wp = torch.zeros(16, kmax, D); bp = torch.zeros(16, kmax); Wop = torch.zeros(16, kmax, net.V)
        for i, (t, (Wk, bk, Wok)) in enumerate(zip(tasks, comp)):
            X[i, :len(t["x"])] = t["x"]; k = len(bk); Wp[i, :k] = Wk; bp[i, :k] = bk; Wop[i, :k] = Wok.T
        def t_bmm(): torch.bmm(torch.tanh(torch.baddbmm(bp[:, None, :], X, Wp.transpose(1, 2))), Wop)
        Xall = torch.cat([t["x"] for t in tasks]); Dall = torch.cat([t["d"][None].expand(len(t["x"]), -1) for t in tasks])
        def t_one_masked():
            g = ((Dall @ net.G + net.gb) > 0).float(); (g * torch.tanh(Xall @ net.W.T + net.b)) @ net.Wo.T
        tb = timeit(t_bmm); to = timeit(t_one_masked)
        Y = torch.bmm(torch.tanh(torch.baddbmm(bp[:, None, :], X, Wp.transpose(1, 2))), Wop)
        for i, t in enumerate(tasks): assert torch.allclose(Y[i, :len(t["x"])], net.forward_answer(t["x"], t["d"]), atol=1e-5)
    # training step on one task: forward, backward, Adam
    def train_forms():
        t = tasks[10]; g = gates[10]; x = t["x"][:32]; y = t["y"][:32]
        P = lambda a: torch.nn.Parameter(a.detach().clone())
        W, b, Wo = P(net.W), P(net.b), P(net.Wo); gf = g.float()
        o1 = torch.optim.Adam([W, b, Wo], lr=0.01)
        def s_full():
            o1.zero_grad(); torch.nn.functional.cross_entropy((gf * torch.tanh(x @ W.T + b)) @ Wo.T, y).backward(); o1.step()
        on = g.nonzero().squeeze(1)
        W2, b2, Wo2 = P(net.W), P(net.b), P(net.Wo); o2 = torch.optim.Adam([W2, b2, Wo2], lr=0.01)
        def s_skip():
            o2.zero_grad(); torch.nn.functional.cross_entropy(torch.tanh(x @ W2[on].T + b2[on]) @ Wo2[:, on].T, y).backward(); o2.step()
        Wc, bc, Woc = P(net.W[on]), P(net.b[on]), P(net.Wo[:, on]); o3 = torch.optim.Adam([Wc, bc, Woc], lr=0.01)
        def s_comp():
            o3.zero_grad(); torch.nn.functional.cross_entropy(torch.tanh(x @ Wc.T + bc) @ Woc.T, y).backward(); o3.step()
        return timeit(s_full), timeit(s_skip), timeit(s_comp), int(len(on))
    sf, ss, sc, kopen = train_forms()
    out.setdefault("masked_dense", {}).setdefault("answer_time_ratio", []).append(1.0)
    out.setdefault("gather_open", {}).setdefault("answer_time_ratio", []).append(tg / tm)
    out.setdefault("compacted_per_task", {}).setdefault("answer_time_ratio", []).append(tc / tm)
    out.setdefault("batched_all_tasks", {}).setdefault("all16_time_ratio", []).append(tb / tg)
    raw = dict(H=H, open_mean=statistics.mean(int(g.sum()) for g in gates), t_masked_16tasks_s=tm, t_gather_16tasks_s=tg, t_comp_16tasks_s=tc, t_masked_incl_gate_s=tmg, t_bmm_16tasks_s=tb,
               t_one_masked_all_rows_s=to, bmm_vs_loop_compacted=tb / tc, one_masked_vs_loop_gather=to / tg, train_full_s=sf, train_skip_s=ss, train_compact_s=sc, train_open=kopen,
               per_task_us=dict(masked=tm / 16 * 1e6, gather=tg / 16 * 1e6, compacted=tc / 16 * 1e6), rows_per_task=statistics.mean(len(t["x"]) for t in tasks))
    out.setdefault("raw", []).append(raw); print(seed, raw, flush=True)
json.dump(out, open(HERE + "bench2_results.json", "w"), indent=1)

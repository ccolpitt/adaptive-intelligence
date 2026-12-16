"""20261216 hardware, hw03: cost of growing, of many small separate networks, and of a curvature step. One core, one thread."""
import sys, time, json, statistics
sys.dont_write_bytecode = True
sys.path.insert(0, "/local/home/cmcol/projects/adaptive-intelligence/growing_networks/work/hardware")
import torch
from bench1 import timeit
torch.set_num_threads(1)
HERE = "/local/home/cmcol/projects/adaptive-intelligence/growing_networks/work/hardware/"
D, K, V = 49, 48, 15
def grow_copy(Hfinal, step=2):
    W = torch.zeros(0, D); b = torch.zeros(0); Wo = torch.zeros(V, 0); G = torch.zeros(K, 0); gb = torch.zeros(0)
    t0 = time.perf_counter()
    for _ in range(Hfinal // step):
        W = torch.cat([W, torch.randn(step, D)]); b = torch.cat([b, torch.zeros(step)]); Wo = torch.cat([Wo, torch.zeros(V, step)], 1)
        G = torch.cat([G, torch.zeros(K, step)], 1); gb = torch.cat([gb, -torch.ones(step)])
    return time.perf_counter() - t0
def grow_spare(Hfinal, step=2):
    cap = 8; W = torch.zeros(cap, D); b = torch.zeros(cap); Wo = torch.zeros(V, cap); G = torch.zeros(K, cap); gb = torch.zeros(cap); H = 0
    t0 = time.perf_counter()
    for _ in range(Hfinal // step):
        if H + step > cap:
            old = cap; cap *= 2; W = torch.cat([W, torch.zeros(cap - old, D)]); b = torch.cat([b, torch.zeros(cap - old)]); Wo = torch.cat([Wo, torch.zeros(V, cap - old)], 1)
            G = torch.cat([G, torch.zeros(K, cap - old)], 1); gb = torch.cat([gb, torch.zeros(cap - old)])
        W[H:H + step] = torch.randn(step, D); b[H:H + step] = 0; Wo[:, H:H + step] = 0; G[:, H:H + step] = 0; gb[H:H + step] = -1; H += step
    return time.perf_counter() - t0
out = {}; raw = []
for seed in range(13810, 13820):
    torch.manual_seed(seed)
    gc = [min(grow_copy(400) for _ in range(3)), min(grow_copy(4000) for _ in range(2))]
    gs = [min(grow_spare(400) for _ in range(3)), min(grow_spare(4000) for _ in range(2))]
    # 16 separate small networks vs one batched multiply (width 24 each, 32 questions)
    k = 24; xs = torch.randn(16, 32, D); Ws = torch.randn(16, k, D); bs = torch.randn(16, k); Wos = torch.randn(16, k, V)
    def loop16():
        for i in range(16): torch.tanh(xs[i] @ Ws[i].T + bs[i]) @ Wos[i]
    def bat16(): torch.bmm(torch.tanh(torch.baddbmm(bs[:, None, :], xs, Ws.transpose(1, 2))), Wos)
    tl, tb = timeit(loop16), timeit(bat16)
    # curvature step vs Adam step at the trained network's size: 88 hidden, 32 questions
    H = 88; q = 32; x = torch.randn(q, D); y = torch.randint(0, V, (q,)); gate = (torch.rand(H) < 0.2).float()
    W = torch.randn(H, D) * 0.2; b = torch.zeros(H); Wo = torch.randn(V, H) * 0.1; p = H * D + H + V * H
    def f(theta):
        W_ = theta[:H * D].view(H, D); b_ = theta[H * D:H * D + H]; Wo_ = theta[H * D + H:].view(V, H)
        return ((gate * torch.tanh(x @ W_.T + b_)) @ Wo_.T)
    theta = torch.cat([W.flatten(), b, Wo.flatten()]); target = torch.nn.functional.one_hot(y, V).float()
    def curv_primal():
        J = torch.autograd.functional.jacobian(f, theta, vectorize=True).reshape(q * V, p); r = (f(theta) - target).reshape(-1)
        A = J.T @ J + 0.1 * torch.eye(p); torch.linalg.solve(A, J.T @ r)
    def curv_dual():
        J = torch.autograd.functional.jacobian(f, theta, vectorize=True).reshape(q * V, p); r = (f(theta) - target).reshape(-1)
        A = J @ J.T + 0.1 * torch.eye(q * V); J.T @ torch.linalg.solve(A, r)
    def jac_only(): torch.autograd.functional.jacobian(f, theta, vectorize=True)
    P = torch.nn.Parameter(theta.clone()); opt = torch.optim.Adam([P], lr=0.01)
    def adam():
        opt.zero_grad(); ((f(P) - target) ** 2).sum().backward(); opt.step()
    ta = timeit(adam); tp = timeit(curv_primal, budget=0.01, reps=3); td = timeit(curv_dual); tj = timeit(jac_only)
    out.setdefault("copy_each_time", {}).setdefault("grow_time_ratio", []).append(gc[0] / gs[0]); out["copy_each_time"].setdefault("grow_time_ratio_4000", []).append(gc[1] / gs[1])
    out.setdefault("spare_room", {}).setdefault("grow_time_ratio", []).append(1.0)
    out.setdefault("loop_of_16", {}).setdefault("small_nets_time_ratio", []).append(tl / tb); out.setdefault("batched_16", {}).setdefault("small_nets_time_ratio", []).append(1.0)
    out.setdefault("curvature_step", {}).setdefault("step_time_ratio_vs_adam", []).append(tp / ta); out["curvature_step"].setdefault("dual_form_ratio_vs_adam", []).append(td / ta)
    raw.append(dict(seed=seed, grow_copy_400_s=gc[0], grow_spare_400_s=gs[0], grow_copy_4000_s=gc[1], grow_spare_4000_s=gs[1], loop16_s=tl, bat16_s=tb, adam_s=ta, curv_primal_s=tp, curv_dual_s=td, jacobian_s=tj, p=p))
    print(raw[-1], flush=True)
out["raw"] = raw; json.dump(out, open(HERE + "bench3_results.json", "w"), indent=1)

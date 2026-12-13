"""How much of the Connect Four champion fires, and how much of it can be switched off?

A measurement by the coordinator, not a registered experiment. It answers three questions:
  1. In positions from real games, what share of the network's units give a non-zero output ("fire")?
  2. How is the firing rate spread across units (histogram of log10 firing rate)?
  3. If the least-used units are switched off, with no retraining, how often does the move change?

A "unit" is one ReLU output: in a convolution layer one detector at one board cell (64 x 6 x 7 = 2,688 per layer),
in a dense layer one of its 128 nodes.

Run from the repository root:
    OMP_NUM_THREADS=1 taskset -c 12 .venv/bin/python swarm/agents/coordinator/c4_firing.py
"""
import json
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.getcwd())
from harness.agents.policy_value import PolicyValueNet  # noqa: E402
from harness.tasks.connect4 import Connect4Env  # noqa: E402

torch.set_num_threads(1)
CHAMPION = "store/archive/connect4-L5-pol-00190.pt"
GAMES = 300
OUT = "swarm/agents/coordinator/c4_firing.json"
PNG = "wiki/images/c4_firing.png"


def load(path, head_kind="dense"):
    scripted = torch.jit.load(path)
    sd = scripted.state_dict()
    net = PolicyValueNet(6, 7, 7, head_kind=head_kind)
    missing = net.load_state_dict(sd, strict=False)
    net.eval()
    scripted.eval()
    x = torch.rand(5, 2, 6, 7).round()
    with torch.no_grad():
        a, b = net(x), scripted(x)
    gap = float((a[0] - b[0]).abs().max())
    return net, scripted, sd, missing, gap


def layers(net, x, keep=None):
    """Forward pass that returns every ReLU output. keep: dict layer name -> 0/1 mask over channels or nodes."""
    keep = keep or {}
    acts = {}
    h = x
    k = 0
    for m in net.trunk:
        h = m(h)
        if isinstance(m, torch.nn.ReLU):
            k += 1
            name = f"conv{k}"
            if name in keep:
                h = h * keep[name].view(1, -1, 1, 1)
            acts[name] = h
    flat = h.flatten(1)
    p = F.relu(net.policy_fc(flat))
    v = F.relu(net.value_fc(flat))
    if "move_dense" in keep:
        p = p * keep["move_dense"]
    if "value_dense" in keep:
        v = v * keep["value_dense"]
    acts["move_dense"], acts["value_dense"] = p, v
    logits = net.policy_out(p)
    value = torch.tanh(net.value_out(v)).squeeze(-1)
    return logits, value, acts


def sample_positions(net, games, rng):
    """Positions from games the champion plays against itself, each move drawn from its own move preferences."""
    env = Connect4Env()
    obs_list, legal_list, move_no = [], [], []
    for _ in range(games):
        obs = env.reset()
        n = 0
        while not env.done:
            legal = env.legal_actions()
            obs_list.append(obs.copy())
            mask = np.zeros(7, bool)
            mask[legal] = True
            legal_list.append(mask)
            move_no.append(n)
            with torch.no_grad():
                logits, _ = net(torch.from_numpy(obs).unsqueeze(0))
            z = logits.squeeze(0).numpy().astype(np.float64)
            z[~mask] = -1e9
            p = np.exp(z - z.max())
            p /= p.sum()
            obs = env.step(int(rng.choice(7, p=p))).next_obs
            n += 1
    return np.stack(obs_list), np.stack(legal_list), np.array(move_no)


def moves(logits, legal):
    z = logits.numpy().copy()
    z[~legal] = -1e9
    return z.argmax(1)


def main():
    rng = np.random.default_rng(20261213)
    net, scripted, sd, missing, gap = load(CHAMPION)
    n_weights = sum(p.numel() for p in net.parameters())
    X, legal, move_no = sample_positions(net, GAMES, rng)
    x = torch.from_numpy(X)
    with torch.no_grad():
        logits, value, acts = layers(net, x)
    base_moves = moves(logits, legal)
    res = dict(champion=CHAMPION, weights=n_weights, rebuild_gap=gap, games=GAMES, positions=int(len(X)),
               mean_game_length=float(len(X) / GAMES), layers={})

    rates = {}
    for name, a in acts.items():
        fire = (a > 0).float()
        unit_rate = fire.mean(0).flatten().numpy()            # per unit: share of positions where it fires
        per_pos = fire.flatten(1).mean(1).numpy()             # per position: share of units firing
        rates[name] = unit_rate
        row = dict(units=int(unit_rate.size), share_firing_per_position=float(per_pos.mean()),
                   never_fire=int((unit_rate == 0).sum()), fire_under_1pct=int((unit_rate < 0.01).sum()),
                   fire_over_99pct=int((unit_rate > 0.99).sum()))
        if a.dim() == 4:
            ch_rate = fire.mean(dim=(0, 2, 3)).numpy()
            row["detectors_never_firing"] = int((ch_rate == 0).sum())
            row["detectors_firing_under_1pct"] = int((ch_rate < 0.01).sum())
        res["layers"][name] = row
        print(name, row, flush=True)
    all_fire = torch.cat([(a > 0).float().flatten(1) for a in acts.values()], 1)
    res["share_of_all_units_firing_per_position"] = float(all_fire.mean())
    res["units_total"] = int(all_fire.shape[1])
    print("all units:", res["units_total"], "share firing per position:", res["share_of_all_units_firing_per_position"])

    # ---- compute actually done per position: multiplications whose input is non-zero
    n_pos = len(X)
    in_nonzero = dict(conv1=float(x.abs().gt(0).float().mean()), conv2=float((acts["conv1"] > 0).float().mean()),
                      conv3=float((acts["conv2"] > 0).float().mean()), dense=float((acts["conv3"] > 0).float().mean()),
                      out_move=float((acts["move_dense"] > 0).float().mean()),
                      out_value=float((acts["value_dense"] > 0).float().mean()))
    mults = dict(conv1=2 * 64 * 9 * 42, conv2=64 * 64 * 9 * 42, conv3=64 * 64 * 9 * 42, dense=2 * 2688 * 128,
                 out_move=128 * 7, out_value=128)
    total = sum(mults.values())
    done = (mults["conv1"] * in_nonzero["conv1"] + mults["conv2"] * in_nonzero["conv2"] + mults["conv3"] * in_nonzero["conv3"]
            + mults["dense"] * in_nonzero["dense"] + mults["out_move"] * in_nonzero["out_move"]
            + mults["out_value"] * in_nonzero["out_value"])
    res["multiplications_per_position"] = dict(written=total, with_nonzero_input=done, share=done / total,
                                               share_of_inputs_nonzero=in_nonzero, by_layer=mults)
    print("multiplications per position:", total, "with a non-zero input:", round(done), f"({done / total:.1%})")

    # ---- switching off the least-used parts, no retraining
    res["switch_off"] = {}

    def trial(name, order, keep_n, size):
        mask = torch.zeros(size)
        mask[order[:keep_n]] = 1.0
        with torch.no_grad():
            lg, vl, _ = layers(net, x, keep={name: mask})
        same = float((moves(lg, legal) == base_moves).mean())
        dv = float((vl - value).abs().mean())
        return same, dv

    for name in ("conv1", "conv2", "conv3", "move_dense", "value_dense"):
        a = acts[name]
        use = a.mean(dim=(0, 2, 3)).numpy() if a.dim() == 4 else a.mean(0).numpy()
        if name == "move_dense":
            use = use * net.policy_out.weight.detach().norm(dim=0).numpy()
        if name == "value_dense":
            use = use * net.value_out.weight.detach().abs().squeeze(0).numpy()
        order = torch.from_numpy(np.argsort(-use).copy())
        size = len(use)
        rows = {}
        for frac in (1.0, 0.75, 0.5, 0.25, 0.125):
            k = max(1, int(round(size * frac)))
            same, dv = trial(name, order, k, size)
            rows[str(k)] = dict(kept=k, of=size, same_move=same, mean_value_change=dv)
            print(f"{name:12s} keep {k:3d} of {size:3d}: same move {same:.3f}  value change {dv:.3f}", flush=True)
        res["switch_off"][name] = rows

    # ---- magnitude pruning of the two big dense layers (688,384 of the weights), no retraining
    res["zero_small_weights"] = {}
    import copy
    for frac in (0.5, 0.8, 0.9, 0.95, 0.98):
        n2 = copy.deepcopy(net)
        for lin in (n2.policy_fc, n2.value_fc):
            w = lin.weight.data
            thr = w.abs().flatten().kthvalue(int(frac * w.numel())).values
            w[w.abs() <= thr] = 0.0
        with torch.no_grad():
            lg, vl, _ = layers(n2, x)
        same = float((moves(lg, legal) == base_moves).mean())
        dv = float((vl - value).abs().mean())
        res["zero_small_weights"][str(frac)] = dict(same_move=same, mean_value_change=dv)
        print(f"zero the smallest {frac:.0%} of the two dense layers' weights: same move {same:.3f} value change {dv:.3f}")

    # ---- histogram
    res["histogram"] = {}
    edges = [-9, -4, -3, -2, -1.5, -1, -0.5, -0.25, -0.1, -0.01, 0.0001]
    for group, names in (("convolution units", ["conv1", "conv2", "conv3"]), ("dense nodes", ["move_dense", "value_dense"])):
        r = np.concatenate([rates[n] for n in names])
        lg = np.where(r > 0, np.log10(np.maximum(r, 1e-9)), -9)
        counts, _ = np.histogram(lg, bins=edges)
        res["histogram"][group] = dict(edges_log10=edges, counts=[int(c) for c in counts], units=int(len(r)))
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        os.makedirs(os.path.dirname(PNG), exist_ok=True)
        fig, axes = plt.subplots(1, 5, figsize=(17, 3.4), sharey=False)
        for ax, (name, r) in zip(axes, rates.items()):
            lg = np.where(r > 0, np.log10(np.maximum(r, 1e-5)), -5)
            ax.hist(lg, bins=np.linspace(-5, 0, 41), color="#3b6ea5")
            ax.set_title(f"{name}: {len(r)} units")
            ax.set_xlabel("log10 of firing rate (-5 = never)")
        axes[0].set_ylabel("number of units")
        fig.suptitle(f"Connect Four champion: how often each unit fires, over {len(X)} positions from {GAMES} games")
        fig.tight_layout()
        fig.savefig(PNG, dpi=110)
        res["png"] = PNG
    except Exception as e:  # the numbers matter more than the picture
        res["png_error"] = repr(e)

    # ---- the smaller network from the `head` run, for size comparison
    try:
        d = "swarm/agents/c4-zero/runs/head/store/archive"
        f = sorted(os.listdir(d))[-1]
        sd2 = torch.jit.load(os.path.join(d, f)).state_dict()
        res["head_run_network"] = dict(file=f, weights=int(sum(v.numel() for k, v in sd2.items()
                                                               if "running" not in k and "num_batches" not in k)))
        print("head-run network:", res["head_run_network"])
    except Exception as e:
        res["head_run_network_error"] = repr(e)

    json.dump(res, open(OUT, "w"), indent=1)
    print("written", OUT)


if __name__ == "__main__":
    main()

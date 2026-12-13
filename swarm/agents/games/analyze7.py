"""Round seven analysis (run from the games worktree, one core).
  python swarm/agents/games/analyze7.py ckpt     # score final checkpoints on the solved positions -> out/ckpt_measures.json
  python swarm/agents/games/analyze7.py yard     # step 1: spread / gain table for the four baselines
  python swarm/agents/games/analyze7.py designs  # step 3: table of every design, picture
"""
import json
import statistics as st
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path("/local/home/cmcol/projects/adaptive-intelligence")
G = ROOT / "swarm/agents/games"
OUT = G / "out"
R6, R7 = G / "runs/r6", G / "runs/r7"
sys.path.insert(0, str(ROOT / ".worktrees/games"))
torch.set_num_threads(1)


def run_dir(name):
    return R7 / name if (R7 / name).exists() else R6 / name


def rows(name):
    f = run_dir(name) / "curves.jsonl"
    return [json.loads(x) for x in open(f)] if f.exists() else []


def at(name, games, key, width=1):
    """Mean of key over the `width` cycles ending at `games` (width 3 = last three cycles centred-back)."""
    rs = {r["games"]: r for r in rows(name)}
    gs = [games - 200 * i for i in range(width)]
    vals = [rs[g][key] for g in gs if g in rs and rs[g].get(key) is not None]
    return float(np.mean(vals)) if vals else None


def cycle_mean_loss(name, lo, hi, key):
    v = [r[key] for r in rows(name) if lo < r["games"] <= hi and r.get(key) is not None]
    return float(np.mean(v)) if v else None


# ---------- measures on the solved positions (final checkpoint, no training, no search) ----------
def load_net(name, seed, sampling):
    from harness.agents.policy_value import PolicyValueConfig, PolicyValueTrainer
    cfg = PolicyValueConfig(seed=seed, head_kind="conv1x1", search_budget=50, connect_n=4, lr=0.001, weight_decay=1e-4,
                            gamma=0.99, batch_size=128, train_steps_per_game=4, buffer_capacity=100000, channels=64,
                            hidden=128, conv_layers=3, c_puct=1.4, dirichlet_noise=0.25, sampling_moves=sampling,
                            value_loss_weight=1.0, mirror_augmentation=True, fast_inference=True)
    tr = PolicyValueTrainer(6, 7, 7, cfg)
    if name is not None:
        s = torch.load(run_dir(name) / "state.ckpt", weights_only=False)
        tr.load_checkpoint(s["trainer"])
    return tr


def solved_measures(tr, positions):
    from harness.tasks.connect4 import Connect4Env
    kept_all = kept_dec = n_dec = 0
    opt = 0
    vsign = vn = 0
    vloss = []
    hard_n = hard_ok = 0
    for p in positions:
        env = Connect4Env(); env.board[:] = np.array(p["board"], dtype=np.int8); env.current_player = p["player"]
        obs = env.obs()
        vals = {int(k): v for k, v in p["vals"].items()}
        best = max(vals.values())
        logits, value = tr.policy_value(obs)
        legal = list(vals)
        mv = max(legal, key=lambda c: logits[c])
        ok = vals[mv] == best
        kept_all += ok
        if best != 0:
            n_dec += 1
            kept_dec += ok
        opt += ok
        if sum(v == best for v in vals.values()) <= len(vals) / 2 and best != 0:
            hard_n += 1
            hard_ok += ok
        vloss.append((float(value) - best) ** 2)
        if best != 0:
            vn += 1
            vsign += (float(value) > 0) == (best > 0)
    n = len(positions)
    return {"kept_all": kept_all / n, "kept_decisive": kept_dec / max(n_dec, 1), "n_decisive": n_dec, "kept_hard": hard_ok / max(hard_n, 1), "n_hard": hard_n,
            "value_mse": float(np.mean(vloss)), "value_sign_decisive": vsign / max(vn, 1)}


DESIGNS = {"12": [f"base_s{i}" for i in (1, 2, 3, 4)],
           "4": ["s4_s1", "s4_s2", "s4_s3", "s4_s4"],
           "42": ["s42_s1", "s42_s2", "s42_s3", "s42_s4"]}
SAMPLING = {"12": 12, "4": 4, "42": 42}


def ckpt():
    pos = json.load(open(OUT / "solved500.json"))["positions"]
    res = {}
    out_f = OUT / "ckpt_measures.json"
    if out_f.exists():
        res = json.load(open(out_f))
    for d, names in DESIGNS.items():
        for i, n in enumerate(names):
            if n in res or not (run_dir(n) / "state.ckpt").exists():
                continue
            if (rows(n) or [{"games": 0}])[-1]["games"] != 3000:
                continue
            res[n] = solved_measures(load_net(n, i + 1, SAMPLING[d]), pos)
            print(n, res[n], flush=True)
            json.dump(res, open(out_f, "w"), indent=1)
    for s in (1, 2, 3, 4):
        k = f"untrained_s{s}"
        if k not in res:
            res[k] = solved_measures(load_net(None, s, 12), pos)
            print(k, res[k], flush=True)
    json.dump(res, open(out_f, "w"), indent=1)


# ---------- step 1 ----------
def yard():
    base = DESIGNS["12"]
    cm = json.load(open(OUT / "ckpt_measures.json")) if (OUT / "ckpt_measures.json").exists() else {}
    lines = ["measure | per-run value at 3,000 games (seeds 1-4) | range | gain 1,000->3,000 (mean of 4) | range/gain | "
             "gain from untrained | range/gain0"]
    table = {}
    for key, sign in (("ladder", 1), ("d1", 1), ("d2", 1), ("vs_random", 1)):
        late = [at(n, 3000, key, 3) for n in base]
        early = [at(n, 1200, key, 3) for n in base]   # mean of 800, 1000, 1200
        zero = [at(n, 0, key, 1) for n in base]
        gain = np.mean(np.array(late) - np.array(early))
        gain0 = np.mean(np.array(late) - np.array(zero))
        rng = max(late) - min(late)
        table[key] = (late, rng, gain, rng / gain, gain0, rng / gain0)
    for key in ("policy_loss", "value_loss"):
        late = [cycle_mean_loss(n, 2400, 3000, key) for n in base]
        early = [cycle_mean_loss(n, 800, 1400, key) for n in base]
        gain = np.mean(np.array(early) - np.array(late))
        rng = max(late) - min(late)
        table[key] = (late, rng, gain, rng / gain, None, None)
    for key in ("kept_all", "kept_decisive", "kept_hard", "value_sign_decisive"):
        if not all(n in cm for n in base):
            continue
        late = [cm[n][key] for n in base]
        zero = [cm[f"untrained_s{i}"][key] for i in (1, 2, 3, 4)]
        gain0 = np.mean(np.array(late) - np.array(zero))
        rng = max(late) - min(late)
        table[key] = (late, rng, None, None, gain0, rng / gain0)
    if all(n in cm for n in base):
        late = [cm[n]["value_mse"] for n in base]
        zero = [cm[f"untrained_s{i}"]["value_mse"] for i in (1, 2, 3, 4)]
        gain0 = np.mean(np.array(zero) - np.array(late))
        table["value_mse(low=good)"] = (late, max(late) - min(late), None, None, gain0, (max(late) - min(late)) / gain0)
    for k, (late, rng, gain, r, gain0, r0) in table.items():
        f = lambda x: "-" if x is None else f"{x:.3f}"
        lines.append(f"{k} | {[round(x, 3) for x in late]} | {rng:.3f} | {f(gain)} | {f(r)} | {f(gain0)} | {f(r0)}")
    txt = "\n".join(lines)
    print(txt)
    (OUT / "round7_yardstick.txt").write_text(txt + "\n")


# ---------- step 3 ----------
def designs():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    cm = json.load(open(OUT / "ckpt_measures.json")) if (OUT / "ckpt_measures.json").exists() else {}
    lines = []

    def level(n):
        rs = {r["games"]: r["ladder"] for r in rows(n)}
        v = [rs[g] for g in (2600, 2800, 3000) if g in rs]
        return float(np.mean(v)) if len(v) == 3 else None
    lv = {d: [level(n) for n in ns] for d, ns in DESIGNS.items()}
    for d, v in lv.items():
        vv = [x for x in v if x is not None]
        lines.append(f"draw {d}: levels {[None if x is None else round(x, 3) for x in v]} n={len(vv)} "
                     + (f"median {st.median(vv):.3f} range {min(vv):.3f}-{max(vv):.3f}" if vv else ""))
    for key in ("d1", "d2", "vs_random", "unique_states"):
        for d, ns in DESIGNS.items():
            v = [at(n, 3000, key, 3 if key != "unique_states" else 1) for n in ns]
            vv = [x for x in v if x is not None]
            if vv:
                lines.append(f"  {key:13s} draw {d:3s}: median {st.median(vv):.3f} range {min(vv):.3f}-{max(vv):.3f} n={len(vv)}")
    for key in ("kept_all", "kept_decisive", "kept_hard", "value_sign_decisive", "value_mse"):
        for d, ns in DESIGNS.items():
            v = [cm[n][key] for n in ns if n in cm and key in cm[n]]
            if v:
                lines.append(f"  {key:19s} draw {d:3s}: median {st.median(v):.3f} range {min(v):.3f}-{max(v):.3f} n={len(v)}")

    # separation of designs: (median difference) / (mean of the two within-design ranges), and exact one-sided rank test
    import itertools
    def mw_p(a, b):
        """P(U >= observed) when a is claimed larger than b, exact, no ties handling beyond half counts."""
        u = sum((x > y) + 0.5 * (x == y) for x in a for y in b)
        allv = a + b
        cnt = tot = 0
        for idx in itertools.combinations(range(len(allv)), len(a)):
            aa = [allv[i] for i in idx]; bb = [allv[i] for i in range(len(allv)) if i not in idx]
            uu = sum((x > y) + 0.5 * (x == y) for x in aa for y in bb)
            tot += 1; cnt += uu >= u
        return cnt / tot
    lines.append("separation: (median of design - median of draw-12) / mean of the two ranges; exact one-sided p that design > draw-12")
    def vals(d, key):
        ns = DESIGNS[d]
        if key in ("ladder_level",):
            return [x for x in lv[d] if x is not None]
        if key in ("d1", "d2", "vs_random"):
            return [at(n, 3000, key, 3) for n in ns if at(n, 3000, key, 3) is not None]
        return [cm[n][key] for n in ns if n in cm and key in cm[n]]
    for key in ("ladder_level", "d1", "d2", "vs_random", "kept_all", "kept_decisive", "value_sign_decisive"):
        for d in ("4", "42"):
            a, b = vals(d, key), vals("12", key)
            if len(a) >= 3 and len(b) >= 3:
                snr = (st.median(a) - st.median(b)) / ((max(a) - min(a) + max(b) - min(b)) / 2)
                lines.append(f"  {key:19s} draw {d:2s} vs 12: separation {snr:+.2f}, p(draw {d} > 12) = {mw_p(a, b):.3f}, p(draw {d} < 12) = {mw_p(b, a):.3f} (n {len(a)} vs {len(b)})")
    txt = "\n".join(lines)
    print(txt)
    (OUT / "round7_designs.txt").write_text(txt + "\n")
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.6))
    col = {"4": "tab:red", "12": "tab:blue", "42": "tab:green"}
    for d, ns in DESIGNS.items():
        for i, n in enumerate(ns):
            rs = rows(n)
            if not rs:
                continue
            ax[0].plot([r["games"] for r in rs], [r["ladder"] for r in rs], color=col[d], alpha=.5,
                       label=f"draw for {d} moves" if i == 0 else None)
            ax[1].plot([r["games"] for r in rs], [r["d1"] for r in rs], color=col[d], alpha=.5)
        for i, n in enumerate(ns):
            x = lv[d][i]
            if x is not None:
                ax[2].scatter([list(DESIGNS).index(d)], [x], color=col[d])
        vv = [x for x in lv[d] if x is not None]
        if vv:
            ax[2].hlines(st.median(vv), list(DESIGNS).index(d) - .3, list(DESIGNS).index(d) + .3, color="k")
    ax[0].set_title("ladder score (168 games, no search) against self-play games")
    ax[1].set_title("win rate against the 1-ahead solver")
    ax[2].set_title("level (mean ladder at 2,600-3,000 games), one dot per run, bar = median")
    ax[2].set_xticks(range(3)); ax[2].set_xticklabels([f"draw {d}" for d in DESIGNS])
    ax[0].legend(); ax[0].set_xlabel("self-play games"); ax[1].set_xlabel("self-play games")
    fig.tight_layout()
    fig.savefig(OUT / "round7_curves.png", dpi=110)



def ext():
    names = ["base_s1", "base_s2", "base_s3", "base_s4", "s4_s1", "s4_s2"]
    last = {n: rows(n)[-1]["games"] for n in names}
    common = min(last.values())
    lines = [f"games reached: {last}; compared at {common} (mean of the last three cycles up to it)"]
    for key in ("ladder", "d1", "d2"):
        v = {n: at(n, common, key, 3) for n in names}
        v3 = {n: at(n, 3000, key, 3) for n in names}
        b = [v[n] for n in names[:4]]; f4 = [v[n] for n in names[4:]]
        b3 = [v3[n] for n in names[:4]]
        lines.append(f"{key}: at {common}: " + ", ".join(f"{n} {x:.3f}" for n, x in v.items())
                     + f" | baseline median {st.median(b):.3f} range {min(b):.3f}-{max(b):.3f} (width {max(b)-min(b):.3f}; at 3,000 width {max(b3)-min(b3):.3f})"
                     + f" | draw-4 runs {f4[0]:.3f}, {f4[1]:.3f}")
    # growth of the baseline range with games
    for g in (1000, 2000, 3000, 4000, 5000, common):
        b = [at(n, g, "ladder", 3 if g >= 600 else 1) for n in names[:4]]
        lines.append(f"baseline ladder range at {g}: {max(b)-min(b):.3f} (values {[round(x,3) for x in b]})")
    txt = "\n".join(lines); print(txt); (OUT / "round7_extend.txt").write_text(txt + "\n")

if __name__ == "__main__":
    {"ckpt": ckpt, "yard": yard, "designs": designs, "ext": ext}[sys.argv[1]]()

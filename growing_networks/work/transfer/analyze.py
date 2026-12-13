"""Read every run, print tables (median and range over six seeds), draw the curves, optionally report verdicts.
    python analyze.py [--report]"""
import json
import statistics as st
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RUNS = Path("/local/home/cmcol/projects/adaptive-intelligence/swarm/agents/transfer/runs")
OUT = RUNS.parent / "out"
TH = ["0.8", "0.9", "0.95", "0.97"]


def load(exp):
    out = {}
    for f in sorted((RUNS / exp).glob("*.json")) if (RUNS / exp).exists() else []:
        r = json.loads(f.read_text())
        out.setdefault(r["name"], {})[r["seed"]] = r
    return out


def vals(runs, key, th=None, total=False):
    """per-seed list; None if never reached"""
    o = []
    for s in sorted(runs):
        r = runs[s]
        v = r["cross"].get(th) if th else r[key]
        if v is not None and total:
            v += r["earlier_games_total"]
        o.append(v)
    return o


def fmt(xs):
    got = [x for x in xs if x is not None]
    if not xs:
        return "-"
    if len(got) < len(xs):
        return f"{len(xs) - len(got)}/{len(xs)} never" + (f"; others {st.median(got):.0f} ({min(got):.0f}-{max(got):.0f})" if got else "")
    return f"{st.median(got):.0f} ({min(got):.0f}-{max(got):.0f})"


def table(title, data, th=TH, total=False):
    print(f"\n### {title}")
    print("arm | " + " | ".join(f"to {t}" for t in th) + " | score after 20,000 games")
    for a, runs in data.items():
        fin = [runs[s]["final"] for s in sorted(runs)]
        print(a + " | " + " | ".join(fmt(vals(runs, None, t, total)) for t in th) + f" | {st.median(fin):.3f} ({min(fin):.3f}-{max(fin):.3f})")


def zero_shot(data):
    """exact score on the second game of the carried network BEFORE any game on it (no second-game training)"""
    sys.path.insert(0, "/local/home/cmcol/projects/adaptive-intelligence/.worktrees/games/growing_networks/work/transfer")
    import torch
    from tlib import Net, score_net, pretrain
    print("\n### score on the second game before playing it at all (carried network as it is), median (range) over six runs")
    for a, runs in data.items():
        r0 = runs[sorted(runs)[0]]
        if not r0["chain"]:
            continue
        v = []
        for s in sorted(runs):
            sd, _ = pretrain(tuple(r0["chain"]), s, r0["random_winner"])
            n = Net()
            n.load_state_dict(sd)
            v.append(score_net(n, r0["second"]))
        print(f"{a} | {st.median(v):.3f} ({min(v):.3f}-{max(v):.3f})")


def results_for(data, arms):
    """shape for protocol.report"""
    res = {"arms": {}}
    for a in arms:
        runs = data[a]
        res["arms"][a] = {
            "games_to_080": vals(runs, None, "0.8"), "games_to_090": vals(runs, None, "0.9"),
            "games_to_095": vals(runs, None, "0.95"), "total_to_095": vals(runs, None, "0.95", total=True),
            "final": [runs[s]["final"] for s in sorted(runs)],
            "first_after": [runs[s]["first_after"] for s in sorted(runs)] if runs[sorted(runs)[0]].get("first_after") is not None else [],
        }
    return res


def main():
    e120, e121, e122, e123, e124, e125 = (load(f"exp{n}") for n in (120, 121, 122, 123, 124, 125))
    scratch = {k: v for k, v in e120.items()}
    allr = {**e120, **e121, **e122, **e124, **e125}
    table("exp-120 from nothing: games on the game to reach each exact score", e120)
    table("exp-121 pairs: games on the second game", {**{k: v for k, v in e120.items() if k in ("scratch_d44k3", "scratch_d44k4", "scratch_d45k3", "scratch_d43k3")}, **e121})
    table("exp-121 pairs: games on BOTH games (first game's games added)", e121, total=True)
    table("exp-122 random-winner control: games on the second game", {**e122, **{k: e121[k] for k in e121 if k in ("rule_ttt_to_d44k3", "k_d44k3_to_d44k4", "size_d43k3_to_d44k3")}, **{k: e120[k] for k in e120 if k in ("scratch_d44k3", "scratch_d44k4")}})
    table("exp-123 which part carries", {**e123, **{k: e120[k] for k in e120 if k in ("scratch_d44k3", "scratch_d44k4")}, **{k: e121[k] for k in e121 if k in ("rule_ttt_to_d44k3", "k_d44k3_to_d44k4")}})
    table("exp-124 practice", {**e124, **{k: e121[k] for k in e121 if k in ("rule_ttt_to_d44k3", "k_d44k3_to_d44k4")}})
    table("exp-125 three games", {**e125, **{k: e121[k] for k in e121 if k in ("rule_ttt_to_d44k3", "k_d44k3_to_d44k4")}})
    print("\n### first game after the second (exact score on the first game): before -> after; seeds median (range)")
    for a, runs in {**e121, **e122, **e124, **e125}.items():
        b = [runs[s]["first_before"] for s in sorted(runs)]
        f = [runs[s]["first_after"] for s in sorted(runs)]
        print(f"{a} | before {st.median(b):.3f} ({min(b):.3f}-{max(b):.3f}) | after {st.median(f):.3f} ({min(f):.3f}-{max(f):.3f}) | practice games {st.median([runs[s]['practice_games'] for s in runs]):.0f}")
    # both games together vs two separate networks (to 0.95 each; separate = from-nothing games on each)
    print("\n### both games together to 0.95 on each: one network (first-game games + second-game games) vs two separate networks")
    for a, runs in e121.items():
        sg = runs[0]["second"]
        key = f"scratch_{sg}"
        sc = e120.get(key, {})
        one, two = [], []
        for s in sorted(runs):
            if s in sc and runs[s]["cross"].get("0.95") is not None and sc[s]["cross"].get("0.95") is not None:
                first = runs[s]["earlier_games_total"]
                one.append(first + runs[s]["cross"]["0.95"])
                two.append(first + sc[s]["cross"]["0.95"])  # separate: first game from nothing costs the same
        if one:
            print(f"{a} | one network {st.median(one):.0f} ({min(one)}-{max(one)}) | two networks {st.median(two):.0f} ({min(two)}-{max(two)}) | ratio {st.median(one)/st.median(two):.2f}")
    zero_shot({**e121, **e122, **e125})
    # picture
    fig, axs = plt.subplots(2, 3, figsize=(17, 9), sharey=False)
    panels = [("rule_ttt_to_d44k3", "scratch_d44k3", "rand_ttt_to_d44k3", "same_d44k3_twice", "tic-tac-toe, then 4x4 falling (3 in a row)"),
              ("size_d43k3_to_d44k3", "scratch_d44k3", "rand_d43k3_to_d44k3", None, "3x4 board, then 4x4 (3 in a row)"),
              ("k_d44k3_to_d44k4", "scratch_d44k4", "rand_d44k3_to_d44k4", "same_d44k4_twice", "3 in a row, then 4 in a row (4x4)"),
              ("size_d44k3_to_d45k3", "scratch_d45k3", None, None, "4x4 board, then 4x5 (3 in a row)"),
              ("rule_ttt_to_d43k3", "scratch_d43k3", None, None, "tic-tac-toe, then 3x4 falling"),
              ("four_ttt_d43k3_d44k3_to_d44k4", "scratch_d44k4", None, "three_d43k3_d44k3_to_d44k4", "three or two earlier games, then 4 in a row")]
    for ax, (real, sc, rnd, same, title) in zip(axs.flat, panels):
        for name, col, lab in ((sc, "0.55", "from nothing"), (real, "tab:blue", "after earlier game(s)"), (rnd, "tab:red", "after random-winner game"), (same, "tab:green", "after same/other chain")):
            if name is None or name not in allr:
                continue
            for i, s in enumerate(sorted(allr[name])):
                c = allr[name][s]["curve"]
                ax.plot([x["games"] for x in c], [x["score"] for x in c], color=col, alpha=0.7, lw=1, label=f"{lab} ({name})" if i == 0 else None)
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("games played on the second game")
        ax.set_ylabel("exact score on the second game")
        ax.set_ylim(0.5, 1.0)
        ax.set_xlim(0, 12000)
        ax.axhline(0.95, color="k", ls=":", lw=0.6)
        ax.legend(fontsize=7, loc="lower right")
        ax.grid(alpha=0.3)
    fig.suptitle("Learning curves on the second game, one line per run (six runs per arm)")
    fig.tight_layout()
    OUT.mkdir(exist_ok=True)
    fig.savefig(OUT / "transfer_curves.png", dpi=110)
    if "--report" in sys.argv:
        sys.path.insert(0, "/local/home/cmcol/projects/adaptive-intelligence")
        from swarm import protocol
        sets = {"exp-120-transfer-yardstick-from-nothing": e120,
                "exp-121-transfer-pairs": {**e121, **{k: v for k, v in e120.items() if k.startswith("scratch")}},
                "exp-122-transfer-random-winner-control": {**e122, **{k: e121[k] for k in ("rule_ttt_to_d44k3", "k_d44k3_to_d44k4")}, **{k: e120[k] for k in ("scratch_d44k3", "scratch_d44k4")}},
                "exp-123-transfer-which-part-carries": {**e123, **{k: e120[k] for k in ("scratch_d44k3", "scratch_d44k4")}},
                "exp-124-transfer-first-game-survives": {**{"practice_d44k3_to_d44k4": e124["practice_d44k3_to_d44k4"], "plain_d44k3_to_d44k4": e121["k_d44k3_to_d44k4"]}},
                "exp-125-transfer-three-games": {**e125, **{k: e121[k] for k in ("rule_ttt_to_d44k3", "k_d44k3_to_d44k4")}}}
        for eid, data in sets.items():
            try:
                r = protocol.report(eid, results_for(data, list(data)), agent="transfer", notes="Tables in swarm/agents/transfer/handoff.md; per-run files in swarm/agents/transfer/runs/.")
                print(eid, r["verdict"])
            except Exception as e:
                print(eid, "report failed:", e)


if __name__ == "__main__":
    main()

"""Tables (median and range over six runs) and curves for exp-130..133; `--report` writes the verdicts.
    python analyze.py [--report]"""
import json
import statistics as st
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RUNS = Path("/local/home/cmcol/projects/adaptive-intelligence/swarm/agents/linelength/runs")
OUT = RUNS.parent / "out"
EXPS = ["exp130", "exp131", "exp132", "exp133", "exp134"]


def load(e):
    d = {}
    for f in sorted((RUNS / e).glob("*.json")) if (RUNS / e).exists() else []:
        r = json.loads(f.read_text())
        d.setdefault(r["name"], {})[r["seed"]] = r
    return d


def fmt(v):
    fin = [x for x in v if x is not None]
    if len(fin) < len(v):
        s = f"{len(v) - len(fin)} of {len(v)} never"
        return s + (f"; others {min(fin)}-{max(fin)}" if fin else "")
    return f"{st.median(v):.0f} ({min(v)}-{max(v)})"


def rng(v):
    return f"{st.median(v):.3f} ({min(v):.3f}-{max(v):.3f})"


def table(title, d):
    print(f"\n### {title}\narm | runs | exact score before playing (median, lowest-highest) | games to 0.90 | games to 0.95 | exact score at end")
    for a, runs in d.items():
        S = sorted(runs)
        z = [runs[s]["zero"] for s in S]
        f = [runs[s]["final"] for s in S]
        t9 = [runs[s]["cross"].get("0.9") for s in S]
        t95 = [runs[s]["cross"].get("0.95") for s in S]
        print(f"{a} | {len(S)} | {rng(z)} | {fmt(t9)} | {fmt(t95)} | {rng(f)}")


def results_for(d):
    res = {"arms": {}}
    for a, runs in d.items():
        S = sorted(runs)
        res["arms"][a] = {"zero": [runs[s]["zero"] for s in S],
                          "games_to_090": [runs[s]["cross"].get("0.9") for s in S],
                          "games_to_095": [runs[s]["cross"].get("0.95") for s in S],
                          "final": [runs[s]["final"] for s in S]}
    return res


def main():
    D = {e: load(e) for e in EXPS}
    for e in EXPS:
        table(e, D[e])
    print("\n### earlier teaching: games per game used, lowest final score among the taught games")
    groups = {}
    for f in sorted((RUNS / "pre").glob("*.json")):
        groups.setdefault(f.stem.rsplit("-s", 1)[0], []).append(json.loads(f.read_text()))
    for tag, L in groups.items():
        for si in range(len(L[0])):
            g = [r[si]["games_used"] for r in L]
            fin = [min(r[si]["final"]) if isinstance(r[si]["final"], list) else r[si]["final"] for r in L]
            print(f"{tag} stage {si + 1} | {len(L)} runs | games per game {fmt(g)} | lowest final score {rng(fin)}")
    allr = {**D["exp130"], **D["exp131"], **D["exp132"], **D["exp133"], **D["exp134"]}
    panels = [("plain: three then four in a row (limit)", ["plain_scratch_k4", "plain_k3_to_k4", "plain_rwk3_to_k4"]),
              ("length input: k=2,3 then four", ["kin_scratch_k4", "kin_k3_to_k4", "kin_k2then3_to_k4", "kin_mix23_to_k4", "kin_rwmix23_to_k4"]),
              ("other networks: k=2,3 then four", ["rec_scratch_k4", "rec_mix23_to_k4", "run_scratch_k4", "run_mix23_to_k4", "runk_scratch_k4", "runk_mix23_to_k4"]),
              ("never-asked length: k=2,4 then three", ["kin_scratch_k3", "kin_mix24_to_k3", "runk_scratch_k3", "runk_mix24_to_k3", "runk_k2only_to_k3", "runk_k4only_to_k3", "runk_rwmix24_to_k3"])]
    cols = ["tab:gray", "tab:blue", "tab:orange", "tab:green", "tab:red", "tab:purple"]
    fig, axs = plt.subplots(1, 4, figsize=(22, 5.5))
    for ax, (title, names) in zip(axs, panels):
        for i, n in enumerate([n for n in names if n in allr]):
            for j, s in enumerate(sorted(allr[n])):
                c = allr[n][s]["curve"]
                ax.plot([0] + [x["games"] for x in c], [allr[n][s]["zero"]] + [x["score"] for x in c], color=cols[i % 6], alpha=0.6, lw=1,
                        label=n if j == 0 else None)
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("games played on the target game")
        ax.set_ylabel("exact score on the target game")
        ax.set_ylim(0.6, 1.0)
        ax.axhline(0.9, color="k", ls=":", lw=0.6)
        ax.legend(fontsize=7, loc="lower right")
        ax.grid(alpha=0.3)
    fig.suptitle("Learning curves, one line per run (six runs per arm); left edge = score before any play")
    fig.tight_layout()
    OUT.mkdir(exist_ok=True)
    fig.savefig(OUT / "curves.png", dpi=100)
    if "--report" in sys.argv:
        sys.path.insert(0, "/local/home/cmcol/projects/adaptive-intelligence")
        from swarm import protocol
        ids = {"exp130": "exp-130-linelength-limit-reproduced", "exp131": "exp-131-linelength-length-as-input",
               "exp132": "exp-132-linelength-line-and-length-apart", "exp133": "exp-133-linelength-length-never-asked", "exp134": "exp-134-linelength-never-asked-controls"}
        D["exp134"] = {**D["exp134"], "runk_mix24_to_k3": D["exp133"]["runk_mix24_to_k3"]}
        for e, eid in ids.items():
            try:
                r = protocol.report(eid, results_for(D[e]), agent="linelength",
                                    notes="Tables in swarm/agents/linelength/handoff.md; run files in swarm/agents/linelength/runs/.")
                print(eid, r["verdict"])
            except Exception as ex:
                print(eid, "report failed:", ex)


main()

"""Prints the digit vectors of seed 6000 (st002) projected on their first principal component, one row per digit, and writes a picture."""
import json
import numpy as np
from pathlib import Path
here = Path(__file__).resolve().parent
d = json.load(open(here / "st002_results.json"))["E"]
lines = ["| digit | " + " | ".join(["equal", "less", "succ", "add"]) + " |", "|---|---|---|---|---|"]
coords = {}
for t in ("equal", "less", "succ", "add"):
    E = np.array(d[t][0])
    n = 6 if t == "add" else 8
    E = E[:n]
    C = E - E.mean(0)
    u, s, vt = np.linalg.svd(C, full_matrices=False)
    p = C @ vt[0]
    if np.corrcoef(p, np.arange(n))[0, 1] < 0:
        p = -p
    coords[t] = p / np.abs(p).max()
for v in range(8):
    row = [f"{coords[t][v]:+.2f}" if v < len(coords[t]) else "-" for t in ("equal", "less", "succ", "add")]
    lines.append(f"| {v} | " + " | ".join(row) + " |")
print("\n".join(lines))
open(here / "digit_vectors_table.md", "w").write("\n".join(lines) + "\n")
try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 4, figsize=(12, 3))
    for k, t in enumerate(("equal", "less", "succ", "add")):
        E = np.array(d[t][0])[: (6 if t == "add" else 8)]
        C = E - E.mean(0)
        u, s, vt = np.linalg.svd(C, full_matrices=False)
        P = C @ vt[:2].T
        ax[k].scatter(P[:, 0], P[:, 1])
        for v in range(len(P)):
            ax[k].annotate(str(v), P[v])
        ax[k].set_title(t)
    fig.tight_layout()
    fig.savefig(here / "digit_vectors.png", dpi=90)
    print("picture written")
except Exception as e:
    print("no picture:", e)

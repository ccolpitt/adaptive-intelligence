"""Paired comparisons for l016 (unregistered follow-up; analysis of the recorded rows)."""
import json, sys
import numpy as np
from pathlib import Path
rows = [json.loads(l) for l in open(Path(__file__).parent / "l016_runs.jsonl")]
A = {}
for r in rows:
    A.setdefault(r["arm"], {})[r["q"]] = r
def pair(a, b, key, share=True, boot=2000, seed=0):
    qs = sorted(set(A[a]) & set(A[b]))
    f = (lambda x: x[key] / x["K"]) if share else (lambda x: x[key])
    d = np.array([f(A[a][q]) - f(A[b][q]) for q in qs], float)
    rng = np.random.default_rng(seed)
    bs = [rng.choice(d, len(d)).mean() for _ in range(boot)]
    return d.mean(), np.percentile(bs, 2.5), np.percentile(bs, 97.5)
def show(a, b, K, prot_a="none", prot_b="none"):
    na, nb = f"{a}_K{K}", f"{b}_K{K}"
    m = pair(na, nb, "mastered"); w = pair(na, nb, "work", share=False)
    print(f"K={K}  {a:<26} minus {b:<26} mastered {m[0]:+.3f} [{m[1]:+.3f},{m[2]:+.3f}]   work {w[0]:+9.0f} [{w[1]:+9.0f},{w[2]:+9.0f}]")
if __name__ == "__main__":
    for K in (6, 4):
        for prot in ("none", "all"):
            print(f"--- K={K} protection={prot}")
            base = f"slipped_first_L5_{prot}"
            for other in (f"slipped_first_L1_{prot}", f"slipped_first_L25_{prot}", f"slipped_first_Lfree_{prot}", f"round_robin_Lnever_{prot}",
                          f"seq_pure_Lnever_{prot}", f"unfinished_first_L5_{prot}", f"stable_intro_L5_{prot}", f"stable_intro_L1_{prot}"):
                show(base[:-len("_" + prot)] + "_" + prot, other, K) if False else show(base.rsplit("_", 1)[0] + "_" + prot, other, K) if False else None
                na, nb = f"{base}_K{K}", f"{other}_K{K}"
                m = pair(na, nb, "mastered"); w = pair(na, nb, "work", share=False)
                print(f"  {base:<22} - {other:<28} mastered {m[0]:+.3f} [{m[1]:+.3f},{m[2]:+.3f}]  work {w[0]:+9.0f} [{w[1]:+9.0f},{w[2]:+9.0f}]")
    # across protection, same schedule
    for K in (6,):
        for s in ("slipped_first_L5", "seq_pure_Lnever", "stable_intro_L5"):
            for p in ("all", "dep"):
                na, nb = f"{s}_{p}_K{K}", f"{s}_none_K{K}"
                m = pair(na, nb, "mastered"); w = pair(na, nb, "work", share=False)
                print(f"K={K} {s} protect {p} minus none: mastered {m[0]:+.3f} [{m[1]:+.3f},{m[2]:+.3f}] work {w[0]:+9.0f} [{w[1]:+9.0f},{w[2]:+9.0f}]")

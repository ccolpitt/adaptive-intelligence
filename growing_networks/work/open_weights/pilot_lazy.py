"""Pilot of the 'lazy open' arm (ow_lazy.py) on pilot seeds 0-2 only."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ow_lazy as ow  # noqa: E402

for fam in ("random", "related"):
    for n in (16, 32):
        for seed in (0, 1, 2):
            f = ow.run("freeze", fam, n, seed)
            out = [fam, n, seed]
            for arm, P in (("freeze", {}), ("lazy", {"test_every": 10}), ("review", {"test_every": 10})):
                r = f if arm == "freeze" else ow.run(arm, fam, n, seed, P)
                w = 0.6 * r["compute"] / f["compute"] + 0.4 * r["memory"] / f["memory"]
                out.append(f"{arm}: kept {r['kept']} H {r['hidden']} work {w:.2f}")
            print(*out, sep=" | ", flush=True)

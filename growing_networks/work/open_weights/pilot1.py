"""Pilot on seed 0 only (pilot seeds 0-4 are never used for headlines)."""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ow  # noqa: E402

n = int(sys.argv[1])
arms = sys.argv[2].split(",") if len(sys.argv) > 2 else ["together", "freeze", "review", "mixed", "joint"]
for fam in ("random", "related"):
    for arm in arms:
        t = time.time()
        r = ow.run(arm, fam, n, 0)
        print(fam, arm, "kept", r["kept"], "H", r["hidden"], "C %.2e M %.0f" % (r["compute"], r["memory"]),
              "steps", r["steps"], "fails", r["fails"][:3], "%.1fs" % (time.time() - t), flush=True)

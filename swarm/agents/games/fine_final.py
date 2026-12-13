"""Finer yardstick (400 games each vs the depth-1 and depth-2 solvers, fixed random 3-move openings) on the final
weights of runs that did not record it during training.  python swarm/agents/games/fine_final.py NAME [NAME...]
Writes swarm/agents/games/out/fine_NAME.json. Use ONE core (taskset -c 1)."""
import json
import sys
from pathlib import Path

import torch

W = Path("/local/home/cmcol/projects/adaptive-intelligence/.worktrees/games")
sys.path.insert(0, str(W))
sys.path.insert(0, str(W / "experiments"))
sys.path.insert(0, str(W / "growing_networks" / "work" / "bridge"))
import games_run as gr  # noqa: E402
from harness.tasks.connect4_fine_yardstick import fine_score  # noqa: E402

R = Path("/local/home/cmcol/projects/adaptive-intelligence/swarm/agents/games")
torch.set_num_threads(1)
for name in sys.argv[1:]:
    t = gr.make_trainer("c4", 1, "fcn", 50)
    t.net.load_state_dict(torch.load(R / "runs" / name / "final.pt", weights_only=True))
    res = fine_score(t.q_function())
    (R / "out" / f"fine_{name}.json").write_text(json.dumps(res))
    print(name, res, flush=True)

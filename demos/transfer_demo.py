"""20261214 Demonstration of finding O3: what a network learned on a small board carries over to a larger board.

Usage (from growing_networks/work/transfer):  python demos/transfer_demo.py SEED

The game is "three in a row, pieces fall to the lowest empty cell". A network is taught the game on a board of
3 rows by 4 columns until its exact score there reaches 0.95. Its weights are then left untouched and it is scored
on a board of 4 rows by 4 columns, which it has never played. A second network that was taught nothing is scored
on the same 4 by 4 board. The exact score is the share of positions in which the network's move keeps the best
result that perfect play allows (1.0 is perfect).

Expected: about 0.94 for the taught network and about 0.70 for the untaught one.
"""
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "growing_networks" / "work" / "transfer"))
from tlib import Net, pretrain, score_net  # noqa: E402

seed = int(sys.argv[1])
state, _ = pretrain(("d43k3",), seed)
taught = Net()
taught.load_state_dict(state)
torch.manual_seed(seed)
untaught = Net()
print("taught on the 3 by 4 board, never played 4 by 4 -> exact score on 4 by 4:", round(score_net(taught, "d44k3"), 3))
print("taught nothing                                  -> exact score on 4 by 4:", round(score_net(untaught, "d44k3"), 3))

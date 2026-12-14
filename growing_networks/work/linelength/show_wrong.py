"""python show_wrong.py SEED : teach the run-counting network (runk) k=2 and k=3 on 4x4 (about 3 minutes), then score it on four in a row
before any play, next to a never-taught network. I claim about 0.81 and 0.77; above 0.90 would show me wrong. Writes only new seed files."""
import sys
from llib import *
s = int(sys.argv[1])
sd, pre = pretrain("runk", ((("d44k2", "d44k3")),), s)
n = LNet("runk"); n.load_state_dict(sd)
torch.manual_seed(s); fresh = LNet("runk")
print("taught k=2,3 (final scores on those games", [round(x, 3) for x in pre[0]["final"]], ") -> exact score on 4 in a row, untouched:", round(score_net(n, "d44k4"), 3))
print("never taught -> exact score on 4 in a row:", round(score_net(fresh, "d44k4"), 3))

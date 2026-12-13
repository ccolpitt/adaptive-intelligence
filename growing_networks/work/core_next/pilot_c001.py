import sys, numpy as np
import c001_optimisers_vs_torch_on_core as c, torchref
from growing_networks.core import tasks
for o in c.OPTS:
    net,*rest = c.plain_net(tasks.SAME, 50); a = torchref.compare(net,o,*rest,steps=100)
    net,*rest = c.rich_net(50); b = torchref.compare(net,o,*rest,steps=100)
    print(o, a, b)

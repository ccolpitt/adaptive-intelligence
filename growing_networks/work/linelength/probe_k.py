"""Does a taught network use the length input? Score networks taught k=2 and k=3 (mixed) on 4x4 three in a row and
four in a row, telling them the right length and a wrong one. No training; reads saved weights. Writes out/probe_k.txt."""
import copy, statistics as st
from llib import *
S23 = ((("d44k2", "d44k3")),)
lines = []
for kind in ("kin", "run", "runk", "rec"):
    for tgt in ("d44k3", "d44k4"):
        res = {}
        for told in (2, 3, 4):
            v = []
            for s in range(10, 16):
                sd, _ = pretrain(kind, S23, s)
                net = LNet(kind); net.load_state_dict(sd)
                g = copy.copy(game(tgt)); g.k = told
                v.append(Learner(g, net, yard(tgt)).score(count=False))
            res[told] = v
        lines.append(f"{kind} on {tgt} (true k={game(tgt).k}) | " + " | ".join(f"told k={t}: {st.median(v):.3f} ({min(v):.3f}-{max(v):.3f})" for t, v in res.items()))
txt = "\n".join(lines); print(txt)
open("/local/home/cmcol/projects/adaptive-intelligence/swarm/agents/linelength/out/probe_k.txt", "w").write(txt + "\n")

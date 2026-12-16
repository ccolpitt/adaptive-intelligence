"""exp-141: the two-arm test on four in a row (4x4 board, pieces fall), with true parts of the game taught first.

usage: run_two_arm.py SEED ARM [OUTDIR]       ARM = A | B | C
  A: four in a row from nothing.
  B: first the two part tasks (line of four for the player who just moved; can the player to move make four),
     to 0.98 on held-back questions, then the game.
  C: control, thrown away afterwards: the same number of part exposures as arm B used for this seed, but every
     answer is a fresh coin flip, then the game.
After the game reaches an exact score of 0.90 (cap 12,000 games): the network learns three in a row on the same
board to 0.90 (cap 5,000 games) with no practice of four in a row (durability), then four in a row is taught
again to 0.90 (cap 12,000 games) (relearning saving).
Exposure = one showing of one question with its answer (a part question counts once per part; a game counts
every afterstate row trained on).
"""
import json, sys, time
from pathlib import Path
import torch
from mixlib import *

seed, arm = int(sys.argv[1]), sys.argv[2]
out = Path(sys.argv[3] if len(sys.argv) > 3 else "/local/home/cmcol/projects/adaptive-intelligence/swarm/agents/games/runs12/exp141")
out.mkdir(parents=True, exist_ok=True)
f = out / f"{arm}-s{seed}.json"
if f.exists():
    print("done already", f); sys.exit()
G4, G3 = game("d44k4"), game("d44k3")
torch.manual_seed(seed)
net = MixNet()
rec = dict(seed=seed, arm=arm)
t0 = time.time()
cap_k = int(arm[1:]) * 1000 if arm.startswith("B") and len(arm) > 1 else 300000
if arm[0] in ("B", "C"):
    train, test = part_set(G4, 20000, seed), part_set(G4, 4000, seed + 5000)
    if arm[0] == "B":
        r = train_parts(net, G4, train, test, seed, target=0.98, max_questions=cap_k)
        # which move makes four / stops four, from the part outputs on held-back positions
        mk = move_picking(net, G4, *[a[:1500] for a in test])
        r.update(make_four_right=mk[0], make_four_n=mk[1], stop_four_right=mk[2], stop_four_n=mk[3])
    else:
        nB = json.loads((out / f"B-s{seed}.json").read_text())["parts"]["exposures"]
        r = train_parts(net, G4, train, test, seed, coin=True, max_questions=nB)
    rec["parts"] = r
rec["parts_exposures"] = rec.get("parts", {}).get("exposures", 0)
# head start: share of four-in-a-row questions answered right before the game is shown at all
rec["score_before_game"] = tlib.score_net(net, "d44k4")
L = Learner(G4, net, yard("d44k4"), seed=seed)
r1 = play2(L, 12000, stop_at=0.90, decay_total=20000)
rec["game"] = dict(cross=r1["cross"], games=r1["games"], rows=r1["rows"], final=r1["final"], work=r1["work"])
first_after = tlib.score_net(net, "d44k4")
rec["first_score_at_end"] = first_after
E1 = r1["cross"].get("0.9")
rec["learned"] = E1 is not None
if E1 is not None:
    # the later task: three in a row on the same board, no practice of four in a row
    L3 = Learner(G3, net, yard("d44k3"), seed=seed + 1)
    r3 = play2(L3, 5000, stop_at=0.90, decay_total=5000)
    rec["later"] = dict(games=r3["games"], rows=r3["rows"], final=r3["final"], cross=r3["cross"])
    after = tlib.score_net(net, "d44k4")
    rec["first_score_after_later"] = after
    rec["durability_share_of_before"] = after / first_after
    # relearning to 0.90
    if after >= 0.90:
        rec["again"] = dict(games=0, rows=0)
    else:
        L4 = Learner(G4, net, yard("d44k4"), seed=seed + 2)
        r4 = play2(L4, 12000, stop_at=0.90, decay_total=20000)
        rec["again"] = dict(games=r4["games"] if "0.9" in r4["cross"] else None,
                            rows=r4["cross"]["0.9"][1] if "0.9" in r4["cross"] else None, final=r4["final"])
    if rec["again"]["rows"] is not None:
        rec["relearning_saving"] = 1 - rec["again"]["rows"] / E1[1]
rec["seconds"] = round(time.time() - t0)
f.write_text(json.dumps(rec))
print(json.dumps({k: v for k, v in rec.items() if k not in ("parts",)}))

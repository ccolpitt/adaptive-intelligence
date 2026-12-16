"""exp-161: cheaper true parts for four in a row (4x4, pieces fall). usage: run161.py SEED ARM [OUTDIR]
ARM = A | P0 | P1 | P2 | P3
  A   four in a row from nothing (to exact score 0.90, cap 12,000 games).
  Pk  first the two true parts (line of four for the player who just moved; can the player to move make four) are
      taught until both are 0.95 right on 4,000 held-back boards or 150,000 exposures are used, then four in a row.
      P0 the round-twelve way (batch 64, learning rate 0.002).  P1 batch 256, learning rate 0.005.
      P2 as P0 but half of every batch is drawn from the questions the network now gets wrong ("positions that matter").
      P3 as P1 with the same focus on wrong questions.
An exposure = one showing of one question for one part (batch 64 = 128 exposures)."""
import json, sys, time
from pathlib import Path
sys.path.insert(0, "/local/home/cmcol/projects/adaptive-intelligence/.worktrees/games/growing_networks/work/gamesmix")
from mixlib import *

seed, arm = int(sys.argv[1]), sys.argv[2]
out = Path(sys.argv[3] if len(sys.argv) > 3 else "/local/home/cmcol/projects/adaptive-intelligence/swarm/agents/adversarial/runs/exp161")
out.mkdir(parents=True, exist_ok=True)
f = out / f"{arm}-s{seed}.json"
if f.exists():
    print("done already", f); sys.exit()
G4 = game("d44k4")
torch.manual_seed(seed)
net = MixNet()
rec = dict(seed=seed, arm=arm)
t0 = time.time()
CAP = 150000
if arm != "A":
    batch, lr = (256, 5e-3) if arm in ("P1", "P3") else (64, 2e-3)
    focus = arm in ("P2", "P3")
    B, M, Y = part_set(G4, 20000, seed)
    test = part_set(G4, 4000, seed + 5000)
    rng = np.random.RandomState(seed)
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    shown, wrong = 0, np.arange(len(B))
    ho = part_accuracy(net, G4, *test)
    while shown < CAP:
        for _ in range(16):
            n_f = batch // 2 if (focus and len(wrong) > 0) else 0
            idx = np.concatenate([rng.randint(0, len(B), batch - n_f), wrong[rng.randint(0, len(wrong), n_f)] if n_f else np.zeros(0, int)])
            lg = net.aux_logits(G4, B[idx], torch.as_tensor(M[idx]))
            loss = F.binary_cross_entropy_with_logits(lg, torch.as_tensor(Y[idx]))
            opt.zero_grad(); loss.backward(); opt.step()
            shown += batch * 2
        ho = part_accuracy(net, G4, *test)
        if focus:   # which training questions are still wrong (a forward pass over the question set; not counted as showings)
            with torch.no_grad():
                pr = (net.aux_logits(G4, B[:6000], torch.as_tensor(M[:6000])) > 0).float().numpy()
            wrong = np.nonzero((pr != Y[:6000]).any(1))[0]
        if ho.min() >= 0.95:
            break
    rec["parts"] = dict(exposures=shown, heldback=[float(x) for x in ho], reached=bool(ho.min() >= 0.95))
rec["parts_exposures"] = rec.get("parts", {}).get("exposures", 0)
rec["score_before_game"] = tlib.score_net(net, "d44k4")
L = Learner(G4, net, yard("d44k4"), seed=seed)
r1 = play2(L, 12000, stop_at=0.90, decay_total=20000)
rec["game"] = dict(cross=r1["cross"], games=r1["games"], rows=r1["rows"], final=r1["final"], work=r1["work"])
c = r1["cross"].get("0.9")
rec["game_rows"] = c[1] if c else None
rec["part_plus_game"] = (c[1] + rec["parts_exposures"]) if c else None
rec["seconds"] = round(time.time() - t0)
f.write_text(json.dumps(rec))
print(arm, seed, {k: rec[k] for k in ("parts_exposures", "game_rows", "part_plus_game", "score_before_game", "seconds")}, rec.get("parts", {}).get("heldback"), flush=True)

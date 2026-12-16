"""exp-163: the rules of exp-162 on the larger game, four in a row on 4x4 (the other game for part A is three in a row on 4x4). usage: run162.py SEED GAME RULE [OUTDIR]
GAME = d44k4.  RULE = base | pool | opening | openpool (both)   (see advlib.py)
Part A (free openings): train in blocks of 320 self-play games until the exact score is 0.90 (cap 6000 games); then
  strength = points against the perfect player (random among best moves), both seats, 30 games each;
  resilience 2 = exact score on this game after the OTHER game is learned to 0.90 with the plain rule, no practice.
Part B (never-trained openings): the first player may open only in the allowed slots during training (all rules),
  3,200 games; then points against the perfect player when the first move is forced into a never-trained slot
  versus an allowed slot (network first and network second)."""
import json, sys, time
from pathlib import Path
from advlib import *

seed, gname, rule = int(sys.argv[1]), sys.argv[2], sys.argv[3]
out = Path(sys.argv[4] if len(sys.argv) > 4 else "/local/home/cmcol/projects/adaptive-intelligence/swarm/agents/adversarial/runs/exp163")
out.mkdir(parents=True, exist_ok=True)
f = out / f"{gname}-{rule}-s{seed}.json"
if f.exists():
    print("done already", f); sys.exit()
OTHER = {"d44k4": "d44k3"}
ALLOWED = {"d44k4": [0, 1]}
HELD = {"d44k4": [2, 3]}
g = game(gname)
sol = g.solve()
rng = np.random.RandomState(seed)
t0 = time.time()


def make(net, name, sd, restricted=False):
    kw = dict(seed=sd)
    if rule == "epsdown":
        kw["eps_sched"] = lambda n: max(0.1, 0.7 - 0.6 * n / 3000)
    if rule == "endfirst":
        kw["endfirst"] = 3000
    if rule in ("pool", "openpool"):
        kw["pool"] = True
    if rule in ("opening", "openpool"):
        kw["opening"] = True
    if restricted:
        kw["allowed_first"] = ALLOWED[name]
    return AdvLearner(game(name), net, yard(name), **kw)


def to_target(L, cap, T=0.90):
    cross, base = {}, L.games
    s = L.score(count=False)
    while L.games - base < cap:
        for _ in range(10):
            L.selfplay_round()
        for gr in L.opt.param_groups:
            gr["lr"] = L.lr * max(0.05, 1 - (L.games - base) / cap)
        s = L.score(count=False)
        for t in (0.8, 0.9):
            if s >= t and str(t) not in cross:
                cross[str(t)] = L.games - base
        if s >= T:
            break
    return cross, s


rec = dict(seed=seed, game=gname, rule=rule)
# ---- part A
torch.manual_seed(seed)
net = MixNet()
L = make(net, gname, seed)
cross, s = to_target(L, 12000)
rec["A"] = dict(cross=cross, final=s, games=L.games, rows=L.rows_train, work=L.work)
net.eval()
rec["A"]["vs_perfect_first"] = play_vs_perfect(net, g, sol, rng, n_per=30, as_first=True)
rec["A"]["vs_perfect_second"] = play_vs_perfect(net, g, sol, rng, n_per=30, as_first=False)
net.train()
og = OTHER[gname]
Lo = AdvLearner(game(og), net, yard(og), seed=seed + 7)          # plain rule for the second game
c2, s2 = to_target(Lo, 6000)
rec["A"]["second_cross"] = c2
rec["A"]["first_after_second"] = Lo.score(count=False, game=g, y=yard(gname))
# ---- part B
torch.manual_seed(seed + 1000)
netb = MixNet()
Lb = make(netb, gname, seed + 1000, restricted=True)
for _ in range(20):
    for _ in range(10):
        Lb.selfplay_round()
netb.eval()
B = dict(exact=Lb.score(count=False))
for tag, slots in (("held", HELD[gname]), ("allowed", ALLOWED[gname])):
    B[tag + "_first"] = play_vs_perfect(netb, g, sol, rng, first_slots=slots, n_per=10, as_first=True)
    B[tag + "_second"] = play_vs_perfect(netb, g, sol, rng, first_slots=slots, n_per=10, as_first=False)
rec["B"] = B
rec["seconds"] = round(time.time() - t0)
f.write_text(json.dumps(rec))
print(gname, rule, seed, rec["A"]["cross"], round(rec["A"]["final"], 3), rec["A"]["vs_perfect_first"], rec["A"]["vs_perfect_second"],
      round(rec["A"]["first_after_second"], 3), {k: round(v, 3) for k, v in B.items()}, rec["seconds"], flush=True)

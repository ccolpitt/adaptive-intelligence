import sys, time, json
sys.dont_write_bytecode = True
sys.path.insert(0, "/local/home/cmcol/projects/adaptive-intelligence/growing_networks/work/oneprogram")
import op, torch
names = sys.argv[1].split(",")
seed = int(sys.argv[2]); hp = json.loads(sys.argv[3]) if len(sys.argv) > 3 else {}
tasks, D, K, vocab = op.build_menu(names); V = len(vocab)
print("D", D, "K", K, "V", V)
# are the instructions distinct and independent?
M = torch.stack([t["d"] for t in tasks]); print("rank", torch.linalg.matrix_rank(M).item(), "of", len(tasks))
L = op.Learner(tasks, D, K, V, seed, hp); t0 = time.time(); r = L.run()
print({k: r[k] for k in ("all_ok", "n_right", "H", "seconds", "ledger_total", "expo_all", "parked", "gate_fail")}, "wall", round(time.time() - t0, 1))
for l in r["log"]: print(l)

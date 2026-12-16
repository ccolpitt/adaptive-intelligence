"""20261216 hardware: train the one program on the 16-task ladder (seed 13800) and save the network, to time the real thing."""
import sys, time, json
sys.dont_write_bytecode = True
sys.path.insert(0, "/local/home/cmcol/projects/adaptive-intelligence/growing_networks/work/oneprogram")
import op, torch
names = ["copy", "not", "and", "or", "same", "different", "and_then_or", "n_equal", "n_less", "n_plus_one_check", "n_add", "c_all_ops", "B1", "B2", "B3", "B4"]
seed = int(sys.argv[1]); tasks, D, K, vocab = op.build_menu(names); V = len(vocab)
L = op.Learner(tasks, D, K, V, seed); r = L.run()
print(dict(D=D, K=K, V=V, H=r["H"], all_ok=r["all_ok"], seconds=r["seconds"]))
op.save_artifact(L.net, f"/local/home/cmcol/projects/adaptive-intelligence/growing_networks/work/hardware/net_{seed}.pt")
open(f"net_{seed}.json", "w").write(json.dumps(dict(D=D, K=K, V=V, H=r["H"], all_ok=bool(r["all_ok"]), seconds=r["seconds"], opens=[L.net.n_open(t["d"]) for t in tasks])))

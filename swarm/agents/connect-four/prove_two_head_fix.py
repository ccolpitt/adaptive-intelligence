"""Score the champion with the loop's own player-building function, flag on
and off. usage (from the worktree): prove_two_head_fix.py on|off -> out/fix_<arm>.json"""
import sys, json, time, pathlib, torch
sys.path.insert(0, ".")
from harness.improvement_loop import Store
from harness.cycle_loop import CycleLoopConfig, _thinking_player, _q_of, _pv_of
from harness.tasks.connect4_ladder import Connect4LadderTask
torch.set_num_threads(1)
arm = sys.argv[1]
out = pathlib.Path("/local/home/cmcol/projects/adaptive-intelligence/swarm/agents/connect-four/out")
out.mkdir(exist_ok=True)
store = Store("store")
module, _ = store.archive.load_policy("connect4-L5-pol-00190")
module.eval()
cfg = CycleLoopConfig(lineage_id="x", rubric_id="y", two_head_search=(arm == "on"))
t = time.time()
player = _thinking_player(cfg, "policy-value", _pv_of(module), _q_of(module), 200, 7, 6, 7, seed=0)
r = Connect4LadderTask().benchmark.score(player)
d = {"arm": arm, "score": r.score, "per_rung": r.detail["per_rung"], "seconds": round(time.time() - t),
     "mean_nodes_per_move": player.total_nodes_evaluated / max(1, player.total_moves)}
(out / f"fix_{arm}.json").write_text(json.dumps(d, indent=1))
print(d)

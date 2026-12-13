"""Round six: one Connect Four self-play training run that writes one row of standard measures per cycle.

One process, one core, resumable (state saved after each cycle; rerun the same command to continue).
Each row of runs/NAME/curves.jsonl holds, against games played so far:
  games                  self-play games played
  ladder                 score on the 168-game solver ladder (no search), the project's standard yardstick
  d1, d2                 win rate (draw = half) against the depth-1 and depth-2 solvers, 400 games each, fixed openings
  vs_random              win rate (draw = half) against a uniformly random player, 200 games (frozen benchmark)
  unique_states          distinct positions the search has been asked about in self-play so far
  states_per_move        mean positions examined by the search per move this cycle
  dead, blown            share of ReLU units that never fired on a FIXED sample of positions (dead), and share whose
                         largest output on that sample exceeds BLOWN_AT (blown); units = every ReLU output
                         (channel and board cell for convolution layers, node for the 128-node layer)
  dead_detectors         share of convolution detectors (channels) that never fire at any cell on the sample
  policy_loss, value_loss mean over this cycle's training steps (move loss: cross-entropy to the search's visit counts;
                         value loss: squared error to the game result)
  train_cpu_s, score_cpu_s  processor seconds of this process for self-play plus training, and for scoring, cumulative

    python experiments/c4_curves.py --name base_s1 --seed 1 --games 2400 --out DIR [--sampling-moves 12 --conv-layers 3
        --channels 64 --lr 0.001 --cycle 200 --budget 50]
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402

from harness.agents.policy_value import PolicyValueConfig, PolicyValueTrainer  # noqa: E402
from harness.tasks.connect4 import Connect4Env, RandomVsBenchmark  # noqa: E402
from harness.tasks.connect4_fine_yardstick import fine_score  # noqa: E402
from harness.tasks.connect4_ladder import SolverLadderBenchmark  # noqa: E402

BLOWN_AT = 10.0   # a unit is "blown up" when its largest output over the fixed sample exceeds 10
SAMPLE_SEED = 20261213
SAMPLE_N = 1500


def fixed_sample(n: int = SAMPLE_N, seed: int = SAMPLE_SEED) -> np.ndarray:
    """n positions taken from games of uniformly random play, each stopped at a random move number
    (0 to 30) before the game ends. Same positions for every run."""
    rng = np.random.default_rng(seed)
    out = []
    while len(out) < n:
        env = Connect4Env()
        env.reset()
        stop = int(rng.integers(0, 31))
        for _ in range(stop):
            if env.done:
                break
            env.step(int(rng.choice(env.legal_actions())))
        if not env.done:
            out.append(env.obs())
    return np.stack(out).astype(np.float32)


def unit_health(net: nn.Module, sample: np.ndarray) -> dict:
    """Dead and blown-up shares over every ReLU output, measured on the fixed sample in evaluation mode."""
    acts = {}
    hooks = []

    def keep(name):
        def h(_m, _i, out):
            acts[name] = out.detach()
        return h
    for name, m in net.named_modules():
        if isinstance(m, nn.ReLU):
            hooks.append(m.register_forward_hook(keep(name)))
    if hasattr(net, "value_fc"):   # the 128-node layer uses a functional ReLU: apply it to the layer's output
        hooks.append(net.value_fc.register_forward_hook(lambda _m, _i, out: acts.__setitem__("value_fc", torch.relu(out.detach()))))
    was = net.training
    net.eval()
    with torch.inference_mode():
        net(torch.from_numpy(sample))
    net.train(was)
    for h in hooks:
        h.remove()
    units = dead = blown = 0
    det = det_dead = 0
    layers = {}
    for name, a in acts.items():
        mx = a.amax(0)               # largest output of each unit over the sample
        d = int((mx <= 0).sum())
        b = int((mx > BLOWN_AT).sum())
        units += mx.numel(); dead += d; blown += b
        layers[name] = [round(d / mx.numel(), 4), round(b / mx.numel(), 4), round(float(mx.max()), 2)]
        if a.dim() == 4 and name.startswith("trunk"):
            ch = a.amax((0, 2, 3))
            det += ch.numel(); det_dead += int((ch <= 0).sum())
    return {"dead": round(dead / units, 4), "blown": round(blown / units, 4),
            "dead_detectors": round(det_dead / max(det, 1), 4), "units": units, "by_layer": layers}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--games", type=int, required=True, help="stop after this many self-play games")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--cycle", type=int, default=200, help="games per cycle (one row per cycle)")
    ap.add_argument("--budget", type=int, default=50)
    ap.add_argument("--sampling-moves", type=int, default=12)
    ap.add_argument("--conv-layers", type=int, default=3)
    ap.add_argument("--channels", type=int, default=64)
    ap.add_argument("--lr", type=float, default=0.001)
    ap.add_argument("--head", default="conv1x1")
    ap.add_argument("--score-every", type=int, default=1, help="score every k cycles")
    ap.add_argument("--time-only", action="store_true", help="play one cycle, print seconds, write nothing")
    a = ap.parse_args()
    torch.set_num_threads(1)
    cfg = PolicyValueConfig(seed=a.seed, head_kind=a.head, search_budget=a.budget, connect_n=4,
                            lr=a.lr, weight_decay=1e-4, gamma=0.99, batch_size=128, train_steps_per_game=4,
                            buffer_capacity=100000, channels=a.channels, hidden=128, conv_layers=a.conv_layers,
                            c_puct=1.4, dirichlet_noise=0.25, sampling_moves=a.sampling_moves,
                            value_loss_weight=1.0, mirror_augmentation=True, fast_inference=True)
    tr = PolicyValueTrainer(6, 7, 7, cfg)
    n_weights = sum(p.numel() for p in tr.net.parameters())
    run = a.out / a.name
    sample = fixed_sample()
    if a.time_only:
        t0 = time.process_time()
        for _ in range(a.cycle):
            tr.play_game(Connect4Env())
        t1 = time.process_time()
        q = tr.q_function()
        lad = SolverLadderBenchmark().score(q).score
        t2 = time.process_time()
        fine = fine_score(q)
        t3 = time.process_time()
        rnd = RandomVsBenchmark().score(q).score
        t4 = time.process_time()
        unit_health(tr.net, sample)
        print(json.dumps({"weights": n_weights, "play_train_s": round(t1 - t0, 1), "ladder_s": round(t2 - t1, 1),
                          "fine_s": round(t3 - t2, 1), "random_s": round(t4 - t3, 1),
                          "health_s": round(time.process_time() - t4, 2), "ladder": lad}))
        return
    run.mkdir(parents=True, exist_ok=True)
    state_path = run / "state.ckpt"
    log = run / "curves.jsonl"
    prog = {"games": 0, "train_cpu": 0.0, "score_cpu": 0.0, "cycle_no": 0}
    if state_path.exists():
        st = torch.load(state_path, weights_only=False)
        tr.load_checkpoint(st["trainer"])
        prog = st["prog"]
        print(f"resumed at {prog}", flush=True)
    (run / "config.json").write_text(json.dumps({**vars(a), "out": str(a.out), "weights": n_weights}, indent=1))

    def score_row(extra: dict) -> dict:
        t0 = time.process_time()
        q = tr.q_function()
        lad = SolverLadderBenchmark().score(q)
        fine = fine_score(q)
        rnd = RandomVsBenchmark().score(q).score
        h = unit_health(tr.net, sample)
        prog["score_cpu"] += time.process_time() - t0
        row = {"name": a.name, "seed": a.seed, "weights": n_weights, "games": prog["games"],
               "ladder": round(lad.score, 4), "per_rung": lad.detail["per_rung"],
               "d1": fine["d1"], "d2": fine["d2"], "vs_random": round(rnd, 4),
               "unique_states": len(tr.unique_states_seen),
               "dead": h["dead"], "blown": h["blown"], "dead_detectors": h["dead_detectors"],
               "units": h["units"], "by_layer": h["by_layer"],
               "train_cpu_s": round(prog["train_cpu"], 1), "score_cpu_s": round(prog["score_cpu"], 1)}
        row.update(extra)
        return row

    def write(row: dict) -> None:
        with open(log, "a") as f:
            f.write(json.dumps(row) + "\n")
        print(json.dumps({k: row[k] for k in ("games", "ladder", "d1", "d2", "vs_random", "dead", "blown",
                                              "train_cpu_s", "score_cpu_s") if k in row}), flush=True)

    if prog["games"] == 0:
        write(score_row({"policy_loss": None, "value_loss": None, "states_per_move": None}))
    while prog["games"] < a.games:
        t0 = time.process_time()
        pl, vl, ss, mv = [], [], 0, 0
        for _ in range(a.cycle):
            s = tr.play_game(Connect4Env())
            pl += s.policy_losses; vl += s.value_losses
            ss += s.search_states; mv += s.moves
        prog["train_cpu"] += time.process_time() - t0
        prog["games"] += a.cycle
        prog["cycle_no"] += 1
        # the search runs on every move of self-play (both sides), so moves is the number of searches
        extra = {"policy_loss": round(float(np.mean(pl)), 4) if pl else None,
                 "value_loss": round(float(np.mean(vl)), 4) if vl else None,
                 "states_per_move": round(ss / max(mv, 1), 2)}
        if prog["cycle_no"] % a.score_every == 0 or prog["games"] >= a.games:
            write(score_row(extra))
        tmp = run / "state.ckpt.tmp"
        torch.save({"trainer": tr.checkpoint(), "prog": prog}, tmp)
        tmp.replace(state_path)
    print("finished", flush=True)


if __name__ == "__main__":
    main()

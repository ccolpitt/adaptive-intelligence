#!/bin/bash
# Start (or resume) the policy-gradient runs. Safe any time: a live run is left alone.
WT=/local/home/cmcol/projects/adaptive-intelligence/.worktrees/c4-methods
M=/local/home/cmcol/projects/adaptive-intelligence/swarm/agents/c4-methods
PY=/local/home/cmcol/projects/adaptive-intelligence/.venv/bin/python
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
cd $WT
# name core args...
launch() { name=$1; core=$2; shift 2; d=$M/runs/$name; mkdir -p $d
  if [ -f $d/pid ] && kill -0 "$(cat $d/pid)" 2>/dev/null; then echo "$name alive"; return; fi
  setsid nohup taskset -c $core $PY -u experiments/exp_040_policy_gradient.py train --root $d "$@" >> $d/log.txt 2>&1 < /dev/null &
  echo $! > $d/pid; echo "$name started pid $!"; }
#launch ppo-s1 3 --method ppo --seed 1
#launch ppo-s2 4 --method ppo --seed 2
#launch a2c-s1 11 --method a2c --seed 1
#launch a2c-s2 12 --method a2c --seed 2
# round-2 setup after the first marks showed entropy collapse (see notes.md): soft start, entropy 0.05, lr 1e-4
launch ppo2-s1 11 --method ppo --seed 1 --ent 0.05 --lr 1e-4 --soft-init
launch ppo2-s2 12 --method ppo --seed 2 --ent 0.05 --lr 1e-4 --soft-init
# head start (exp-042): search recipe from the ppo-s2 0.5 core-hour weights, 6 cycles of 200 games
d=$M/runs/hs-ppo-s2-0.5h; mkdir -p $d
if [ -f $d/pid ] && kill -0 "$(cat $d/pid)" 2>/dev/null; then echo hs alive; else
cd $WT/experiments && setsid nohup taskset -c 3 $PY -u exp_042_head_start.py run --start $M/start-ppo-s2-0.5h.pt --seed 301 --root $d/store --cycles 6 --tag ppo05 >> $d/log.txt 2>&1 < /dev/null &
echo $! > $d/pid; echo hs started; fi
# shaping arms (exp-041): ppo2 setup, seed 1, to 0.5 core-hours, both on core 4
launch shape-threat-s1 4 --method ppo --seed 1 --ent 0.05 --lr 1e-4 --soft-init --shaping threat --marks 0.25,0.5 --max-hours 0.5
launch shape-step-s1 4 --method ppo --seed 1 --ent 0.05 --lr 1e-4 --soft-init --shaping step --marks 0.25,0.5 --max-hours 0.5
# ppo3: ppo2 setup plus 0..6 random opening moves per game (not learned from), seed 1, to 0.5 core-hours
launch ppo3-s1 11 --method ppo --seed 1 --ent 0.05 --lr 1e-4 --soft-init --random-open 6 --marks 0.25,0.5 --max-hours 0.5

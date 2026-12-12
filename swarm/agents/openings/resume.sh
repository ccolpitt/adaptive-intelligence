#!/bin/bash
# Start (or restart) every exp-030 run that is not alive. Safe to run any time.
# Each run resumes from its last finished cycle. One run per core, one store per run.
WT=/local/home/cmcol/projects/adaptive-intelligence/.worktrees/openings
M=/local/home/cmcol/projects/adaptive-intelligence/swarm/agents/openings
PY=/local/home/cmcol/projects/adaptive-intelligence/.venv/bin/python
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
mkdir -p $M/runs
cd $WT
i=0
for arm in control openings; do for seed in 101 102 103; do
  core=$((5+i)); i=$((i+1)); name=$arm-s$seed; d=$M/runs/$name; mkdir -p $d
  if [ -f $d/pid ] && kill -0 "$(cat $d/pid)" 2>/dev/null; then echo "$name alive (pid $(cat $d/pid), core $core)"; continue; fi
  setsid nohup taskset -c $core $PY -u experiments/exp_030_random_openings.py run --arm $arm --seed $seed --root $d/store >> $d/log.txt 2>&1 < /dev/null &
  echo $! > $d/pid; echo "$name started (pid $!, core $core)"
done; done

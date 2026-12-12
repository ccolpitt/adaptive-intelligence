#!/bin/bash
# exp-033-flush-denormals: start (or restart) every run that is not alive.
# READY, NOT LAUNCHED. Launch only after the six exp-030 training runs have finished
# (they use cores 5 to 10), and after a person has agreed (see handoff.md).
# Safe to run any time: a run that is alive is left alone, a dead one resumes from its
# last finished cycle. One run per core, one store per run, one thread per process.
#
#   usage:  launch_exp033.sh [core core core core core core]     (default 5 6 7 8 9 10)
#
# Order of cores: control s201, s202, s203, flush s201, s202, s203.
# Estimated cost: control about 0.27 h per cycle, flush about 0.14 h per cycle (one-core
# figures from faster-loop, scaled; a loaded machine can add 30-50%), 12 cycles each:
# about 15 core-hours in all, about 3.5 h on the clock with six cores.
WT=/local/home/cmcol/projects/adaptive-intelligence/.worktrees/connect-four
M=/local/home/cmcol/projects/adaptive-intelligence/swarm/agents/connect-four
PY=/local/home/cmcol/projects/adaptive-intelligence/.venv/bin/python
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
cores=("$@"); [ ${#cores[@]} -eq 0 ] && cores=(5 6 7 8 9 10)
mkdir -p $M/exp033
cd $WT || exit 1
# register once (the run command refuses to start if the registered text differs)
$PY experiments/exp_033_flush_denormals.py register 2>&1 | tail -1
i=0
for arm in control flush; do for seed in 201 202 203; do
  core=${cores[$i]}; i=$((i+1)); name=$arm-s$seed; d=$M/exp033/$name; mkdir -p $d
  if [ -f $d/pid ] && kill -0 "$(cat $d/pid)" 2>/dev/null; then echo "$name alive (pid $(cat $d/pid), core $core)"; continue; fi
  setsid nohup taskset -c $core $PY -u experiments/exp_033_flush_denormals.py run --arm $arm --seed $seed --root $d/store >> $d/log.txt 2>&1 < /dev/null &
  echo $! > $d/pid; echo "$name started (pid $!, core $core)"
done; done

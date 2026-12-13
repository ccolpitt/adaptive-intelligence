#!/bin/zsh
# tuning chain on core 2: separate side, then shared variants (resumable)
cd /local/home/cmcol/projects/adaptive-intelligence/growing_networks/work/deepladder
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
PY=/local/home/cmcol/projects/adaptive-intelligence/.venv/bin/python
taskset -c 2 $PY sweep_sep.py >> sweep_sep.log 2>&1
for v in $@; do
  taskset -c 2 $PY sweep_shared.py $v >> sweep_shared_$v.log 2>&1
done
echo chain done >> chain.log

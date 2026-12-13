#!/bin/zsh
cd /local/home/cmcol/projects/adaptive-intelligence
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
taskset -c 2 .venv/bin/python growing_networks/work/parts/run_main.py > growing_networks/work/parts/main2.log 2>&1
echo "main exit $?" >> growing_networks/work/parts/main2.log
taskset -c 2 .venv/bin/python growing_networks/work/parts/run_pair.py > growing_networks/work/parts/pair.log 2>&1
echo "pair exit $?" >> growing_networks/work/parts/pair.log
echo finished > growing_networks/work/parts/chain2.done

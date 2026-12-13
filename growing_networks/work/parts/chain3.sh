#!/bin/zsh
cd /local/home/cmcol/projects/adaptive-intelligence
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
taskset -c 2 .venv/bin/python growing_networks/work/parts/run_main.py --seeds 9200 9201 9202 9203 9204 9205 9206 9207 9208 9209 --tag check --arms full_work full_work_q full_slice person_q addonly full_slice_05 full_work_05 > growing_networks/work/parts/check.log 2>&1
taskset -c 2 .venv/bin/python growing_networks/work/parts/run_layers.py --seeds 9200 9201 9202 9203 9204 --tag check --arms one_layer two_layers > growing_networks/work/parts/check_layers.log 2>&1
echo finished > growing_networks/work/parts/chain3.done

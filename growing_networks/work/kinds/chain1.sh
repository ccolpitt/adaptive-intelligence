#!/bin/bash
cd /local/home/cmcol/projects/adaptive-intelligence
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
while kill -0 $(cat growing_networks/work/kinds/k002.pid) 2>/dev/null; do sleep 5; done
taskset -c 2 .venv/bin/python growing_networks/work/kinds/k002_rule.py --seeds 9100 9101 9102 9103 --tag k003 --arms minus_group minus_max minus_eq minus_mask minus_prod minus_gate minus_div minus_run > growing_networks/work/kinds/k003.log 2>&1
echo done > growing_networks/work/kinds/k003.done

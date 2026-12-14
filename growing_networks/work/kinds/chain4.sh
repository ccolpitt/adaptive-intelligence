#!/bin/bash
cd /local/home/cmcol/projects/adaptive-intelligence
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
while [ ! -f growing_networks/work/kinds/chain3.done ]; do sleep 5; done
taskset -c 2 .venv/bin/python growing_networks/work/kinds/k002_rule.py --seeds 9100 9101 9102 9103 9104 --tag k006 --arms bun_prod_group_max__prod-gate__eq-prod__div-gate > growing_networks/work/kinds/k006.log 2>&1
echo done > growing_networks/work/kinds/chain4.done

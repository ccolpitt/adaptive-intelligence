#!/bin/bash
cd /local/home/cmcol/projects/adaptive-intelligence
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
while kill -0 458039 2>/dev/null; do sleep 5; done
R="taskset -c 2 .venv/bin/python growing_networks/work/kinds/k002_rule.py"
$R --seeds 9100 9101 9102 9103 9104 9105 --tag k004 --arms set_prod_group_max set_prod_group set_prod_group_max_run set_prod_group_max_mask > growing_networks/work/kinds/k004.log 2>&1
$R --seeds 9100 9101 9102 9103 9104 9105 --arms kap3 > growing_networks/work/kinds/k002b.log 2>&1
$R --seeds 9100 9101 9102 9103 9104 --tag k005 --arms l2_prod_group_max_run > growing_networks/work/kinds/k005.log 2>&1
echo done > growing_networks/work/kinds/chain3.done

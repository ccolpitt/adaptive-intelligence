#!/bin/bash
cd /local/home/cmcol/projects/adaptive-intelligence
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
while [ ! -f growing_networks/work/kinds/k003.done ]; do sleep 5; done
taskset -c 2 .venv/bin/python growing_networks/work/kinds/k002_rule.py --seeds 9106 9107 9108 9109 --arms k05 k0 addonly > growing_networks/work/kinds/k002x.log 2>&1
taskset -c 2 .venv/bin/python growing_networks/work/kinds/k002_rule.py --arms kap3 > growing_networks/work/kinds/k002b.log 2>&1
taskset -c 2 .venv/bin/python growing_networks/work/kinds/k002_rule.py --seeds 9100 9101 9102 9103 9104 9105 --arms kap10 > growing_networks/work/kinds/k002c.log 2>&1
echo done > growing_networks/work/kinds/chain2.done

#!/bin/bash
cd /local/home/cmcol/projects/adaptive-intelligence
while pgrep -f ex03b_fixed.py > /dev/null; do sleep 5; done
for m in lm_hinge_decay0.001 lm_hinge_decay0.01 lm_hinge_decay0.1; do
  taskset -c 0 .venv/bin/python growing_networks/work/exposures/ex05_decay.py --method $m
done

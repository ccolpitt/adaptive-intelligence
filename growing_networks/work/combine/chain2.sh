#!/bin/sh
cd /local/home/cmcol/projects/adaptive-intelligence
while pgrep -f combine/chain.sh > /dev/null; do sleep 20; done
taskset -c 3 .venv/bin/python growing_networks/work/combine/cmb004_design.py > growing_networks/work/combine/cmb004.log 2>&1

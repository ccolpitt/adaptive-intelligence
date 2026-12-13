#!/bin/sh
cd /local/home/cmcol/projects/adaptive-intelligence
taskset -c 3 .venv/bin/python growing_networks/work/combine/cmb002_sparse.py > growing_networks/work/combine/cmb002.log 2>&1
taskset -c 3 .venv/bin/python growing_networks/work/combine/cmb003_grow.py > growing_networks/work/combine/cmb003.log 2>&1

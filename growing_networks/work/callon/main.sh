#!/bin/bash
cd /local/home/cmcol/projects/adaptive-intelligence/growing_networks/work/callon
export OMP_NUM_THREADS=1
PY=../../../.venv/bin/python
taskset -c 2 $PY -W ignore run.py rows_R.jsonl 13200-13211 R > run_R.log 2>&1
taskset -c 2 $PY -W ignore chains.py rows_chains.jsonl 13200-13211 > run_chains.log 2>&1
taskset -c 2 $PY -W ignore run.py rows_F.jsonl 13200-13211 F > run_F.log 2>&1
taskset -c 2 $PY -W ignore run.py rows_O.jsonl 13200-13211 O > run_O.log 2>&1
touch main.done

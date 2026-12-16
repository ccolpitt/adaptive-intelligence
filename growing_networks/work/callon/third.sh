#!/bin/bash
cd /local/home/cmcol/projects/adaptive-intelligence/growing_networks/work/callon
export OMP_NUM_THREADS=1
while [ ! -f second.done ]; do sleep 10; done
taskset -c 2 ../../../.venv/bin/python -W ignore runz.py rows_Z.jsonl 13200-13211 R rows_R.jsonl > run_Z.log 2>&1
taskset -c 2 ../../../.venv/bin/python -W ignore runz.py rows_ZS.jsonl 13200-13211 S rows_S.jsonl > run_ZS.log 2>&1
touch third.done

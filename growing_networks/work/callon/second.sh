#!/bin/bash
cd /local/home/cmcol/projects/adaptive-intelligence/growing_networks/work/callon
export OMP_NUM_THREADS=1
while [ ! -f main.done ]; do sleep 10; done
taskset -c 2 ../../../.venv/bin/python -W ignore run.py rows_S.jsonl 13200-13211 S > run_S.log 2>&1
touch second.done

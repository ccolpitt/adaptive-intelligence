#!/bin/bash
cd /local/home/cmcol/projects/adaptive-intelligence/growing_networks/work/callon
export OMP_NUM_THREADS=1
PY=../../../.venv/bin/python
CH=n_equal,parity4,parity6,abs_diff,any_row_full,has_line,count6,lit_diff,faster_clip
taskset -c 2 $PY -W ignore chains.py rows_chainsS.jsonl 13200-13211 alone,S,ctrlS > run_chainsS.log 2>&1
taskset -c 2 $PY -W ignore run.py rows_Srep.jsonl 13220-13259 S $CH > run_Srep.log 2>&1
taskset -c 2 $PY -W ignore runz.py rows_ZSrep.jsonl 13220-13259 S rows_Srep.jsonl $CH > run_ZSrep.log 2>&1
taskset -c 2 $PY -W ignore run.py rows_Rrep.jsonl 13220-13259 R $CH > run_Rrep.log 2>&1
taskset -c 2 $PY -W ignore runz.py rows_ZRrep.jsonl 13220-13259 R rows_Rrep.jsonl $CH > run_ZRrep.log 2>&1
touch fourth.done

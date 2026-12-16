#!/bin/bash
cd /local/home/cmcol/projects/adaptive-intelligence
while [ ! -f growing_networks/work/channels/all.done ]; do sleep 10; done
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
taskset -c 4 .venv/bin/python growing_networks/work/channels/run_c.py c5 base,checks 13410,13411,13412,13413,13414,13415,13416,13417,13418,13419
touch growing_networks/work/channels/c5.done

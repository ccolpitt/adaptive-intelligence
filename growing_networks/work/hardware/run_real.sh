cd /local/home/cmcol/projects/adaptive-intelligence/growing_networks/work/hardware
export OMP_NUM_THREADS=1
taskset -c 8 /local/home/cmcol/projects/adaptive-intelligence/.venv/bin/python real_net.py 13800 > real_13800.log 2>&1

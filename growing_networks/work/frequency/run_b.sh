cd /local/home/cmcol/projects/adaptive-intelligence/growing_networks/work/frequency
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
while pgrep -f "f001_growth.py" > /dev/null; do sleep 20; done
taskset -c 5 ../../../.venv/bin/python f23_uneven_stream.py > f23.log 2>&1

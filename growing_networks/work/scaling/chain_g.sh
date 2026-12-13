cd /local/home/cmcol/projects/adaptive-intelligence/growing_networks/work/scaling
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
while pgrep -f "sh chain_f.sh" > /dev/null; do sleep 10; done
taskset -c 1 ../../../.venv/bin/python run_arm2.py d_skills 4 base 650 660
taskset -c 1 ../../../.venv/bin/python run_arm3.py d_skills 4 h_base 650 660
taskset -c 1 ../../../.venv/bin/python run_arm3.py d_skills 4 h_pool256_k4_q25 650 660
taskset -c 1 ../../../.venv/bin/python ladder_carry.py main 650 651 652 653 654 655 656 657 658 659

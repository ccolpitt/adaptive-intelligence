for cfg in "128 0.005 0.01 0 6000" "128 0 0.01 0 6000" "64 0 0.003 0 12000" "48 0 0.003 0 12000" "32 0 0.003 0 12000"; do
 echo "== $cfg"; taskset -c 3 env OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 ../../../.venv/bin/python pilot1.py $cfg 2>&1 | tail -2 | cut -c1-420
done

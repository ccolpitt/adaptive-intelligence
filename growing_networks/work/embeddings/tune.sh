#!/bin/bash
cd /local/home/cmcol/projects/adaptive-intelligence/growing_networks/work/embeddings
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
for hp in "{}" "{'hmax':256}" "{'lr':0.1}" "{'grow_h':4,'hmax':256}" "{'lr':0.1,'grow_h':4,'hmax':256}" "{'n_old':4,'hmax':256}" "{'H0':32,'hmax':256}"; do
  taskset -c 3 ../../../.venv/bin/python tune.py "$hp" 13391
done

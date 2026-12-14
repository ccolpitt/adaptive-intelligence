#!/bin/bash
# 20261214 Demonstrations of the main results. One name, one result.
# Usage:  demos/run.sh <name>          (from anywhere)
#         CORE=3 demos/run.sh <name>   (to choose the processor core; default 0)
# Every demonstration uses random starts that no experiment used, prints its
# result, and deletes the small result file it wrote. None trains a large
# network. What to look for in the output is in demos/README.md.
set -e
ROOT=/local/home/cmcol/projects/adaptive-intelligence
PY=$ROOT/.venv/bin/python
CORE=${CORE:-0}
TAG=demo$(date +%s)
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
RUN="taskset -c $CORE $PY -W ignore"
W=$ROOT/growing_networks/work

case "$1" in
  play)        # play Connect Four against the best network (interactive)
    cd $ROOT && $PY -m harness play --lookahead 200 ;;
  bank)        # the task bank: every question written out, every "builds on" link checked
    cd $W/taskbank && $RUN check_bank.py ;;
  share)       # finding P1: sharing neurons where a quick test says to
    cd $W/joinsmall && $RUN jrun.py nested 4 5000,5001,5002,5003,5004,5005 rows_verify_$TAG.json 'sepfinal;jfinal;jpart_fit' > /dev/null \
      && $PY tab.py rows_verify_$TAG.json 'jfinal;jpart_fit' sepfinal; rm -f rows_verify_$TAG.json ;;
  selfpaced)   # finding P2: one learner that runs its own practice
    cd $W/selfpaced && $RUN verify.py 5100,5101,5102 $TAG | grep -E "HELD|WRONG"; rm -f verify_$TAG.json verify_${TAG}_freshw.json ;;
  experts)     # finding P3: a network that switches its own parts off
    cd $W/experts && $RUN pilot1.py 128 0 0.01 5200 6000 ;;
  kinds)       # finding P5: what the softmax group and the maximum neuron are for
    cd $ROOT && $RUN $W/kinds/k002_rule.py --seeds 5300 5301 5302 --tag $TAG --arms set_prod_group_max addonly --tasks pointer largest4 > /dev/null \
      && $PY $W/kinds/rep002.py $TAG | grep '^|'; rm -f $W/kinds/results/rows_$TAG.jsonl ;;
  grow)        # finding P6: grow from one neuron, then remove; ends at the smallest known network
    cd $ROOT && $RUN $W/growrules/exp.py gr01 --seeds 5400 5401 --tag $TAG --tasks B1 --kinds p | grep -E "^B1|fixed_"; rm -f $W/growrules/results/gr01_$TAG.json ;;
  unseen)      # finding P6: sums never shown in training
    cd $ROOT && $RUN $W/growrules/exp.py gr05 --seeds 5500 5501 5502 5503 --tag $TAG --variants decay0.03_w1000 | grep sumdiff; rm -f $W/growrules/results/gr05_$TAG.json ;;
  transfer)    # finding O3: a small board helps a larger board
    cd $W/transfer && $RUN $ROOT/demos/transfer_demo.py 5600; rm -f $ROOT/swarm/agents/transfer/runs/pre/pre-d43k3-s5600.* ;;
  linelength)  # finding P7: three in a row does not carry over to four in a row
    cd $W/linelength && $RUN show_wrong.py 5700; rm -f $ROOT/swarm/agents/linelength/runs/pre/*-s5700.* ;;
  onenet)      # finding P4: the bracket tasks as one plain PyTorch program
    cd $ROOT && NH_TAG=_$TAG taskset -c $CORE $PY -W ignore $W/nohands/nh_exp.py e2 5800,5801,5802; rm -f $W/nohands/rows_e2_$TAG.json ;;
  *)
    echo "usage: demos/run.sh play|bank|share|selfpaced|experts|kinds|grow|unseen|transfer|linelength|onenet"; exit 1 ;;
esac

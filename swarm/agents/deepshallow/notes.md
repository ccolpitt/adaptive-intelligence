# 20261216 notes: deepshallow, round thirteen (scratch pad)
Start 02:12 UTC, end 04:42. Core 1. Seeds 13100-13199 (ds01 13100-13109, ds03 13110-13119, ds04 13150-13159).
Code: growing_networks/work/deepshallow/dp.py (rules, run, classify), exp.py (driver), analyse.py (tables), register.py/register2.py.
Running: go1.sh (ds01) pid 1495689, go2.sh (ds03 then ds04, waits for ds01.done) pid 1501852. Check results/*.jsonl line counts; *.done files mean finished.
Smoke tests (seeds 1-5, not registered): durability is at/below commonest share for all no-practice rules; locking + answer range for later tasks gave 'deep'.

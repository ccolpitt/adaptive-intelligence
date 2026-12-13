# gatedreuse notes (round nine), started 19:50 UTC 2026-12-13, core 0

- Code: growing_networks/work/gatedreuse/gr.py (Gated learner), run.py (runner), report.py (table, registered results), agg.py (tuning tables), tune*.sh and tune*.log (tuning on seeds 100-102), main.sh and main.log (registered runs, seeds 200-209). Imports decide's code read-only; caches written only to gatedreuse/cache (decide's s1_cfg.json copied in; decide's rows read in place).
- Gate: forward value exactly 1[s>0]; gradient through sigmoid(s); loss = log loss + lam x open gates; Adam, own step size glr.
- Screening: gates are decided on a 25-step warm-up on 32 questions; closed gates are then not computed (no cost, no way to reopen). Without screening every training step on the full question set pays for all gates (tune1: ops 8 cost 5 to 25 times separate nets).
- Tuning findings (seeds 100-102): answers-only with lam 0.002: chain 0.15-0.55, ops 8 1.5-3.4, mixed 1.3-1.9. lam 0.03: chain about 2.1 (= fresh), ops 8 0.9-1.1, mixed 0.8-1.0, nested 4 0.5. Slower gates, ramp, bigger screen set (128, 512 questions), more fresh/less fresh neurons (n0), fallback to reopen, leave-one-out closing: none gave one lam that serves both.
- Reason seen in a debug run: on 32 questions 16 fresh neurons already fit, so closing any one gate costs only 0.003-0.03 log loss; the chain's gain is in compute (fewer neurons to grow), which a loss penalty cannot see.
- Mistake to report: I used `pkill -x python` once, which could have ended another agent's python process on this machine. I did not check. Told the coordinator.

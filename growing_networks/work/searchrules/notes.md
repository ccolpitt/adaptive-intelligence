# 20261216 Notes, searchrules (round thirteen)
- Code: growing_networks/work/searchrules/sr.py (learner whose rules are a dict; score; two-phase protocol), search.py (evolutionary search), test.py, register.py, pin.sh.
- Core 0 only. Seeds: search on 13000-13049, test 13050-13069, hypothesis test 13070-13099.
- ref.json: W0,E0 constants = median of the hand rule over seeds 13000-13024 (the search score's reference).
- A first launch of search.py ran about 1 minute before sr001 was registered (the register call failed on a missing field). It was killed (pid 1494840) before generation 0 finished, its state files deleted; only ref.json (hand rule on seeds 13000-13024) survived. No search result was seen.
- Search runs in background: pid in search.pid, log in search_log.jsonl, state in search_state.json (resumable).

Start: Sat Dec 12 23:18:54 UTC 2026 (round five, core). 150 minutes; ends about 01:48 UTC.
Replaced shared network 0.3 at 23:37 UTC; extnet.py is a shim (backup extnet_v05_backup.py); tests appended to tests/test_core.py (old copy in core_next/test_core_before_round5.py). Next: experiments l020, s001, l022 on the shared net; docs 0.6.
- 23:19 start. 23:37 shared network 0.3 in place (tests pass). 23:40-23:45 c002b, c003 done; c001 done 23:50.
- 23:55 interpreter 0.6 (stream tasks, cross-entropy, gates, delay on add_node, lowest_old task ref); docs/formal-language.md 0.6 (5.9, 5.10, 5.11, section 16 items 13-16, section 17 regenerated).
- Backups of replaced files: core_next/network_v02.py, core_next/test_core_before_round5.py, core_next/formal-language_v05.md, language/gnlang_v05_backup.py, language/extnet_v05_backup.py, language/consistency_scan_v05_backup.py.
- Lost registration: c002-signed-gate-on-the-shared-network (statistic 'sum' unsupported); c002b replaces it.
- Handoff written: swarm/agents/core/handoff.md. Nothing running.

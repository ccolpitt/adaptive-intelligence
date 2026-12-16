p = "/local/home/cmcol/projects/adaptive-intelligence/growing_networks/work/durable/dp.py"
s = open(p).read()
a = s.index("            # rule d: add neurons when stuck")
b = s.index("            # rule b: tests of tasks believed right")
new = '''            # rule d: add neurons when stuck
            if cf["grow"] or cf.get("selfgrow"):
                if cf.get("selfwin"):
                    # self-measured stall (no fixed window): every open task has had 2*lpw visits since it was opened or since the last
                    # addition, and none has had its loss fall by `drop` (share of the older half's mean) from the older to the newer half
                    op = [u for u in names if not believed[u] and u not in parked]
                    stalled = bool(op) and all(len(hist[u]) >= 2 * lpw and np.mean(hist[u][-lpw:]) > (1 - cf["drop"]) * np.mean(hist[u][-2 * lpw:-lpw]) for u in op)
                    fire = bool(stalled and net.H < cf["hmax"])
                    foc = max(op, key=lambda u: last[u]) if fire else None
                else:
                    S = sum(last[u] for u in names if not believed[u] and u not in parked and np.isfinite(last[u]))
                    allseen = all(np.isfinite(last[u]) for u in names if not believed[u] and u not in parked)
                    Sbuf.append(S if allseen else np.nan); Sbuf = Sbuf[-cf["win"] - 1:]
                    fire = bool(allseen and len(Sbuf) > cf["win"] and self.step - last_growth >= cf["win"] and not np.isnan(Sbuf[0]) and Sbuf[0] > 0
                                and S > (1 - cf["drop"]) * Sbuf[0] and net.H < cf["hmax"])
                    foc = max(set(recent), key=recent.count) if fire else None
                if fire:
                    k = max(1, len([u for u in names if not believed[u] and u not in parked])) if cf.get("selfgrow") else cf["grow"]
                    net.add_neurons(k); last_growth = self.step; Sbuf = []; self.n_growths += 1
                    if cf.get("selfwin"):
                        for u in names:
                            if not believed[u]:
                                hist[u] = []
                    focus_cnt[foc] = focus_cnt.get(foc, 0) + 1
                    focus_loss0.setdefault(foc, last[foc])
                    if cf["park"] and focus_cnt[foc] >= cf["park_n"] and last[foc] > (1 - cf["park_drop"]) * focus_loss0[foc]:
                        parked.add(foc)
'''
open(p, "w").write(s[:a] + new + s[b:])
print("patched")

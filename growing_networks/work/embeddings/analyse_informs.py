"""analyse_informs.py [rows file] [--report]: emb003. Excess help of A for B = (showings of B from nothing - showings of B after A) minus the mean of the same
over the unrelated tasks A' (no 'builds on' either way, anywhere in the bank's chain, and a different bank skill). Rank correlation (Spearman) over all ordered pairs, per start."""
import sys, os, json; sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, "/local/home/cmcol/projects/adaptive-intelligence/swarm")
import numpy as np, emb, bank, informs
H = os.path.dirname(os.path.abspath(__file__)); path = sys.argv[1] if len(sys.argv) > 1 and not sys.argv[1].startswith("--") else os.path.join(H, "rows_informs.json")
R = json.load(open(path)); S = informs.SET; sk = {n: bank.get(n).skill for n in S}
words = {n: set(emb.tokens(bank.get(n).doc)) for n in S}
syms = {}
for n in S:
    s = bank.get(n); ins = {("b" if s.skill in emb.BIT_SKILLS else "n") + str(v) for q, _ in s.questions for v in q}; ans = {("b" if isinstance(a, bool) else "n") + str(a) for _, a in s.questions}; syms[n] = ins | {"a" + x for x in ans}
cl = {n: informs.closure(n) for n in S}
def unrelated(A, B): return A != B and A not in cl[B] and B not in cl[A] and sk[A] != sk[B]
pairs = [(A, B) for A in S for B in S if A != B]
feat = dict(word_overlap=lambda A, B: len(words[A] & words[B]) / max(len(words[A]), len(words[B])),
            shared_symbols=lambda A, B: len(syms[A] & syms[B]) / max(len(syms[A]), len(syms[B])),
            builds_on=lambda A, B: float(A in cl[B]), same_skill=lambda A, B: float(sk[A] == sk[B]))
res = {k: [] for k in ["cosine"] + list(feat)}; res["auc_cosine_builds_on"] = []; res["auc_word_builds_on"] = []; res["rho_help_raw_cosine"] = []
exc_all = {}; cos_all = {}; edge_help = []; nonedge_help = []; unrel_help = []; near_zero = []
for s, row in R.items():
    help_ = {(A, B): row["scratch"][B] - row["after"][f"{A}|{B}"] for A, B in pairs}
    exc = {}
    for A, B in pairs:
        U = [help_[(a, B)] for a in S if unrelated(a, B)]; exc[(A, B)] = help_[(A, B)] - float(np.mean(U))
    cs = {(A, B): row["cos"][f"{A}|{B}"] for A, B in pairs}
    y = [exc[p] for p in pairs]
    res["cosine"].append(emb.spearman([cs[p] for p in pairs], y)); res["rho_help_raw_cosine"].append(emb.spearman([cs[p] for p in pairs], [help_[p] for p in pairs]))
    for k, f in feat.items(): res[k].append(emb.spearman([f(*p) for p in pairs], y))
    e = [p for p in pairs if p[0] in cl[p[1]]]; ne = [p for p in pairs if p not in e]
    def auc(f, pos, neg): return float(np.mean([(f(*a) > f(*b)) + 0.5 * (f(*a) == f(*b)) for a in pos for b in neg]))
    res["auc_cosine_builds_on"].append(auc(lambda A, B: cs[(A, B)], e, ne)); res["auc_word_builds_on"].append(auc(feat["word_overlap"], e, ne))
    edge_help.append(np.mean([exc[p] for p in e])); nonedge_help.append(np.mean([exc[p] for p in ne])); unrel_help.append(np.mean([help_[p] for p in pairs if unrelated(*p)]))
    for p in pairs: exc_all.setdefault(p, []).append(exc[p]); cos_all.setdefault(p, []).append(cs[p])
pool_exc = [np.mean(exc_all[p]) for p in pairs]
pooled = {"cosine": emb.spearman([np.mean(cos_all[p]) for p in pairs], pool_exc)}
for k, f in feat.items(): pooled[k] = emb.spearman([f(*p) for p in pairs], pool_exc)
print("starts:", len(R), " ordered pairs:", len(pairs), " pairs with a 'builds on' edge in this set:", sum(p[0] in cl[p[1]] for p in pairs))
print("rank correlation of feature with excess help, per start: median [min, max]")
for k in res: print("  %-22s %.3f [%.3f, %.3f]" % (k, np.median(res[k]), np.min(res[k]), np.max(res[k])))
print("pooled over starts (mean excess help per pair, mean cosine per pair):", {k: round(v, 3) for k, v in pooled.items()})
print("mean excess help (showings of B saved beyond unrelated tasks): pairs with a builds-on edge %.1f ; other pairs %.1f ; mean raw help from unrelated tasks %.1f" % (np.mean(edge_help), np.mean(nonedge_help), np.mean(unrel_help)))
sc = np.mean([[R[s]["scratch"][B] for B in S] for s in R], 0); print("mean showings to learn each task from nothing:", dict(zip(S, np.round(sc, 1))))
top = sorted(pairs, key=lambda p: -np.mean(exc_all[p]))[:10]; print("ten pairs with most excess help (mean showings saved):", [(a + ">" + b, round(float(np.mean(exc_all[(a, b)])), 1), a in cl[b]) for a, b in top])
bot = sorted(pairs, key=lambda p: np.mean(exc_all[p]))[:6]; print("six pairs with most harm:", [(a + ">" + b, round(float(np.mean(exc_all[(a, b)])), 1)) for a, b in bot])
if "--report" in sys.argv:
    import protocol
    protocol.report(os.environ.get("EXP_ID", "emb003-space-predicts-informs"), dict(arms={"cosine": {"rho_excess_help": res["cosine"]}, "word_overlap": {"rho_excess_help": res["word_overlap"]}, "shared_symbols": {"rho_excess_help": res["shared_symbols"]}, "builds_on": {"rho_excess_help": res["builds_on"]}}),
                    notes="rank correlations per start; see handoff", agent="embeddings")
json.dump(dict(res=res, pooled=pooled), open(os.path.join(H, "tables_" + os.path.basename(path)), "w"), indent=1)

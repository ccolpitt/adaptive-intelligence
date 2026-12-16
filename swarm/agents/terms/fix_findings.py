"""Term fixes for wiki/Findings.md. Each edit names a line and an exact old string;
it is applied only if the old string is on that line. Prints a log."""
import re, sys
P = "wiki/Findings.md"
lines = open(P, encoding="utf-8").read().split("\n")
log = []

def sub(ln, old, new, count=None):
    s = lines[ln - 1]
    n = s.count(old)
    if n == 0:
        log.append(f"MISSING line {ln}: {old!r}")
        return
    lines[ln - 1] = s.replace(old, new) if count is None else s.replace(old, new, count)
    log.append(f"ok {ln}: {old!r} -> {new!r} (x{n})")

# held-back instead of unseen / share right
sub(94, "answers the most unseen questions", "answers the most held-back questions")
sub(94, "0.7 of unseen sums and 0.9 of unseen comparisons", "0.7 of held-back sums and 0.9 of held-back comparisons")
sub(196, "share of unseen sums answered", "held-back accuracy on sums")
sub(196, "mixed on unseen questions", "mixed on held-back questions")
sub(1937, "share of unseen sums answered", "held-back accuracy on sums")
sub(1805, "answers about ten times more unseen questions", "answers about ten times more held-back questions")
sub(1805, "share of unseen questions right", "held-back accuracy")
sub(1805, "answered unseen pointer questions", "answered held-back pointer questions")
sub(1824, '"Unseen" is the share of held-back questions answered right.', "Held-back accuracy is the share of held-back questions answered right.")
sub(1826, "| Unseen, the rule's network | Unseen, adding neurons only | Unseen, always the commonest answer |",
    "| Held-back accuracy, the rule's network | Held-back accuracy, adding neurons only | Held-back accuracy, always the commonest answer |")
sub(1834, "with 1.00 unseen", "with held-back accuracy 1.00")
sub(1834, "with 0.23 unseen", "with held-back accuracy 0.23")
sub(1834, "with 0.56 unseen", "with held-back accuracy 0.56")
sub(1840, "answers unseen pairings", "answers held-back pairings")
sub(1877, "the share of unseen sums answered right", "the held-back accuracy on sums")
sub(1880, "share of unseen questions answered", "held-back accuracy")
sub(1897, "**Share right** is the fraction", "**Held-back accuracy** is the fraction")
sub(1905, "Share right on held-back questions 1.00", "Held-back accuracy 1.00")
sub(1907, "share right 0.73 against 0.15", "held-back accuracy 0.73 against 0.15")
sub(1916, "Share right on held-back questions (higher is better)", "Held-back accuracy (higher is better)")
sub(1942, "on unseen questions, supports", "on held-back questions, supports")
sub(1943, "Fair on unseen sums", "Fair on held-back sums")
sub(1947, "share of unseen sums answered", "held-back accuracy on sums")
sub(1949, "For unseen questions, a third", "For held-back questions, a third")
sub(1968, "Unseen questions (six runs", "Held-back questions (six runs")
sub(1981, "On unseen sums", "On held-back sums")
sub(1985, "For unseen questions the pattern", "For held-back questions the pattern")
sub(2049, "The share right was", "The accuracy was")
sub(2196, "Mastery of an unseen task", "Mastery of a held-back task")
sub(2625, "right on unseen patches", "right on held-back patches")
sub(2631, "500 unseen positions", "500 held-back positions")
sub(2679, "lines on unseen pictures", "lines on held-back pictures")
sub(2681, "2,000 unseen pairs", "2,000 held-back pairs")
sub(2763, "on unseen clips", "on held-back clips")
sub(2937, "answered unseen.", "answered on held-back questions.")
sub(2952, "answered unseen.", "answered on held-back questions.")
sub(3337, "answers unseen sums", "answers held-back sums")
sub(3337, "of unseen sums right", "of held-back sums right")

# the ratio -> learning compute ratio
sub(563, "measured by the ratio of the shared", "measured by the learning compute ratio of the shared")
sub(590, "why the ratio fell", "why the learning compute ratio fell")
sub(598, "lowered the ratio from", "lowered the learning compute ratio from")
sub(678, "The ratio on this ladder", "The learning compute ratio on this task ladder")
sub(728, "how the ratio changes", "how the learning compute ratio changes")
sub(730, "measured the ratio for each", "measured the learning compute ratio for each")
sub(746, "did not predict the ratio", "did not predict the learning compute ratio")
sub(1020, "the ratio was 0.95", "the learning compute ratio was 0.95")
sub(1058, "the ratio is about 39", "the learning compute ratio is about 39")
sub(572, "the ratio was below 1", "the learning compute ratio was below 1")
sub(118, '(in the findings often just "the ratio")', '(older findings often say just "the ratio")')

# switches (the noun) -> gates
sub(78, "with switches set by neurons", "with gates set by neurons")
sub(93, "the switches were set by neurons", "the gates were set by neurons")
sub(871, "through switches that cost", "through gates that cost")
sub(1040, "because the switches were a table", "because the gates were a table")
sub(1042, "compute the switches from", "compute the gates from")
sub(1063, "(1.29 with the switches)", "(1.29 with the gates)")

# mixed lessons -> lessons
for ln in (154, 440, 500, 512, 527):
    sub(ln, "mixed lessons", "lessons")

# fresh networks -> separate networks ; squashed
sub(595, "Four fresh networks of the shared network's size", "Four separate networks, each of the shared network's size,")
sub(825, "(fresh networks with the warm-up", "(separate networks with the warm-up")
sub(2048, "a fresh network taught the same questions", "a separate network taught the same questions")
sub(2017, "how the answer is squashed", "which activation function shapes the answer")

# seeds -> random starts (prose only, not the Records lists of seed numbers)
sub(629, "on three other seeds", "from three other random starts")
sub(703, "on other seeds", "from other random starts")
sub(1668, "the coordinator's seeds", "the coordinator's random starts")
sub(3198, "medians over many seeds", "medians over many random starts")

# bare "ladder" -> task ladder / solver ladder (prose only; not inside backticks)
SOLVER = {1189, 1208, 1220, 1221}
TASK = [161, 210, 295, 309, 472, 542, 574, 576, 648, 678, 691, 726, 754, 762, 764, 937, 1025, 1079,
        1087, 1110, 1130, 1132, 1766, 2086, 2333, 2337, 2339, 2345]
pat = re.compile(r"(?<![\w-])(ladder)(?![\w-])")
def fix_ladder(ln, word):
    s = lines[ln - 1]
    parts = re.split(r"(`[^`]*`)", s)
    out = []
    for p in parts:
        if p.startswith("`"):
            out.append(p); continue
        def r(m):
            pre = p[:m.start()]
            if re.search(r"(task |solver |seeing |prediction |task-|solver-)$", pre):
                return m.group(0)
            return word
        out.append(pat.sub(r, p))
    new = "".join(out)
    if new != s:
        lines[ln - 1] = new
        log.append(f"ok {ln}: ladder -> {word}")
    else:
        log.append(f"unchanged {ln}: ladder")
for ln in TASK: fix_ladder(ln, "task ladder")
for ln in SOLVER: fix_ladder(ln, "solver ladder")

open(P, "w", encoding="utf-8").write("\n".join(lines))
print("\n".join(log))

"""Assemble wiki/Findings.md from the front matter and the six writers' part files. Run once, from the repository root.

    .venv/bin/python swarm/agents/findings-rewrite/assemble.py

It splits each part file at its `## Part N.` headings, puts the parts in order 1 to 11, joins the two halves of
Part 1, adds an anchor before every part heading, builds the index of findings from the headings, and reports any
link that has no anchor.
"""
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent
PARTS = ROOT / "wiki" / "findings-parts"

chunks = {}                      # part number -> text
order_in_file = []
for name in ["part-01a.md", "part-02-07-08-09.md", "part-03.md", "part-04-05-06.md", "part-10-11.md"]:
    s = (PARTS / name).read_text()
    pieces = re.split(r"(?m)^(?=## Part \d+\.)", s)
    for p in pieces:
        m = re.match(r"## Part (\d+)\.", p)
        if m:
            chunks[int(m.group(1))] = p.rstrip() + "\n"
        elif p.strip():
            raise SystemExit(f"text before the first part heading in {name}: {p[:80]!r}")
chunks[1] = chunks[1].rstrip() + "\n\n" + (PARTS / "part-01b.md").read_text().strip() + "\n"

# one convictions anchor only: the front matter has it
for k in chunks:
    chunks[k] = chunks[k].replace('<a id="convictions"></a>\n', "")

body = ""
index_rows = []
for n in sorted(chunks):
    text = chunks[n]
    title = re.match(r"## (Part \d+\. [^\n]+)", text).group(1)
    body += f'\n<a id="part-{n}"></a>\n' + text
    index_rows.append(f"| **[{title}](#part-{n})** | | | |")
    for m in re.finditer(r'(?m)^### Finding ([A-Z]\d+)\. ([^\n]+)\n\n\| \| \|\n\|---\|---\|\n\| \*\*When\*\* \| ([^\n]+) \|\n\| \*\*Outcome\*\* \| ([^\n]+) \|', text):
        fid, head, when, outcome = m.groups()
        when_short = re.split(r"[;(]", when)[0].strip()
        outcome_short = re.split(r"[(.;]", outcome)[0].strip()
        index_rows.append(f"| [{fid}](#{fid.lower()}) | {head} | {when_short} | {outcome_short} |")

front = (HERE / "front.md").read_text().rstrip() + "\n"
index = ('\n<a id="index"></a>\n## Index of findings\n\nThe parts are in the order below. Inside each part the findings are in '
         "order of time.\n\n| Finding | What was found | When (UTC) | Outcome |\n|---|---|---|---|\n" + "\n".join(index_rows) + "\n")
out = front + index + body
(ROOT / "wiki" / "Findings.md").write_text(out)

anchors = set(re.findall(r'<a id="([^"]+)"></a>', out))
links = set(re.findall(r"\]\(#([^)]+)\)", out))
n_find = len(re.findall(r"(?m)^### Finding ", out))
n_index = sum(1 for r in index_rows if r.startswith("| ["))
print("parts:", sorted(chunks), "| findings:", n_find, "| in index:", n_index, "| words:", len(out.split()))
print("links with no anchor:", sorted(links - anchors))
dup = [a for a in anchors if out.count(f'<a id="{a}"></a>') > 1]
print("anchors used twice:", dup)

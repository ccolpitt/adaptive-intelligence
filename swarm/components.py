"""Print the component library as a readable page.

    python swarm/components.py > docs/components.md

components.json is the single source of truth. This script only renders it,
so the page and the versions experiments record can never disagree.
"""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def render():
    lib = json.loads((ROOT / "components.json").read_text())
    comps = lib["components"]
    out = ["# Component library", "",
           "*Generated from `components.json` by `python swarm/components.py`. "
           "Edit the JSON, not this page.*", "",
           "Every working part of the system has a plain name, a version, and a "
           "statement of what it does and what it works with. Every experiment "
           "record stores the versions it ran with, so any result can be traced "
           "to the exact parts that produced it.", "",
           f"**How versions change.** {lib['version_rule']}", ""]
    streams = []
    for c in comps.values():
        if c["stream"] not in streams:
            streams.append(c["stream"])
    for stream in streams:
        out += [f"## {stream.capitalize()}", "",
                "| Part | Version | What it does | Works with | Where |",
                "|---|---|---|---|---|"]
        for name, c in comps.items():
            if c["stream"] != stream:
                continue
            lock = " (protected)" if c.get("protected") else ""
            out.append(f"| **{name}**{lock} | {c['version']} | {c['what']} | "
                       f"{', '.join(c['works_with'])} | `{c['path']}` |")
        out.append("")
    out += ["## Version history", ""]
    for name, c in comps.items():
        for line in c["history"]:
            out.append(f"- **{name}** {line}")
    out.append("")
    return "\n".join(out)


if __name__ == "__main__":
    print(render())

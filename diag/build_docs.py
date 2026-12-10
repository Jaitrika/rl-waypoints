"""Fill {{analyze:<section>}} / {{cmd:<name>}} placeholders in *.template.md with generated output.

Usage: python diag/build_docs.py diag/DIAGNOSIS.template.md DIAGNOSIS.md
Every number in a generated block comes from results*/ CSVs, diag/ pickles from our own runs,
the in-tree training logs (data.pkl) or git, never typed by hand.
"""
import os
import re
import subprocess
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PY = os.path.join(os.path.dirname(REPO), ".venv", "bin", "python")
CMDS = {
    "trainlog": [PY, "diag/trainlog.py"],
    "provenance": ["bash", "diag/provenance.sh"],
}


def run(cmd):
    out = subprocess.run(cmd, cwd=REPO, capture_output=True, text=True, check=True).stdout.rstrip()
    return out


def fill(m):
    kind, name = m.group(1), m.group(2)
    if kind == "analyze":
        out = run([PY, "repro/analyze.py", name])
        # drop the "## section" header line; the template supplies its own heading
        return "\n".join(l for l in out.splitlines() if not l.startswith("## "))
    out = run(CMDS[name])
    return out if out.lstrip().startswith("|") else "```\n" + out + "\n```"


src, dst = sys.argv[1], sys.argv[2]
text = open(os.path.join(REPO, src)).read()
text = re.sub(r"\{\{(analyze|cmd):([a-z_0-9]+)\}\}", fill, text)
open(os.path.join(REPO, dst), "w").write(text)
print(f"wrote {dst}")

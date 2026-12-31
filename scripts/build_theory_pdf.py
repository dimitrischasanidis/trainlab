"""Typeset docs/THEORY.md to docs/THEORY.pdf.

THEORY.md uses GitHub's math syntax (```math fences for display, $`...`$ for
inline) because that is the form GitHub renders reliably. This script rewrites
it to ordinary TeX delimiters and runs pandoc + pdflatex.

    python scripts/build_theory_pdf.py
"""
from __future__ import annotations

import pathlib
import re
import subprocess
import sys
import tempfile

ROOT = pathlib.Path(__file__).resolve().parents[1]
SRC = ROOT / "docs" / "THEORY.md"
OUT = ROOT / "docs" / "THEORY.pdf"

HEADER = r"""
\usepackage{amsmath,amssymb}
\usepackage{microtype}
\allowdisplaybreaks
\setlength{\emergencystretch}{3em}
"""


def to_pandoc(md: str) -> str:
    md = re.sub(r"```math\n(.*?)\n```", lambda m: "$$\n" + m.group(1) + "\n$$", md, flags=re.S)
    md = re.sub(r"\$`(.+?)`\$", lambda m: "$" + m.group(1).strip() + "$", md, flags=re.S)
    md = md.replace("A typeset copy is in [`THEORY.pdf`](THEORY.pdf).", "")
    # The contents list uses GitHub anchors; LaTeX builds its own table of contents.
    md = re.sub(r"\*\*Contents\*\*\n\n(?:\d+\. \[.*\n)+", "", md)
    md = re.sub(r"\A# .*\n", "", md)  # the H1 becomes the PDF title
    return md


def main() -> int:
    text = to_pandoc(SRC.read_text())
    with tempfile.TemporaryDirectory() as tmp:
        tmp = pathlib.Path(tmp)
        (tmp / "theory.md").write_text(text)
        (tmp / "header.tex").write_text(HEADER)
        cmd = [
            "pandoc", str(tmp / "theory.md"), "-o", str(OUT),
            "--from", "markdown+tex_math_dollars-auto_identifiers",
            "--pdf-engine", "pdflatex",
            "--include-in-header", str(tmp / "header.tex"),
            "--shift-heading-level-by=-1", "--toc", "--toc-depth", "1",
            "-V", "geometry:margin=1in", "-V", "fontsize=11pt", "-V", "colorlinks=true",
            "-M", "title=Theory: the mathematics of training procedures",
            "-M", "author=trainlab",
        ]  # fmt: skip
        proc = subprocess.run(cmd, capture_output=True, text=True)
        if proc.returncode != 0:
            sys.stderr.write(proc.stdout + proc.stderr)
            return proc.returncode
    print(f"wrote {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

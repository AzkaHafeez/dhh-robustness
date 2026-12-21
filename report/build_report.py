"""Assemble the final report from report/sections/*.md and the generated tables (A4.4, K4.2).

    python report/build_report.py            # -> report/report.md and report/report.docx
    python report/build_report.py --md-only  # -> report/report.md only

Every table is regenerated from results/ by src.eval.tables_md and inserted where a section says
<!-- table: name -->, so no number in a table is typed by hand. The .docx is written by report/build_docx.js
(npm package "docx"; run `npm install --prefix report` once). On Windows with Word installed, Word then fills in
the table of contents; elsewhere Word offers to update it when the file is opened.
    python report/build_report.py --draft    # preview: allows TODO text and missing figures
"""
import argparse
import json
import os
import re
import struct
import subprocess
import sys
from pathlib import Path

REPORT = Path(__file__).resolve().parent
ROOT = REPORT.parent
sys.path.insert(0, str(ROOT))

SECTIONS = ["abstract", "intro", "related", "methods_data", "models_training", "evaluation", "results", "demo",
            "discussion", "conclusion", "reproducibility", "references"]
UNNUMBERED = {"Abstract", "References"}
TITLE = {
    "course": "CS-245 Machine Learning · Semester Project · Final Report",
    "dept": "SEECS-NUST Department of Computing",
    "title": "Hearing the Alarm in the Noise",
    "subtitle": "Robustness of Environmental Sound Classifiers for Deaf and Hard-of-Hearing Alerts",
    "authors": [("Azka Hafeez", "501760", "BSCS-14A"), ("Khadija Iftikhar", "502430", "BSCS-14A")],
    "instructor": "Dr. Muhammad Imran Malik",
    "short": "Hearing the Alarm in the Noise · Final Report",
}
TABLE_RE = re.compile(r"<!--\s*table:\s*([a-z0-9_]+)\s*-->")
IMAGE_RE = re.compile(r"^!\[([^\]]*)\]\(([^)]+)\)$")
CAPTION_RE = re.compile(r"^\*((?:Table|Figure) \d+\..*)\*$")


def refresh_tables():
    from src.eval import tables_md
    tables_md.main()


def assemble(draft=False):
    """-> combined Markdown with tables inserted and image paths relative to report/."""
    parts = []
    for name in SECTIONS:
        path = REPORT / "sections" / f"{name}.md"
        text = path.read_text(encoding="utf-8")

        def table(m):
            f = REPORT / "tables" / f"{m.group(1)}.md"
            if not f.exists():
                raise SystemExit(f"{path.name}: table {m.group(1)!r} was not generated")
            return f.read_text(encoding="utf-8").rstrip("\n")

        def image(m):
            src = (path.parent / m.group(2)).resolve()
            if not src.exists():
                if draft:
                    return f"[missing figure: {m.group(2)}]"
                raise SystemExit(f"{path.name}: missing figure {src}")
            return f"![{m.group(1)}]({Path(os.path.relpath(src, REPORT)).as_posix()})"

        text = TABLE_RE.sub(table, text)
        text = re.sub(r"^!\[([^\]]*)\]\(([^)]+)\)$", image, text, flags=re.M)
        left = [line for line in text.splitlines() if "TODO" in line]
        if left and not draft:
            raise SystemExit(f"{path.name}: unfinished text: {left[0][:80]}")
        parts.append(text.strip())
    return "\n\n".join(parts) + "\n"


def inline(text):
    """**bold** (may contain *italic*), *italic*, `code` -> list of runs."""
    runs = []
    for tok in re.split(r"(\*\*(?:[^*]|\*[^*]+\*)+\*\*|`[^`]+`|\*[^*]+\*)", text):
        if not tok:
            continue
        if tok.startswith("**"):
            runs += [dict(r, bold=True) for r in inline(tok[2:-2])]
        elif tok.startswith("`"):
            runs.append({"text": tok[1:-1], "code": True})
        elif tok.startswith("*") and len(tok) > 2:
            runs.append({"text": tok[1:-1], "italics": True})
        else:
            runs.append({"text": tok})
    return runs


def png_size(path):
    with open(path, "rb") as f:
        head = f.read(24)
    assert head[:8] == b"\x89PNG\r\n\x1a\n", path
    return struct.unpack(">II", head[16:24])


def blocks(markdown):
    """Combined Markdown -> list of blocks for build_docx.js."""
    out, para, lines, i, section = [], [], markdown.splitlines(), 0, 0

    def flush():
        if para:
            out.append({"type": "p", "runs": inline(" ".join(para))})
            para.clear()

    while i < len(lines):
        line = lines[i].rstrip()
        if not line.strip():
            flush()
        elif m := re.match(r"^(#{1,3}) (.*)$", line):
            flush()
            level, text = len(m.group(1)), m.group(2)
            if level == 1 and text not in UNNUMBERED:
                section += 1
                text = f"{section} {text}"
            out.append({"type": "h", "level": level, "text": text})
        elif m := IMAGE_RE.match(line):
            flush()
            path = (REPORT / m.group(2)).resolve()
            w, h = png_size(path)
            out.append({"type": "image", "path": str(path), "width": w, "height": h, "alt": m.group(1)})
        elif m := CAPTION_RE.match(line):
            flush()
            out.append({"type": "caption", "runs": inline(m.group(1)), "kind": m.group(1).split()[0]})
        elif line.startswith("|"):
            flush()
            rows = []
            while i < len(lines) and lines[i].startswith("|"):
                cells = [c.strip() for c in lines[i].strip().strip("|").split("|")]
                if not all(re.fullmatch(r":?-+:?", c) for c in cells):
                    rows.append([inline(c) for c in cells])
                i += 1
            out.append({"type": "table", "rows": rows})
            continue
        elif m := re.match(r"^(\d+)\. (.*)$", line):
            flush()
            out.append({"type": "li", "ordered": True, "runs": inline(m.group(2))})
        elif m := re.match(r"^- (.*)$", line):
            flush()
            out.append({"type": "li", "ordered": False, "runs": inline(m.group(1))})
        else:
            para.append(line.strip())
        i += 1
    flush()
    return out


def update_toc(docx):
    """Let Word fill in the table of contents (and page numbers in it); skipped where Word is absent."""
    ps = (f"$w = New-Object -ComObject Word.Application; $w.Visible = $false; "
          f"$d = $w.Documents.Open('{docx}'); $d.TablesOfContents(1).Update(); $d.Save(); $d.Close(); $w.Quit()")
    try:
        subprocess.run(["powershell", "-NoProfile", "-Command", ps], check=True, timeout=180)
        return True
    except (OSError, subprocess.SubprocessError) as e:
        print(f"table of contents not updated ({e!r}); Word asks to update fields on opening")
        return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--md-only", action="store_true")
    ap.add_argument("--no-tables", action="store_true", help="use report/tables as they are")
    ap.add_argument("--draft", action="store_true", help="allow TODO text and missing figures (preview only)")
    args = ap.parse_args()
    if not args.no_tables:
        refresh_tables()
    md = assemble(args.draft)
    (REPORT / "report.md").write_text(md, encoding="utf-8", newline="\n")
    print("-> report/report.md")
    if args.md_only:
        return
    build = REPORT / "build"
    build.mkdir(exist_ok=True)
    spec = build / "blocks.json"
    spec.write_text(json.dumps({"meta": TITLE, "blocks": blocks(md)}, ensure_ascii=False), encoding="utf-8")
    out = REPORT / "report.docx"
    subprocess.run(["node", str(REPORT / "build_docx.js"), str(spec), str(out)], check=True)
    if os.name == "nt":
        update_toc(out)
    print(f"-> {out.relative_to(ROOT).as_posix()}")


if __name__ == "__main__":
    main()

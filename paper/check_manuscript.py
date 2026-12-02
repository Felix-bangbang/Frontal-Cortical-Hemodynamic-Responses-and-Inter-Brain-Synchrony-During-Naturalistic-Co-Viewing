"""Compare the numbers printed in the manuscript and supplement (.docx) with tables/*.csv and text_values.csv
(make_tables.py). Each printed number is compared at its printed precision; for every cell or sentence that
differs, the corrected text is written in the document's own style (same decimals, signs and notation).

    python check_manuscript.py MANUSCRIPT.docx SUPPLEMENT.docx [> fixes.md]
"""
import json
import re
import sys
import zipfile
from pathlib import Path
from xml.etree import ElementTree as ET

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
W = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
NUM = re.compile(r"(?<![\w.])([+\-−]?)(\d{1,3}(?:,\d{3})+|\d*\.\d+|\d+)(?:e([+\-−])(\d+))?")
SUP = str.maketrans("⁻⁰¹²³⁴⁵⁶⁷⁸⁹", "−0123456789")
TIMES10 = re.compile(r"(\d*\.\d+) × 10([⁻⁰¹²³⁴⁵⁶⁷⁸⁹]+)")


def docx_lines(path):
    """Paragraphs as lines; each table as [TABLE], one ' | '-joined line per row, [/TABLE]."""
    body = ET.fromstring(zipfile.ZipFile(path).read("word/document.xml")).find(W + "body")
    out = []
    for el in body:
        if el.tag == W + "p":
            out.append("".join(t.text or "" for t in el.iter(W + "t")))
        elif el.tag == W + "tbl":
            out.append("[TABLE]")
            out += [" | ".join("".join(t.text or "" for t in tc.iter(W + "t")) for tc in tr.iter(W + "tc")) for tr in el.iter(W + "tr")]
            out.append("[/TABLE]")
    return out


def styled(match, v, minus):
    """v printed like the matched token: same decimals, sign style and notation."""
    sign, mant, esign, exp = match.groups()
    if exp is not None:
        d = len(mant.split(".")[1]) if "." in mant else 0
        m, e = f"{abs(v):.{d}e}".split("e")
        e = int(e)
        es = ("−" if esign == "−" else "-") if e < 0 else "+" if esign == "+" else ""
        return ("-" if v < 0 else "") + f"{m}e{es}{abs(e):0{len(exp)}d}"
    if "," in mant:
        return f"{round(v):,}"
    d = len(mant.split(".")[1]) if "." in mant else 0
    s = f"{abs(v):.{d}f}"
    if not mant.startswith("0") and s.startswith("0."):
        s = s[1:]
    if v < 0:
        return (sign if sign in "−-" and sign else minus) + s
    return ("+" if sign == "+" else "") + s


def restyle(text, values):
    """Replace the numbers of text, in order, by values; returns (new text, differs?) or None if counts differ.
    'a.bc × 10⁻ⁿ' is read and written as such."""
    times = [m.group(0) for m in TIMES10.finditer(text)]
    text = TIMES10.sub(lambda m: m.group(1) + "e" + m.group(2).translate(SUP), text)
    res = _restyle(text, values)
    if res is None or not times:
        return res
    back = re.sub(r"(\d*\.\d+)e−(\d+)", lambda m: m.group(1) + " × 10⁻" + m.group(2).translate(str.maketrans("0123456789", "⁰¹²³⁴⁵⁶⁷⁸⁹")), res[0])
    return back, res[1]


def _restyle(text, values):
    ms = list(NUM.finditer(text))
    if len(ms) != len(values):
        return None
    minus = "-" if "-" in text and "−" not in text else "−"
    out, last, diff = [], 0, False
    for m, v in zip(ms, values):
        new = styled(m, v, minus)
        diff |= new != m.group(0)
        out += [text[last:m.start()], new]
        last = m.end()
    return "".join(out) + text[last:], diff


def table_rows(lines, caption):
    i = next(k for k, l in enumerate(lines) if l.startswith(caption))
    j = lines.index("[TABLE]", i)
    k = lines.index("[/TABLE]", j)
    return lines[j + 1].split(" | "), [r.split(" | ") for r in lines[j + 2:k]]


if __name__ == "__main__":
    ms, sup = docx_lines(sys.argv[1]), docx_lines(sys.argv[2])
    layout = json.loads((HERE / "tables/layout.json").read_text())
    print("# Numbers in the manuscript and supplement that differ from the repository\n")
    n_cells = n_fix = 0
    for name, spec in layout.items():
        lines = ms if spec["caption"].startswith("Table ") and not spec["caption"].startswith("Table S") else sup
        header, doc = table_rows(lines, spec["caption"])
        df = pd.read_csv(HERE / "tables" / f"{name}.csv")
        assert len(doc) == len(df), (name, len(doc), len(df))
        fixes = []
        for (i, row), cells in zip(df.iterrows(), doc):
            labels = [str(row[c]) for c in spec["cells"] if isinstance(c, str)]
            for col, (cell, text) in enumerate(zip(spec["cells"], cells)):
                if isinstance(cell, str):
                    continue
                vals = [row[c] if c in row else np.nan for c in cell]
                if all(pd.isna(v) for v in vals):
                    if NUM.search(text):
                        fixes.append((labels, header[col], text, "(no value in the repository)"))
                    continue
                n_cells += 1
                res = restyle(text, [float(v) for v in vals])
                if res is None:
                    fixes.append((labels, header[col], text, f"(printed numbers do not match {cell})"))
                elif res[1]:
                    fixes.append((labels, header[col], text, res[0]))
        if fixes:
            print(f"## {spec['caption'][:-1]}  ({len(fixes)} cell{'s' if len(fixes) > 1 else ''}; source: {spec['source']})\n")
            print("| Row | Column | Printed | Corrected |\n|---|---|---|---|")
            for labels, col, old, new in fixes:
                print(f"| {' / '.join(labels)} | {col} | `{old}` | `{new}` |")
            print()
            n_fix += len(fixes)
    tv = HERE / "tables" / "text_values.csv"
    if tv.exists():
        t = pd.read_csv(tv)
        text_fixes = []
        for (doc_name, snippet), g in t.groupby(["document", "text"], sort=False):
            lines = ms if doc_name == "manuscript" else sup
            hits = [l for l in lines if snippet in l]
            if not hits:
                text_fixes.append((doc_name, snippet, "(text not found)")); continue
            n_cells += 1
            res = restyle(snippet, g.value.astype(float).tolist())
            if res is None:
                text_fixes.append((doc_name, snippet, "(printed numbers do not match)"))
            elif res[1]:
                text_fixes.append((doc_name, snippet, res[0]))
        if text_fixes:
            print(f"## Text ({len(text_fixes)} passages)\n")
            for doc_name, old, new in text_fixes:
                print(f"- {doc_name}:\n  - printed: `{old}`\n  - corrected: `{new}`")
            print()
            n_fix += len(text_fixes)
    print(f"{n_cells} table cells and text passages checked; {n_fix} differ.")

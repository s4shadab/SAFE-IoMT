"""Build Supplementary Material S1 (docx) from paper_rev outputs."""
import json, sys
import pandas as pd
from docx import Document
from docx.shared import Pt, Cm
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml.ns import qn
from docx.oxml import OxmlElement

P = sys.argv[1]; OUT = sys.argv[2]
doc = Document()
st = doc.styles["Normal"]; st.font.name = "Times New Roman"; st.font.size = Pt(10)
from docx.enum.section import WD_ORIENT
for s in doc.sections:
    s.orientation = WD_ORIENT.LANDSCAPE; s.page_width, s.page_height = Cm(29.7), Cm(21.0)
    s.left_margin = s.right_margin = Cm(1.8); s.top_margin = s.bottom_margin = Cm(1.8)

def para(text, bold=False, size=10, align=None, italic=False, space=6):
    p = doc.add_paragraph(); r = p.add_run(text); r.bold = bold; r.italic = italic; r.font.size = Pt(size)
    p.paragraph_format.space_after = Pt(space)
    if align == "c": p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    return p

def border(cell, top=False, bottom=False):
    tcPr = cell._tc.get_or_add_tcPr(); b = OxmlElement("w:tcBorders")
    for side, on in [("top", top), ("bottom", bottom)]:
        e = OxmlElement(f"w:{side}"); e.set(qn("w:val"), "single" if on else "nil"); e.set(qn("w:sz"), "6"); b.append(e)
    tcPr.append(b)

def table(caption, df, note=None, fs=8):
    para(caption, size=10, align="c", space=3)
    t = doc.add_table(rows=1, cols=len(df.columns)); t.alignment = 1
    for i, c in enumerate(df.columns):
        cell = t.rows[0].cells[i]; cell.text = ""; r = cell.paragraphs[0].add_run(str(c)); r.bold = True; r.font.size = Pt(fs)
        border(cell, top=True, bottom=True)
    for k, (_, row) in enumerate(df.iterrows()):
        cells = t.add_row().cells
        for i, v in enumerate(row):
            cells[i].text = ""; r = cells[i].paragraphs[0].add_run("—" if str(v) in ("nan", "") else str(v)); r.font.size = Pt(fs)
            if k == len(df) - 1: border(cells[i], bottom=True)
    if note: para(note, size=8, italic=True, space=10)
    else: para("", space=6)

para("Supplementary Material S1", bold=True, size=14, align="c")
para("SAFE-IoMT: Protocol-Stratified Conformal Calibration for Zero-Day Intrusion Detection in Medical IoT Networks", size=11, align="c", space=14)
para("All values come from the deduplicated revision run (six folds × five seeds on CICIoMT2024; four folds × three seeds on IoMT-TrafficData). "
     "Code and per-run result files are in the accompanying repository.", size=9, space=10)
for spec in json.load(open(f"{P}/supp_spec.json")):
    df = pd.read_csv(f"{P}/{spec['file']}")
    if spec.get("cols"): df = df[spec["cols"]]
    if spec.get("rename"): df = df.rename(columns=spec["rename"])
    if spec.get("query"): df = df.query(spec["query"])
    table(spec["caption"], df, spec.get("note"), spec.get("fs", 8))
    if spec.get("figure"):
        doc.add_picture(f"{P}/{spec['figure']}", width=Cm(16)); para(spec["figcaption"], size=10, align="c")
doc.save(OUT)

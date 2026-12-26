"""Build report/TrainMesh_Final_Report.docx (run with the system python that has python-docx)."""
import json
from pathlib import Path

from docx import Document
from docx.enum.section import WD_ORIENT
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK, WD_COLOR_INDEX
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "benchmarks" / "results"
FIG = ROOT / "report" / "figures"
OUT = ROOT / "report" / "TrainMesh_Final_Report.docx"

URL_PYPI = "https://pypi.org/project/trainmesh/"
N_TESTS = 284  # from `pytest --collect-only -q`

# ------------------------------------------------------------------ data
def load(name):
    return json.loads((RES / f"{name}.json").read_text(encoding="utf-8"))

cnn = load("cnn-1g")["runs"]
mlp = load("mlp-100")["runs"]
st_lb = load("straggler-lb")["runs"][0]
st_no = load("straggler-nolb")["runs"][0]
acc = load("cnn-acc")["runs"]


def run_end_time(row):
    p = ROOT / row["run_dir"].replace("\\", "/") / "metrics.jsonl"
    for line in p.read_text(encoding="utf-8").splitlines():
        d = json.loads(line)
        if d.get("event") == "run_end":
            return d["total_time_s"]
    raise RuntimeError(f"no run_end in {p}")


def async_pushes(n):
    row = next(r for r in cnn if r["strategy"] == "ps-async" and r["workers"] == n)
    p = ROOT / row["run_dir"].replace("\\", "/") / "metrics.jsonl"
    for line in p.read_text(encoding="utf-8").splitlines():
        d = json.loads(line)
        if d.get("event") == "run_end":
            return d["pushes_applied"], d["pushes_dropped"]
    raise RuntimeError(p)


def lb_events():
    p = ROOT / st_lb["run_dir"].replace("\\", "/") / "metrics.jsonl"
    rows = [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines()]
    return sorted((d for d in rows if d.get("event") == "load_balance"), key=lambda d: d["worker_id"])


def scaling_rows(runs):
    """Rows: strategy, N, step, speedup, eff, comm_frac, karp-flatt."""
    base = {r["strategy"]: r["step_ms_median"] for r in runs if r["workers"] == 1}
    rows = []
    for strat in ("ring", "ps", "ps-async"):
        for r in sorted((x for x in runs if x["strategy"] == strat), key=lambda x: x["workers"]):
            n = r["workers"]
            if strat not in base:
                continue
            s = base[strat] / r["step_ms_median"]
            kf = (1 / s - 1 / n) / (1 - 1 / n) if n > 1 else None
            rows.append(dict(strat=strat, n=n, step=r["step_ms_median"], comp=r["compute_ms_median"],
                             comm=r["comm_ms_median"], s=s, e=s / n, cf=r["comm_fraction"], kf=kf,
                             final_loss=r["final_loss"], loss=r["final_loss"], acc=r["accuracy"]))
    return rows


cnn_rows = scaling_rows(cnn)
mlp_rows = scaling_rows(mlp)
SN = {"ring": "Ring all-reduce", "ps": "Parameter server (sync)", "ps-async": "Parameter server (async)"}


def get(rows, strat, n):
    return next(r for r in rows if r["strat"] == strat and r["n"] == n)


kfs = [r["kf"] for r in cnn_rows if r["kf"] is not None]
KF_LO, KF_HI = min(kfs), max(kfs)
t1 = run_end_time(acc[0]); t4 = run_end_time(acc[1])
acc1 = [a for a in acc if a["workers"] == 1][0]["accuracy"]
acc4 = [a for a in acc if a["workers"] == 4][0]["accuracy"]
ST_X = st_no["step_ms_median"] / st_lb["step_ms_median"]
RING4 = get(cnn_rows, "ring", 4)["s"]
PS4 = get(cnn_rows, "ps", 4)["s"]
ASYNC4 = get(cnn_rows, "ps-async", 4)["s"]
MLP_RING4 = get(mlp_rows, "ring", 4)
MLP_PS4 = get(mlp_rows, "ps", 4)
MLP_RATIO = MLP_PS4["step"] / MLP_RING4["step"]
sync_losses = sorted({round(r["final_loss"], 7) for r in cnn_rows if r["strat"] in ("ring", "ps")})
print("sync final losses (7 dp):", sync_losses)
print(f"KF range {KF_LO:.3f}-{KF_HI:.3f}  ring4 {RING4:.2f} ps4 {PS4:.2f} async4 {ASYNC4:.2f}  "
      f"straggler {ST_X:.2f}  acc {acc1}/{acc4} t {t1:.1f}/{t4:.1f} ({t1/t4:.2f}x)  mlp ratio {MLP_RATIO:.2f}")

# ------------------------------------------------------------------ document helpers
doc = Document()
sec = doc.sections[0]
sec.page_width, sec.page_height = Inches(8.27), Inches(11.69)
for side in ("left_margin", "right_margin", "top_margin", "bottom_margin"):
    setattr(sec, side, Inches(1))

BODY_FONT = "Calibri"


def set_font(style, name, size, bold=None, color=None, italic=None):
    style.font.name = name
    style.font.size = Pt(size)
    rpr = style.element.get_or_add_rPr()
    rf = rpr.find(qn("w:rFonts"))
    if rf is None:
        rf = OxmlElement("w:rFonts"); rpr.append(rf)
    for a in ("w:ascii", "w:hAnsi", "w:eastAsia", "w:cs"):
        rf.set(qn(a), name)
    for a in ("w:asciiTheme", "w:hAnsiTheme", "w:eastAsiaTheme", "w:cstheme"):
        if rf.get(qn(a)) is not None:
            del rf.attrib[qn(a)]
    if bold is not None:
        style.font.bold = bold
    if italic is not None:
        style.font.italic = italic
    if color is not None:
        style.font.color.rgb = RGBColor.from_string(color)


st = doc.styles
set_font(st["Normal"], BODY_FONT, 10.5)
st["Normal"].paragraph_format.space_after = Pt(4)
st["Normal"].paragraph_format.line_spacing = 1.0
for name, size, before, after in (("Heading 1", 17, 14, 6), ("Heading 2", 13, 8, 3), ("Heading 3", 11.5, 6, 2)):
    set_font(st[name], BODY_FONT, size, bold=True, color="1F3864")
    st[name].paragraph_format.space_before = Pt(before)
    st[name].paragraph_format.space_after = Pt(after)
    st[name].paragraph_format.keep_with_next = True
set_font(st["Caption"], BODY_FONT, 10, bold=True, color="333333", italic=False)
st["Caption"].paragraph_format.space_after = Pt(8)
st["Caption"].paragraph_format.keep_with_next = False
for ls in ("List Bullet", "List Number"):
    set_font(st[ls], BODY_FONT, 10.5)
    st[ls].paragraph_format.space_after = Pt(2)


def P(text="", bold=False, italic=False, align=None, size=None, style=None, after=None):
    p = doc.add_paragraph(style=style)
    _runs(p, text, bold, italic, size)
    if align:
        p.alignment = align
    if after is not None:
        p.paragraph_format.space_after = Pt(after)
    return p


def _runs(p, text, bold=False, italic=False, size=None):
    """Supports **bold** inline markup."""
    parts = text.split("**")
    for i, part in enumerate(parts):
        if not part:
            continue
        r = p.add_run(part)
        r.bold = bold or (i % 2 == 1)
        r.italic = italic
        if size:
            r.font.size = Pt(size)


def J(text):
    p = P(text)
    p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    return p


def B(items, style="List Bullet"):
    for t in items:
        p = doc.add_paragraph(style=style)
        _runs(p, t)


def N(items, num=None):
    """Numbered list that restarts at 1; pass the returned id as num to continue it."""
    if num is None:
        numbering = doc.part.numbering_part.element
        style_num = doc.styles["List Number"].element.pPr.numPr.numId.val
        new = numbering.add_num(numbering.num_having_numId(style_num).abstractNumId.val)
        new.add_lvlOverride(ilvl=0).add_startOverride(1)
        num = new.numId
    for t in items:
        p = doc.add_paragraph(style="List Number")
        numpr = p._p.get_or_add_pPr().get_or_add_numPr()
        numpr.get_or_add_ilvl().val = 0
        numpr.get_or_add_numId().val = num
        _runs(p, t)
    return num


def H(text, level=1, page_break=False):
    if page_break:
        doc.add_page_break()
    return doc.add_heading(text, level=level)


def highlight(text):
    p = doc.add_paragraph()
    r = p.add_run(text)
    r.bold = True
    r.font.highlight_color = WD_COLOR_INDEX.YELLOW
    return p


def code(text):
    for line in text.strip("\n").split("\n"):
        p = doc.add_paragraph()
        p.paragraph_format.space_after = Pt(0)
        p.paragraph_format.left_indent = Inches(0.3)
        r = p.add_run(line if line else " ")
        r.font.name = "Consolas"
        r.font.size = Pt(9)
        r._element.rPr.rFonts.set(qn("w:eastAsia"), "Consolas")
    doc.add_paragraph().paragraph_format.space_after = Pt(2)


def shade(cell, color):
    tcPr = cell._element.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear"); shd.set(qn("w:color"), "auto"); shd.set(qn("w:fill"), color)
    tcPr.append(shd)


FIG_SCALE = 0.6
REFS = {}
FIGN = [0]
TABN = [0]


def K(key, text):
    PENDING_KEY[0] = key
    return text


PENDING_KEY = [None]


def caption_fig(text):
    FIGN[0] += 1
    p = doc.add_paragraph(style="Caption")
    p.add_run(f"Figure {FIGN[0]}: {text}")
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    return FIGN[0]


def figure(path, caption, width=5.9, key=None):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.keep_with_next = True
    p.paragraph_format.space_after = Pt(2)
    p.add_run().add_picture(str(path), width=Inches(width * FIG_SCALE))
    n = caption_fig(caption)
    if key: REFS["F:" + key] = n
    return n


def table(headers, rows, caption, widths=None, size=9.5, align_num=True, bold_first=False, key=None):
    if PENDING_KEY[0]:
        key = PENDING_KEY[0]; PENDING_KEY[0] = None
    if key: REFS["T:" + key] = TABN[0] + 1
    TABN[0] += 1
    cp = doc.add_paragraph(style="Caption")
    cp.add_run(f"Table {TABN[0]}: {caption}")
    cp.paragraph_format.keep_with_next = True
    cp.alignment = WD_ALIGN_PARAGRAPH.CENTER
    t = doc.add_table(rows=1, cols=len(headers))
    t.style = "Table Grid"
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    for i, h in enumerate(headers):
        c = t.rows[0].cells[i]
        c.text = ""
        r = c.paragraphs[0].add_run(h)
        r.bold = True; r.font.size = Pt(size); r.font.color.rgb = RGBColor(255, 255, 255)
        shade(c, "1F3864")
    # repeat header row
    trPr = t.rows[0]._tr.get_or_add_trPr()
    th = OxmlElement("w:tblHeader"); th.set(qn("w:val"), "true"); trPr.append(th)
    for ri, row in enumerate(rows):
        cells = t.add_row().cells
        for i, v in enumerate(row):
            cells[i].text = ""
            para = cells[i].paragraphs[0]
            para.paragraph_format.space_after = Pt(0)
            _runs(para, str(v), bold=(bold_first and i == 0), size=size)
            if align_num and i > 0 and _isnum(str(v)):
                para.alignment = WD_ALIGN_PARAGRAPH.CENTER
            if ri % 2 == 1:
                shade(cells[i], "EEF3F9")
    for row in t.rows:
        trPr = row._tr.get_or_add_trPr()
        cs = OxmlElement("w:cantSplit"); cs.set(qn("w:val"), "true"); trPr.append(cs)
        for c in row.cells:
            for para in c.paragraphs:
                para.paragraph_format.space_after = Pt(1)
                for r in para.runs:
                    r.font.size = Pt(size)
    if widths:
        t.autofit = False
        for row in t.rows:
            for i, w in enumerate(widths):
                row.cells[i].width = Inches(w)
    doc.add_paragraph().paragraph_format.space_after = Pt(2)
    return TABN[0]


def _isnum(s):
    s = s.replace("%", "").replace("×", "").replace(",", "").replace("–", "").replace("—", "").strip()
    try:
        float(s)
        return True
    except ValueError:
        return s in ("-", "")


def field(paragraph, instr):
    r = paragraph.add_run()
    for kind, txt in (("begin", None), (None, instr), ("separate", None), (None, "Right-click and choose Update Field."), ("end", None)):
        if kind:
            fc = OxmlElement("w:fldChar"); fc.set(qn("w:fldCharType"), kind)
            if kind == "begin":
                fc.set(qn("w:dirty"), "true")
            r._r.append(fc)
        elif txt == instr:
            it = OxmlElement("w:instrText"); it.set(qn("xml:space"), "preserve"); it.text = instr
            r._r.append(it)
        else:
            t = OxmlElement("w:t"); t.text = txt; r._r.append(t)
    return r


# footer page numbers
sec.different_first_page_header_footer = True
fp = sec.footer.paragraphs[0]
fp.alignment = WD_ALIGN_PARAGRAPH.CENTER
fr = fp.add_run("TrainMesh Final Report  |  Page ")
fr.font.size = Pt(9)
pr = fp.add_run()
for kind in ("begin", "instr", "separate", "text", "end"):
    if kind == "instr":
        e = OxmlElement("w:instrText"); e.set(qn("xml:space"), "preserve"); e.text = "PAGE"
    elif kind == "text":
        e = OxmlElement("w:t"); e.text = "1"
    else:
        e = OxmlElement("w:fldChar"); e.set(qn("w:fldCharType"), kind)
    pr._r.append(e)
pr.font.size = Pt(9)

# update fields on open
for z in doc.settings.element.findall(qn("w:zoom")):
    if z.get(qn("w:percent")) is None:
        z.set(qn("w:percent"), "100")

# ------------------------------------------------------------------ title page
for _ in range(3):
    P("")
P("Sindh Madressatul Islam University (SMIU)", bold=True, size=16, align=WD_ALIGN_PARAGRAPH.CENTER)
P("BS Data Science, Section BSDS-6-A", size=12, align=WD_ALIGN_PARAGRAPH.CENTER, after=24)
P("TrainMesh: A Python Library for Distributed Machine Learning Training", bold=True, size=26,
  align=WD_ALIGN_PARAGRAPH.CENTER, after=12)
P("Final Project Report", size=18, align=WD_ALIGN_PARAGRAPH.CENTER, after=24)
P("Course: Parallel and Distributed Computing", size=13, align=WD_ALIGN_PARAGRAPH.CENTER, after=2)
P("Instructor: Amjad Ali", size=13, align=WD_ALIGN_PARAGRAPH.CENTER, after=24)
tt = doc.add_table(rows=1, cols=3)
tt.style = "Table Grid"
tt.alignment = WD_TABLE_ALIGNMENT.CENTER
for i, h in enumerate(("No.", "Team member", "Roll number")):
    c = tt.rows[0].cells[i]; c.text = ""
    r = c.paragraphs[0].add_run(h); r.bold = True; r.font.color.rgb = RGBColor(255, 255, 255)
    shade(c, "1F3864")
team = [("Muhammad Sufiyan Baig", "BDA-24S-001"), ("Muhammad Ehsan", "BDA-24S-028"),
        ("Sumair Uddin Siddiqui", "BDA-24S-017"), ("Abdul Moez", "BDA-24S-031")]
for i, (n, rno) in enumerate(team, 1):
    cells = tt.add_row().cells
    for c, v in zip(cells, (str(i), n, rno)):
        c.text = v
for row in tt.rows:
    for i, w in enumerate((0.6, 3.2, 1.8)):
        row.cells[i].width = Inches(w)
P("")
P("December 2026", size=13, align=WD_ALIGN_PARAGRAPH.CENTER)

# ------------------------------------------------------------------ TOC
doc.add_page_break()
p = P("Table of Contents", bold=True, size=18)
p.runs[0].font.color.rgb = RGBColor.from_string("1F3864")
field(doc.add_paragraph(), 'TOC \\o "1-3" \\h \\z \\u')
P("")

# ------------------------------------------------------------------ Abstract
H("Abstract", 1, page_break=True)
J(f"Training a neural network on a single computer is slow, while the other computers in a laboratory or "
  f"office sit idle. Existing distributed-training frameworks remove this limit but require manual rank "
  f"assignment, environment variables and cluster set-up. TrainMesh is a Python library that trains an "
  f"ordinary PyTorch model on several computers connected by a local network: one machine runs the "
  f"coordinator, and every other machine runs one command. The library implements, from scratch over "
  f"asyncio TCP, synchronous ring all-reduce, a synchronous parameter server and an asynchronous parameter "
  f"server with bounded staleness. It adds mutual HMAC authentication, speed-proportional load balancing, "
  f"periodic checkpoints and automatic restart after a worker failure.")
J(f"All measurements were taken on an emulated cluster on a single laptop, with per-node egress bandwidth "
  f"throttled in software. On a CIFAR-10 convolutional network at an emulated 1 Gbps, ring all-reduce "
  f"reached a {RING4:.2f}× speedup with four workers. Training for five epochs reached the same test "
  f"accuracy with one and four workers ({acc1*100:.1f}% and {acc4*100:.1f}%) in {t1/t4:.1f}× less time. "
  f"At an emulated 100 Mbps, a small MNIST network is communication-bound and does not speed up; there the "
  f"parameter server becomes the bottleneck and ring all-reduce is {MLP_RATIO:.1f}× faster at four "
  f"workers. Load balancing improved the step time by {ST_X:.1f}× when one of three workers was given an extra "
  f"delay of 3× its compute time (about 4× slower), and a killed worker was handled by an automatic restart from the latest checkpoint. "
  f"The project includes a suite of {N_TESTS} automated tests (unit and multi-process integration). Results come from an emulation on one machine; a run on a real "
  f"multi-machine network has not yet been performed. The library is published on PyPI (version 0.1.0, {URL_PYPI}) and installs with pip install trainmesh.")

# ------------------------------------------------------------------ 1 Introduction
H("1  Introduction", 1)
H("1.1  Problem statement", 2)
J("Deep-learning training is computationally expensive. A typical university laboratory or small office "
  "contains many ordinary computers that are idle most of the time, yet using them together for a single "
  "training job is difficult. Mature frameworks such as PyTorch Distributed [5] and Horovod [4] assume that "
  "the user assigns a rank to every process, provides a per-node launch configuration (rank, world size, rendezvous address), and "
  "starts each process by hand. For a student or a small team this set-up burden is often larger than the "
  "benefit. Moreover, such frameworks hide the distributed algorithms behind a library call, which hides the "
  "very concepts a Parallel and Distributed Computing course aims to teach.")
H("1.2  Objectives", 2)
B(["**G1.** Train a PyTorch model on one to four machines with no manual ranks, environment variables or IP juggling.",
   "**G2.** Implement data parallelism with a parameter server (synchronous and asynchronous) and ring all-reduce, without using torch.distributed.",
   "**G3.** Produce the same result as single-machine training when synchronous.",
   "**G4.** Handle slow workers (load balancing) and worker failures (automatic restart from a checkpoint).",
   "**G5.** Measure speedup, efficiency and communication overhead honestly, including the cases where distribution does not help.",
   "**G6.** Ship an installable package with documentation and examples."])
J(f"The package is published on the Python Package Index as trainmesh 0.1.0 ({URL_PYPI}); it installs with pip install trainmesh (Appendix A).")
H("1.3  Scope", 2)
J("TrainMesh targets a trusted local network and CPU training of PyTorch models. The following are explicit "
  "non-goals: coordinator fault tolerance, in-place recovery without restarting the job, model parallelism, "
  "frameworks other than PyTorch, GPU-specific transports and operation over untrusted networks (there is no TLS). "
  "Five features planned in the proposal were dropped during scoping and are listed as future work: a live "
  "terminal dashboard, fp16 gradient compression, top-k compression, dynamic re-balancing and late joining "
  "of workers (Chapter 8). Table [[T:scope]] defines the feature identifiers (S1–S6, C1–C3) used in this report.")
table(["ID", "Feature", "Status"],
      [["S1-lite", "Fault tolerance: automatic restart from the latest checkpoint with one fewer worker", "Done"],
       ["S2", "Load balancing from a startup speed profile", "Done"],
       ["S3", "Live terminal dashboard", "Dropped (future work)"],
       ["S4", "fp16 gradient compression", "Dropped (future work)"],
       ["S5", "Asynchronous parameter server with a staleness bound", "Done"],
       ["S6-lite", "Network emulation (per-node bandwidth and latency) for one-machine benchmarks", "Done"],
       ["C1", "Top-k gradient compression", "Dropped (future work)"],
       ["C2", "Dynamic re-balancing during a run", "Dropped (future work)"],
       ["C3", "Late joining of workers", "Dropped (future work)"]],
      K("scope", "Scope identifiers used in this report (S = Should tier, C = Could tier of the project plan)."),
      widths=[0.9, 4.2, 1.4], size=9, align_num=False)
H("1.4  Contributions", 2)
B(["A library with three synchronization strategies (ring all-reduce, synchronous parameter server, asynchronous parameter server with a staleness bound) implemented over a custom asyncio TCP protocol.",
   "A fixed-global-batch design with exact gradient averaging, which makes synchronous results independent of the number of workers and of uneven batch splits.",
   "Speed-proportional load balancing and automatic restart from checkpoints with fewer workers.",
   "An emulated-cluster benchmark method (fixed threads per worker and per-node bandwidth throttling) that exposes the parameter-server bottleneck on one machine.",
   f"A test suite of {N_TESTS} tests, including numerical equivalence tests, and a set of benchmark results with an honest account of limitations."])
H("1.5  Development process", 2)
highlight("[TEAM DECISION: describe the development process and any AI-tool assistance according to the course's "
          "academic-integrity policy]")
H("1.6  Report organisation", 2)
J("Chapter 2 gives background and related work. Chapter 3 describes the system design, including the "
  "technology choices and the alternatives that were rejected, and Chapter 4 describes the implementation "
  "process by process.Chapter 5 maps the course's parallel and distributed computing concepts to the code. "
  "Chapters 6 and 7 present the evaluation method and results. Chapter 8 records the problems found and the "
  "limitations, and Chapter 9 concludes. The appendices contain a user guide, the protocol message table, a "
  "test summary and a placeholder for team contributions.")

# ------------------------------------------------------------------ 2 Background
H("2  Background and Related Work", 1)
H("2.1  Data parallelism", 2)
J("In data-parallel training every machine keeps a full replica of the model. The global batch of training "
  "samples is divided among the machines, each machine computes the gradient of the loss on its part, and the "
  "gradients are combined so that every replica applies the same update. The method is simple and scales "
  "well while the time to combine gradients stays small compared with the time to compute them. This "
  "trade-off between computation and communication determines everything that follows in this report. "
  "Large-batch training can also change the optimisation behaviour and may need learning-rate adjustment [9]; "
  "TrainMesh avoids this by keeping the global batch fixed when workers are added.")
H("2.2  The parameter server", 2)
J("The parameter-server architecture [1], [2] stores the model on one or more server nodes. Workers push "
  "gradients to the server, which updates the parameters and returns them. The design is easy to reason about, "
  "supports asynchronous updates, and allows fault handling at the server. Its weakness is that the server's "
  "network link carries the traffic of every worker: with N workers and a gradient of size L bytes, the server "
  "receives N·L bytes and sends N·L bytes per step, so its link becomes the bottleneck as N grows.")
H("2.3  Ring all-reduce", 2)
J("Ring all-reduce [3] arranges the workers in a logical ring. The gradient is cut into N chunks; in "
  "N−1 reduce-scatter steps each worker ends up with the complete sum of one chunk, and in N−1 "
  "all-gather steps the summed chunks are circulated to everyone. Every worker sends and receives "
  "2(N−1)/N·L bytes per step, which approaches 2L and is almost independent of N. Patarasuk and Yuan "
  "show that this is bandwidth-optimal for clusters of workstations [3]. The approach was popularised for deep "
  "learning by Horovod [4] and is also used in PyTorch's DistributedDataParallel [5]. Figure [[F:traffic]] contrasts the "
  "two traffic patterns.")
figure(FIG / "diagrams" / "ps_vs_ring_traffic.png", "Per-node traffic per step, parameter server (N·L) against a ring node (2(N−1)/N·L), with L normalised to 1.", 4.8, key="traffic")
H("2.3.1  Related systems", 3)
J("PyTorch Distributed [5] provides DistributedDataParallel with bucketed all-reduce overlapped with the "
  "backward pass. Horovod [4] wraps several frameworks around ring all-reduce. Ray [6] is a general "
  "distributed execution framework, on which training libraries can be built. TrainMesh differs in purpose: "
  "it is a small, readable library whose goal is to hide cluster set-up and to implement the algorithms "
  "visibly. It does not compete with these systems in performance and does not claim to.")
H("2.4  Synchronous and asynchronous training", 2)
J("Synchronous training waits for every worker at each step, so each update is equivalent to a large-batch "
  "step but the step time is set by the slowest worker. Asynchronous training lets workers update the "
  "parameters without waiting, as in Hogwild! [7], which removes the wait but introduces stale gradients: a "
  "gradient computed on old parameters is applied to newer ones. The stale synchronous parallel model [8] "
  "bounds the allowed staleness to keep convergence guarantees. TrainMesh's asynchronous mode borrows the idea of a staleness bound (max_staleness, default 4), but "
  "differently: SSP makes fast workers wait, whereas TrainMesh never blocks a worker and instead drops "
  "pushes that exceed the bound.")
H("2.5  Gradient compression", 2)
J("Because communication often limits scaling, gradient compression methods such as Deep Gradient "
  "Compression [10] reduce the volume that is sent. TrainMesh reserves the corresponding options "
  "(compression=\"fp16\" and \"topk\") but does not implement them; they raise NotImplementedError.")
H("2.6  Performance metrics", 2)
J("Speedup is S(N) = T(1)/T(N), where T(N) is the time per step with N workers, and efficiency is S(N)/N. "
  "Amdahl's law [11] bounds the achievable speedup by the serial fraction of the work. The Karp–Flatt "
  "metric [12], e = (1/S − 1/N)/(1 − 1/N), measures the serial fraction experimentally. If e stays "
  "constant as N grows, the loss of speedup is due to a fixed serial cost; if e grows with N, parallel "
  "overhead such as communication is increasing. Chapter 7 uses all three.")

# ------------------------------------------------------------------ 3 System design
H("3  System Design", 1)
H("3.1  Architecture", 2)
J("A TrainMesh job has one coordinator and one or more workers. The coordinator runs the user's training "
  "script and calls Trainer.fit(); it contains the worker registry with heartbeat monitoring, the planner "
  "(which decides the per-worker batch sizes, data offsets and ring neighbours), the parameter server, the "
  "checkpoint store and the metrics log. Every other machine runs the command trainmesh join "
  "<ip>:29500. Figure [[F:arch]] shows the structure.")
figure(FIG / "diagrams" / "architecture.png",
       "TrainMesh architecture: a coordinator, three workers, the control plane and the ring data plane.", 5.9, key="arch")
H("3.2  Two planes", 2)
B(["**Control plane.** One persistent TCP connection per worker to the coordinator (port 29500). It carries the handshake, the job specification, plans, heartbeats, metrics, checkpoints and, in parameter-server mode, the gradients and parameters.",
   "**Data plane (ring mode only).** Each worker connects to its right-hand neighbour (port 29501). Gradients travel directly between workers and never pass through the coordinator, so the coordinator is not a bandwidth bottleneck in ring mode."])
H("3.3  Process and thread model", 2)
J("The coordinator is a single asyncio event loop. All CPU-heavy work (optimizer construction and steps, "
  "torch.save, job pickling) runs in run_in_executor so that heartbeat handling is never starved; a blocked "
  "loop would make the monitor declare healthy workers dead (design decision D19). On a worker, the main "
  "thread runs the training loop, while a background thread (AsyncRunner) runs an asyncio loop for the control "
  "connection, the heartbeats and the ring I/O. Figure [[F:threads]] shows both processes.")
figure(FIG / "diagrams" / "thread_model.png",
       "Process and thread model: the coordinator's event loop and executor, and a worker's training and I/O threads.",
       9.5, key="threads")
J("**Why the coordinator uses one event loop.** Its work is mostly waiting: for frames from several sockets, "
  "for heartbeat deadlines and for timeouts. One asyncio loop handles all of these on a single thread, so the "
  "registry of workers and the parameter-server counters need no thread locks. The price is that any blocking "
  "call stops everything on the loop, including heartbeat processing, and healthy workers are then declared "
  "dead. This happened during the build: the first torch.optim call lazily imports torch._dynamo, which "
  "measured 2\u20134 s (D19). For this reason job pickling, optimizer construction and steps, state "
  "serialisation and torch.save run in executor threads through run_in_executor. As a second guard, the "
  "heartbeat monitor skips a check if its own loop was delayed by more than dead_after, so that queued "
  "heartbeats are read first.")
J("**Why the worker uses two threads.** A forward and backward pass is ordinary blocking PyTorch code and can "
  "take a long time. If the same thread also had to send heartbeats, a slow step would look like a dead "
  "machine. The training loop therefore stays on the main thread as simple sequential code, and all network "
  "I/O runs on a second thread with its own event loop (AsyncRunner). The training thread hands a coroutine "
  "to that loop and waits for the result, while heartbeats continue independently. Running one process per "
  "connection (multiprocessing) or one thread per connection was not chosen: both need more locking or "
  "inter-process transfer of the model for no gain at this scale.")
H("3.4  Job lifecycle and training flow", 2)
J("A job passes through the following stages. Figure [[F:seq]] shows the messages between one worker, the "
  "coordinator and, in ring mode, the worker's right-hand neighbour.")
N(["**Start and join.** fit() starts the coordinator, which listens on port 29500. Each worker first opens its ring data port and then runs trainmesh join <ip>:29500, which opens one TCP connection to the coordinator.",
   "**Authenticate.** Worker and coordinator prove to each other that they know the token (HELLO, CHALLENGE, AUTH, WELCOME; Section 3.7). The worker starts sending a heartbeat every second.",
   "**Ship the job.** Once min_workers workers have registered, registration closes and the coordinator sends JOB_SPEC: model, dataset factory, loss, optimizer factory and settings, serialised with cloudpickle.",
   "**Report readiness.** Each worker builds its dataset locally, profiles its own speed and sends READY with the dataset length and the throughput.",
   "**Plan.** The coordinator checks that all dataset lengths agree, computes ranks, the batch split b_i, offsets and ring peers, sends PLAN to each worker and then PARAMS (kind init) with the same initial weights for everyone. In ring mode the workers now open their ring links (PEER_HELLO).",
   "**Train.** Each step runs in ring, synchronous PS or asynchronous PS mode (Sections 4.3 and 4.4). Every worker reports METRICS after each step.",
   "**Checkpoint.** Rank 0 sends CKPT_STATE on a schedule that both sides compute identically; the coordinator saves it atomically and keeps the last two.",
   "**Finish.** The coordinator broadcasts DONE, and fit() returns the trained model on the CPU."])
figure(FIG / "diagrams" / "job_sequence.png",
       "Message sequence of one job (ring mode; the dotted messages replace the ring exchange in parameter-server mode).",
       9.3, key="seq")
J("**Why this order matters.** Authentication comes first because the job specification is executable code and "
  "must not be unpickled from an unverified sender. The dataset-length check comes before planning because "
  "every worker computes sample indices from the same permutation; different lengths would give different "
  "permutations, so the job is rejected before any step runs. Identical initial weights are required because "
  "the workers afterwards apply identical updates, and replicas that start different would stay different. "
  "Ring links are opened only after the plan, since the plan is what tells each worker who its neighbours are.")
H("3.5  Key design decisions", 2)
J("Table [[T:dd]] summarises the 21 design decisions (D1–D21) in plain language. Several of them were "
  "added during the build in response to defects (Chapter 8).")
dd = [
 ("D1", "Custom asyncio TCP with length-prefixed frames instead of gRPC", "Gradients exceed gRPC's 4 MB default limit; a hand-written protocol shows message passing explicitly."),
 ("D2", "No pickle on the hot path; gradients and parameters are one contiguous fp32 byte buffer", "One message per step, no pickle cost or code-execution risk; lengths are counted in bytes."),
 ("D3", "Job specification shipped once with cloudpickle, only after mutual authentication", "Workers only run join, so code must come from the coordinator; unpickling runs code."),
 ("D4", "Data stays local; only indices travel; dataset lengths are checked", "Streaming samples would saturate the network."),
 ("D5", "Fixed global batch G, sharded per step from a seeded permutation", "All workers run the same number of steps, so none runs out of data and blocks the all-reduce; restarts with fewer workers keep the same mathematics."),
 ("D6", "Exact gradient averaging: local mean gradient scaled by b_i/G, then summed", "Equals the single-machine gradient over G samples; a plain average is biased when the b_i differ."),
 ("D7", "Replica consistency: weights broadcast at the start, all-gather copies chunks verbatim", "Replicas stay bit-identical; BatchNorm buffers come from rank 0."),
 ("D8", "Generation numbers kept in the protocol; recovery by restart, not in-place re-plan", "Reuses tested code paths; in-place recovery is future work."),
 ("D9", "Coordinator is a single point of failure (accepted); resume with fit(resume=...)", "Coordinator failover needs consensus, which is out of scope."),
 ("D10", "Compression not implemented; fp16 and top-k raise NotImplementedError", "Dropped in the scope decision."),
 ("D11", "Mutual HMAC-SHA256 authentication with domain separation", "A worker unpickles the coordinator's job, so a fake coordinator would mean remote code execution; a 64 KiB cap limits pre-auth allocation."),
 ("D12", "CPU first; workers select the device with join --device", "Laboratory machines are assumed to have no GPU."),
 ("D13", "Auto-restart (S1-lite): fit(max_restarts=K) restarts from the latest checkpoint with one fewer worker, only if training had started", "Fixed G makes the restart mathematically equivalent; startup failures are deterministic and retrying would shrink the cluster for nothing."),
 ("D14", "Load balancing: each worker profiles itself; b_i proportional to measured throughput", "Slow machines get smaller batches so nobody waits at the barrier; mathematics stays exact because of D6."),
 ("D15", "Async PS: push local-mean gradients, apply each under a lock, drop pushes beyond max_staleness; wait for DONE up to job_timeout", "No barrier, bounded staleness, and a fast worker must not time out while a straggler finishes."),
 ("D16", "Checkpoint schedule: every checkpoint_every steps, each epoch end and the final step, computed identically on both sides", "A mismatch would deadlock PS mode waiting for a checkpoint that never comes."),
 ("D17", "Straggler simulation: delay = factor x median of recent compute times; first step not delayed", "A delay proportional to a single noisy step produced spikes beyond the step timeout."),
 ("D18", "Loopback and LAN workers cannot be mixed in one job", "A loopback address advertised to remote ring peers fails with a confusing timeout."),
 ("D19", "No blocking work on the coordinator's event loop", "A lazy torch import measured 2–4 s and tripped heartbeat liveness."),
 ("D20", "Sim-mode guards: fit() refuses to run in a spawned child; a watcher fails fast if a worker dies", "Without a __main__ guard on Windows each child re-ran fit() and the parent hung."),
 ("D21", "Emulated cluster: fixed threads per worker, per-node egress bandwidth and latency throttling, 1 ms Windows timer", "A fair 1-worker baseline and a visible PS bottleneck on one machine; ingress is not modelled."),
]
table(["ID", "Decision", "Reason"], [list(r) for r in dd], K("dd", "Design decisions D1–D21."), widths=[0.45, 3.0, 3.0], size=8.5, align_num=False)
H("3.6  Wire protocol", 2)
J("Messages use a hand-written binary frame in network (big-endian) byte order: a two-byte magic \"TM\", one "
  "byte of version, one byte of message type, a four-byte header length, an eight-byte payload length, a JSON "
  "header and a raw payload. Table [[T:frame]] lists the frame layout; the message types are in Appendix B.")
table(["Field", "Size", "Content"],
      [["magic", "2 bytes", "\"TM\""], ["version", "1 byte", "protocol version"], ["type", "1 byte", "message type (Appendix B)"],
       ["header_len", "4 bytes", "length of the JSON header"], ["payload_len", "8 bytes", "length of the payload in bytes"],
       ["header", "header_len", "JSON metadata"], ["payload", "payload_len", "raw bytes (e.g. fp32 gradient)"]],
      K("frame", "Frame layout of the wire protocol."), widths=[1.4, 1.2, 3.8], align_num=False)
J("**Why length-prefixed frames.** TCP delivers a stream of bytes with no message boundaries: one send may "
  "arrive in several pieces, and two sends may arrive joined together. Because the fixed 16-byte prefix states "
  "both lengths, the receiver reads exactly header_len and then payload_len bytes and knows where the next "
  "frame starts. The magic bytes, the version and the size limits let it reject a wrong or oversized stream "
  "early. Payloads are read in 1 MiB chunks, and each chunk also counts as a sign of life for that worker.")
J("**Why a JSON header and a raw payload.** The header holds a few small fields (step, version, rank), which "
  "stay readable while debugging. The gradient or parameter vector is large, so it travels as one contiguous "
  "fp32 byte buffer, one message per step (D2): there is no per-element encoding and nothing to unpickle. "
  "Lengths must be counted in bytes (memoryview.cast(\"B\")); an early defect that counted elements instead "
  "corrupted the stream (Table [[T:bugs]]).")
H("3.7  Security", 2)
J("The handshake takes four messages:")
N(["**HELLO (worker to coordinator).** Versions, hostname, data port, device, CPU count and a random client_nonce.",
   "**CHALLENGE (coordinator to worker).** A random 32-byte nonce.",
   "**AUTH (worker to coordinator).** HMAC(token, \"auth:\" + nonce). This proves that the worker knows the token. The coordinator then also rejects a worker whose Python, PyTorch or TrainMesh version differs from its own.",
   "**WELCOME (coordinator to worker).** The worker id and server_mac = HMAC(token, \"server:\" + client_nonce). This proves that the coordinator knows the token; the worker checks it before it accepts any job."])
J("**Why nonces.** Each handshake uses a fresh random value, so a recorded AUTH or WELCOME message cannot be "
  "replayed: the next connection expects a MAC of a different nonce. **Why domain separation.** The prefixes "
  "\"auth:\", \"server:\" and \"peer:\" ensure that a MAC computed for one purpose cannot be presented for "
  "another, for example a rogue coordinator asking a worker to sign a ring message. **Why the token itself is "
  "never sent.** Only MACs cross the network, so an observer does not learn the token from the handshake.")
B(["**Ring links.** The connecting worker sends PEER_HELLO carrying HMAC(token, \"peer:generation:rank\") and the accepting worker verifies it. This check is one-way and contains no nonce, so it could be replayed by an attacker who observes the network; it is acceptable only on a trusted LAN. All MAC comparisons are constant-time and the token is never sent or logged.",
   "**Why mutual.** The job specification is pickled code. A worker that accepted a job from anything merely answering on the right port could be made to run arbitrary code.",
   "**Hardening.** Frame payloads before authentication are capped at 64 KiB (headers up to 1 MiB) and at most 64 handshakes run at once; state is loaded with torch.load(weights_only=True); every network wait is bounded by a timeout or a heartbeat liveness check.",
   "**Trusted LAN only, no TLS.** Anyone who holds the token can run code on every worker. Traffic is neither encrypted nor integrity-protected, so an active attacker on the network path could relay the handshake and inject frames. Ports 29500 and 29501 must never be exposed to the internet."])
H("3.7.1  Shipping the job", 3)
J("Workers run only trainmesh join and have no copy of the user's script, so the code must come from the "
  "coordinator. After authentication the model, dataset, loss function, optimizer factory and settings are "
  "serialised with cloudpickle and sent once (D3). Standard pickle stores a function or class by its module "
  "and name, which would require the same source file on every worker; cloudpickle can instead store the code "
  "itself, so lambdas and classes defined in the training script work. The user modules that define these "
  "objects are registered to be pickled by value; a separate helper module that they only call is not "
  "included automatically and would have to be installed on the workers. A lock protects cloudpickle's "
  "registry, which is global to the process.")
B(["**The optimizer is passed as a factory** (lambda params: SGD(params, ...)), because each replica needs an optimizer built around its own parameter tensors.",
   "**The dataset is preferably passed as a function** that each worker calls, so that the data is loaded from the worker's own disk and samples never cross the network (D4).",
   "**Versions must match.** cloudpickle serialises Python code objects, which is why the handshake rejects a different Python, PyTorch or TrainMesh version."])
H("3.8  Technology choices and alternatives considered", 2)
J("Table [[T:tech]] lists, for each main need of the system, what was chosen, what else was considered and why. "
  "The paragraphs after the table discuss the most important choices and their costs.")
table(["Need", "Chosen", "Alternatives considered", "Reason"],
      [["Language and ML framework", "Python 3.10+ and PyTorch (CPU)", "TensorFlow; C++", "Autograd and models come ready-made; the project is about the distributed layer, not numerical kernels."],
       ["Distributed layer", "Written from scratch", "PyTorch DDP / torch.distributed; Horovod", "They hide all-reduce, the parameter server and fault handling, which are what the course asks us to build."],
       ["Transport", "Raw TCP sockets", "UDP; gRPC; MPI (mpi4py); HTTP", "Reliable, ordered bytes with full control of the message format and failure behaviour."],
       ["Concurrency", "asyncio; on workers also a training thread", "Thread per connection; multiprocessing", "Many sockets and timers on one loop; heartbeats continue during compute."],
       ["Message format", "Binary frame: JSON header + raw payload", "Pickle for everything; protobuf; msgpack", "Readable metadata; tensors sent as raw bytes with no code-execution risk."],
       ["Shipping user code", "cloudpickle, once, after mutual authentication", "Copying the script to every PC; standard pickle", "Workers only run join; functions and classes are sent by value."],
       ["Authentication", "Mutual HMAC-SHA256 with a shared token", "TLS with certificates; none", "Standard library only, no certificates to manage; protects against a fake coordinator."],
       ["Gradient aggregation", "Ring all-reduce and parameter server (sync, async)", "Parameter server only; tree all-reduce", "Ring avoids a central bottleneck; the server is the simple baseline and allows asynchronous updates."],
       ["Failure detection", "Heartbeats (1 s, dead after 5 s), EOF, COMM_FAILURE", "TCP keepalive", "Detection in seconds, including a frozen process."],
       ["Recovery", "Checkpoint, then restart with N\u22121 workers", "In-place re-planning; no recovery", "Reuses the tested start-up path."],
       ["Metrics", "JSONL file", "CSV; database; TensorBoard", "Append-only, no extra dependency, different fields per event."],
       ["Benchmark platform", "Emulated cluster on one machine", "Real lab PCs; Docker with tc netem", "A real-cluster run is still to be done; the built-in throttle works directly on Windows."]],
      K("tech", "Technology choices and the alternatives considered."), widths=[1.05, 1.35, 1.35, 2.65], size=8.5, align_num=False)
J("**Built from scratch instead of PyTorch DDP or Horovod.** For real workloads these libraries are the better "
  "engineering choice: they are faster, support GPUs and are widely tested [4], [5]. They were not used because "
  "they would hide the algorithms this project has to demonstrate, and they still expect a per-node launch "
  "configuration. The cost is that TrainMesh has no overlap of communication with the backward pass, no GPU "
  "transport and much less testing.")
J("**Raw TCP instead of gRPC, MPI or UDP.** Gradients can exceed gRPC's default message limit of 4 MB, and "
  "gRPC adds protobuf code generation while hiding the message passing. MPI provides collective operations, "
  "which again hides the algorithm; it also needs an MPI runtime and a host configuration on every PC, and by "
  "default a failed rank aborts the whole job, which makes recovery harder. UDP would require us to implement "
  "ordering and retransmission ourselves, because a single lost packet would corrupt a gradient sum. The cost "
  "of the choice is that framing, timeouts and failure handling had to be written and debugged by hand.")
J("**asyncio instead of a thread per connection.** Most of the coordinator's time is spent waiting on sockets "
  "and timers, which suits an event loop and avoids shared-state locking. The cost is the rule that nothing "
  "may block the loop (Section 3.3).")
J("**HMAC instead of TLS.** A shared token needs no certificates on laboratory PCs and is available in the "
  "Python standard library. Authentication is mutual because the worker executes what it receives. The cost is "
  "significant: there is no encryption and no integrity protection of later frames, so the system is suitable "
  "for a trusted LAN only.")
J("**cloudpickle instead of copying scripts.** Copying the training script to each PC would add a manual step "
  "and allow the copies to differ. cloudpickle removes that step, at the cost of executing code received over "
  "the network and of requiring identical versions.")
J("**Ring all-reduce and a parameter server.** A ring node sends 2(N\u22121)/N\u00b7L bytes per step, less than "
  "2L for any N, whereas a single server sends N\u00b7L. An inner node of a tree all-reduce has to handle the "
  "full gradient several times (from its children and to its parent); a tree needs fewer sequential steps than "
  "a ring, but for large messages on a few machines bandwidth matters more. The ring's costs are 2(N\u22121) "
  "sequential steps and the fact that one dead worker breaks it. The parameter server was kept as the baseline "
  "that shows the bottleneck and as the basis of the asynchronous mode.")
J("**Application heartbeats instead of TCP keepalive.** Keepalive timers are typically set to about two hours "
  "by default, and keepalive is answered by the operating system even when the process is frozen. An "
  "application heartbeat detects both cases within seconds, at the cost of choosing a threshold: a machine "
  "that stalls for longer than 5 s is treated as dead.")
J("**Restart instead of in-place recovery.** Restarting from a checkpoint reuses the start-up path that every "
  "run already exercises. Re-planning a running ring would need a protocol to agree on the current step and "
  "weights among the survivors. The cost is that the steps after the last checkpoint are repeated and the job "
  "pays the start-up time again.")
J("**JSONL metrics instead of a database or TensorBoard.** Each event is one line appended and flushed at once, "
  "so the file is readable while training runs and after a crash. There is no live dashboard; graphs are drawn "
  "afterwards.")
J("**Emulation instead of real PCs or Docker with tc netem.** The planned run on laboratory PCs has not been "
  "performed; it needs a wired network, firewall rules and installed packages on those machines. tc netem is a "
  "Linux kernel facility and would have required Linux virtual machines or containers, while the throttle "
  "inside the library runs directly on the Windows development machine. The cost is that the results are an "
  "emulation and not a measurement of a real network (Section 6.1).")

# ------------------------------------------------------------------ 4 Implementation
H("4  Implementation", 1)
H("4.1  Module layout", 2)
table(["Package", "Modules", "Responsibility"],
      [["protocol", "messages, framing, transport, auth, netem", "Frame format, connections, handshake and MACs, network emulation"],
       ["coordinator", "registry, server, planner, param_server, checkpoint", "Worker registry and heartbeats, job orchestration, batch planning, parameter server, atomic checkpoints"],
       ["worker", "agent, control, comm, loop, ring, peers, profile, runtime", "Join logic, control connection, training loop, ring all-reduce, ring peer links, speed profiling, async runner"],
       ["training", "trainer, jobspec, sampler, gradients", "Public Trainer API, job packaging, per-step data indices, flat gradient buffers"],
       ["monitor, sim", "metrics, local", "JSONL metrics log; local simulation mode (N worker processes)"],
       ["cli", "cli, __main__", "trainmesh join and trainmesh version commands"]],
      K("modules", "Source layout of src/trainmesh."), widths=[1.1, 2.4, 3.0], align_num=False)
J(f"The repository also contains benchmark scripts (benchmarks/), examples (examples/), and {N_TESTS} tests in "
  "26 test modules (tests/). The core dependencies are torch, numpy and cloudpickle.")
H("4.2  Fixed global batch and exact gradient averaging", 2)
J("Every epoch has a permutation P of the dataset indices, seeded with seed \u00b7 1,000,003 + epoch and computed identically "
  "on every worker. Step t covers P[t·G : (t+1)·G]; worker i takes the disjoint sub-slice of b_i "
  "samples starting at its offset, where the b_i sum to G. Because G is the same for any number of workers, "
  "every worker executes the same number of steps and the learning rate does not need rescaling when machines "
  "are added.")
J("The data of one step is chosen without any communication of indices:")
N(["At the start of each epoch every worker generates the permutation P from the seed and the epoch number. All workers obtain the same P.",
   "For step t of the epoch, the global batch is the slice P[t·G : (t+1)·G].",
   "Worker i takes P[t·G + offset_i : t·G + offset_i + b_i]; the offsets and b_i come from the plan.",
   "It loads only those samples from its local copy of the dataset. Samples that do not fill a last complete global batch are skipped in that epoch."])
J("**Why.** The coordinator never sends index lists or data, so this part of the traffic is zero for any "
  "dataset size. A fixed G also means that every worker has the same number of steps, so none runs out of data "
  "while others wait for it in an all-reduce, and load balancing reduces to choosing the b_i.")
J("Each worker computes the mean loss over its b_i samples, runs backward, and scales its gradient by b_i/G. "
  "The scaled gradients are summed. Writing g_i for the mean gradient of worker i over its own samples and "
  "g for the mean gradient over all G samples:")
p = P("Σᵢ (bᵢ / G) · gᵢ  =  (1/G) Σᵢ Σⱼ∈ᵢ ∇ℓⱼ  =  g", italic=True, align=WD_ALIGN_PARAGRAPH.CENTER)
J("The sum equals the full-batch gradient exactly, even when the b_i differ. A plain average (1/N) Σ gᵢ "
  "would weight each worker equally regardless of its batch size and is biased when the batches are uneven. "
  "This property is what allows load balancing (Section 4.5) and restarts with fewer workers (Section 4.6) "
  "without changing the mathematics. It is verified by tests: the weighted sum matches the full-batch gradient "
  "with a maximum error of 1.7e-8, and training with 1 and 4 workers, including uneven batches, gives the "
  "same parameters within 1e-5.")
H("4.3  Ring all-reduce", 2)
J("The flat gradient is split into N chunks with torch.tensor_split, which returns views and tolerates "
  "empty chunks when the length is not divisible by N. For rank r and step s the index rules in "
  "worker/ring.py are:")
B(["Reduce-scatter (s = 0 … N−2): send chunk (r − s) mod N, receive chunk (r − s − 1) mod N and add it to the local chunk.",
   "All-gather (s = 0 … N−2): send chunk (r + 1 − s) mod N, receive chunk (r − s) mod N and copy it over the local chunk."])
figure(FIG / "diagrams" / "ring_allreduce.png",
       "Ring all-reduce for N = 3: chunk sent and received by each rank in each step of the two phases.", 5.9, key="ring")
J("After reduce-scatter, rank r holds the fully summed chunk (r + 1) mod N. Copying, not adding, in the "
  "all-gather phase keeps the replicas bit-identical (D7). Each header carries the generation, step, phase, "
  "step index and chunk index, and the receiver checks all of them, so a mismatched or replayed chunk raises "
  "a ProtocolError instead of silently corrupting the sum.")
code("""
def ring_allreduce(flat, rank, N, link):
    chunks = split(flat, N)                       # views into flat
    for s in range(N - 1):                        # reduce-scatter
        si, ri = (rank - s) % N, (rank - s - 1) % N
        incoming = exchange(link, send=chunks[si], expect_chunk=ri)  # concurrent send+recv
        chunks[ri] += incoming
    for s in range(N - 1):                        # all-gather
        si, ri = (rank + 1 - s) % N, (rank - s) % N
        incoming = exchange(link, send=chunks[si], expect_chunk=ri)
        chunks[ri] = incoming
    return flat                                   # every rank now holds the sum
""")
J("Send and receive run concurrently (asyncio.gather) in every step. A sequential send-then-receive would "
  "deadlock as soon as every rank's socket buffers are full, because every rank would be blocked in send "
  "and none in receive. Every receive carries a timeout, so a failed neighbour becomes an explicit error. "
  "The all-reduce was verified exact for N = 1 to 5 and for buffer lengths not divisible by N, including "
  "4 million elements over TCP with N = 3.")
H("4.4  Parameter server: synchronous and asynchronous", 2)
J("In parameter-server mode the optimizer exists only on the coordinator, and each worker holds a copy of the "
  "parameters that it replaces after every push.")
H("4.4.1  Synchronous parameter server", 3)
N(["Each worker runs forward and backward on its b_i samples, scales the gradient by b_i/G and sends GRAD_PUSH to the coordinator.",
   "The coordinator waits until the pushes of all N workers for this step have arrived. This is a barrier.",
   "In an executor thread it sums the N gradients, assigns the sum to its master model and takes one optimizer step.",
   "It sends the new parameters (PARAMS) to every worker, which copies them into its replica and continues with the next step."])
J("**Why it is kept.** It is the simplest design, it keeps one authoritative model, it is the baseline that "
  "exposes the server bottleneck, and the asynchronous mode is built on it. **Cost.** The coordinator receives "
  "and sends N·L bytes per step through a single link, and the barrier makes every step as slow as the slowest "
  "worker. Section 7.3 shows the effect of the first cost.")
H("4.4.2  Asynchronous parameter server", 3)
J("The server keeps a version number that increases by one with every applied update. Each worker remembers "
  "the version of the parameters it currently holds.")
N(["A worker computes the mean gradient over its own batch (no b_i/G scaling) on parameters of version v and pushes the gradient together with v.",
   "The coordinator takes the lock and computes staleness = server_version \u2212 v.",
   "If staleness \u2264 max_staleness (default 4), it takes one optimizer step with this gradient and increases server_version by one. Otherwise the gradient is dropped.",
   "In both cases it replies with the current parameters and version. The worker adopts them and starts its next step at once, without waiting for the others."])
J("**Worked example (illustrative numbers).** The server is at version 10 and max_staleness is 4. A push "
  "computed on version 7 has staleness 10 \u2212 7 = 3, so it is applied and the server moves to version 11. A "
  "slow worker's push computed on version 5 then has staleness 11 \u2212 5 = 6 > 4: it is dropped, and the slow "
  "worker receives the version-11 parameters. (At version 10 the same push would have had staleness "
  "10 \u2212 5 = 5 > 4 and would also have been dropped.)")
J("**Why the lock.** Each worker is served by its own coroutine, and the optimizer step runs in an executor "
  "thread, so the event loop is free to handle another push meanwhile. Without the lock two pushes could "
  "update the parameters and the version at the same time, a race condition that would lose or mix updates and "
  "make the staleness value wrong. **Why the bound.** A gradient computed on very old parameters points in a "
  "direction that may no longer reduce the loss and can pull the model back; the bound limits how old it may "
  "be, an idea taken from stale synchronous parallel [8]. A dropped gradient is not recomputed, so its samples "
  "do not contribute to that epoch.")
J("Figure [[F:async_tl]] compares the two modes when one worker is slow. Without a barrier the fast workers "
  "never wait for the slow one. Every worker still runs the same number of steps, however, so the job as a "
  "whole ends only when the slowest worker has finished; the others wait for DONE for up to the job timeout, "
  "not the step timeout (a defect found and fixed, D15). The result depends on the timing of the workers, so "
  "it does not match single-machine training step for step. In the benchmark the asynchronous mode reached a "
  f"speedup of {ASYNC4:.2f}× at N = 4 (Table [[T:cnn]]), with the caveats of Section 7.4.")
figure(FIG / "diagrams" / "sync_vs_async.png",
       "Schematic timeline with one slow worker: synchronous parameter server (barrier) against asynchronous (no barrier). Illustrative, not measured.",
       9.8, key="async_tl")
H("4.4.3  Which strategy when", 3)
J("Table [[T:modes]] compares the three strategies.")
table(["Property", "Ring all-reduce", "Sync parameter server", "Async parameter server"],
      [["Traffic at the busiest node per step", "less than 2L", "N·L in and N·L out", "N·L in and N·L out (per round of pushes)"],
       ["Barrier at each step", "yes", "yes", "no"],
       ["Same result as one machine", "yes, to float32 rounding", "yes, to float32 rounding", "no, timing-dependent"],
       ["A straggler delays the others at each step", "yes (reduced by load balancing)", "yes (reduced by load balancing)", "no"],
       ["A worker failure stops the job", "yes", "yes", "yes"],
       ["Suits", "similar machines, large gradients", "small clusters, simplest set-up", "machines of uneven or varying speed"]],
      K("modes", "Comparison of the three synchronisation strategies (L = gradient size, N = workers)."),
      widths=[1.9, 1.5, 1.5, 1.5], size=9, align_num=False, bold_first=True)
H("4.5  Load balancing", 2)
J("Load balancing gives faster machines a larger share of the global batch, so that all workers finish a step "
  "at about the same time. It works as follows:")
N(["Each worker makes a deep copy of the model, runs one untimed warm-up step and then times profile_steps forward and backward passes (default 10) at batch size 32, without an optimizer step.",
   "It reports the resulting throughput r_i in samples per second in READY.",
   "The coordinator computes each exact share G·r_i/Σr, rounds all shares down and gives the remaining samples one by one to the shares with the largest fractional parts (largest-remainder rounding). Every b_i is kept at least 1.",
   "If load balancing is off, or any worker lacks a valid throughput, the split is equal.",
   "Each worker then uses its b_i and offset for the whole run."])
_lb = lb_events()
_tp = [e["throughput"] for e in _lb]
_bs = [e["batch_size"] for e in _lb]
_sh_ = [256 * t / sum(_tp) for t in _tp]
_fl = [int(x) for x in _sh_]
assert _bs == [29, 116, 111] and sum(_fl) == 255
J(f"**Worked example (from the log of the straggler run).** Worker 0 was given an extra delay of 3× its compute "
  f"time. The measured throughputs were {_tp[0]:.0f}, {_tp[1]:.0f} and {_tp[2]:.0f} samples/s, so the exact "
  f"shares of G = 256 are {_sh_[0]:.2f}, {_sh_[1]:.2f} and {_sh_[2]:.2f}. Rounded down they give "
  f"{_fl[0]} + {_fl[1]} + {_fl[2]} = {sum(_fl)}; the one remaining sample goes to the largest fractional part "
  f"(worker 1), giving the split [{_bs[0]}, {_bs[1]}, {_bs[2]}]. The median step time was "
  f"{st_lb['step_ms_median']:.0f} ms with this split and {st_no['step_ms_median']:.0f} ms with an equal split "
  f"({ST_X:.1f}×, Table [[T:strag]]).")
J("**Why largest remainder.** Rounding each share to the nearest integer on its own can give a total of 255 or "
  "257, but the shares must add to exactly G for the slices to be disjoint and complete. **Why the result is "
  "unchanged.** Because of the b_i/G scaling (Section 4.2) the update is the same as with an equal split; only "
  "the speed changes. **Why profile only once.** A static profile is simple, gives a fixed plan that needs no "
  "protocol for changing it during training, and suits machines whose speed is stable. Its weakness is that a "
  "machine which slows down later keeps its large batch; dynamic re-balancing is future work.")
H("4.6  Fault tolerance", 2)
J("Fault tolerance has three parts: noticing that a worker is gone, keeping the training state on disk, and "
  "starting again with the workers that remain.")
H("4.6.1  Failure detection", 3)
B(["**Heartbeats.** Every worker sends HEARTBEAT every 1 s from its I/O thread. The coordinator declares a worker dead after 5 s of silence (dead_after); any data received from the worker also counts.",
   "**End of file.** If a worker process dies, its socket closes and the coordinator notices immediately.",
   "**COMM_FAILURE.** In ring mode a worker whose neighbour closes the link, times out or sends a bad chunk reports it to the coordinator.",
   "**Timeouts.** Ring receives and waits for gradients or parameters are bounded by step_timeout (60 s), and READY by ready_timeout (600 s)."])
J("**Why several signals.** Each covers a different case: a closed socket is the fastest signal for a crashed "
  "process, heartbeats catch a frozen or disconnected machine that sends nothing, and the timeouts catch a "
  "process that still sends heartbeats but makes no progress. A 5 s window tolerates short pauses but still "
  "detects a failure in seconds. After registration has closed, any lost worker fails the job: the coordinator "
  "sends ABORT and raises TrainingAborted, which carries the path of the latest checkpoint.")
H("4.6.2  Checkpointing", 3)
N(["After each step both sides call the same function, checkpoint_due: a checkpoint is taken every checkpoint_every steps (default 50), at each epoch end and at the final step.",
   "When one is due, rank 0 sends CKPT_STATE. In ring mode it contains the model and optimizer state; in parameter-server mode it contains the model state, and the coordinator adds the optimizer state that it holds itself.",
   "The coordinator writes the file under a temporary name (.tmp) and then renames it with os.replace, which is atomic.",
   "Older files are deleted so that the last two checkpoints remain."])
J("**Why.** The shared rule is needed because in parameter-server mode the coordinator waits for the "
  "checkpoint at exactly these steps; two different schedules would deadlock the job (D16). Only rank 0 sends "
  "the state because the replicas are identical, so one copy is enough. The atomic rename means that a process "
  "crash during a save cannot leave a half-written file under a checkpoint name. The older file is a spare: "
  "resume loads the newest one, and if that file were damaged it would have to be removed by hand to fall back "
  "to the previous one. A run is resumed with fit(resume=\"runs/<run dir>\"), and a resumed run was verified "
  "to equal an uninterrupted one.")
H("4.6.3  Automatic restart", 3)
N(["The coordinator detects the failure and aborts the attempt.",
   "If max_restarts has not been used up and the failed attempt had completed at least one training step, fit() loads the latest checkpoint.",
   "It starts a new coordinator attempt with one worker fewer and logs a restart event.",
   "The workers join again (in cluster mode those started with --persist do so by themselves), receive a new plan and the checkpoint weights, and resume from the saved step."])
J("**Why the condition on a completed step.** Failures before the first step, such as a join timeout or a "
  "dataset error, are deterministic; retrying them would fail again and only shrink the cluster. **Why this is "
  "exact.** The global batch is fixed, so a restart with fewer workers continues the same mathematics; this was "
  "verified to 3e-8 against a one-worker run. **Why restart rather than re-plan in place** is discussed in "
  "Section 3.8; the plan carries a generation number that could support in-place recovery later, although it "
  "is not incremented today. Figure [[F:restart]] shows the sequence.")
figure(FIG / "diagrams" / "restart_sequence.png",
       "Automatic restart after a worker failure: detection, abort, latest checkpoint, restart with N−1 workers, "
       "resume and finish.", 8.0, key="restart")
H("4.7  Local simulation mode and the ways to run", 2)
J("fit(local_workers=N) spawns N worker processes on 127.0.0.1 with a free port and a generated token, "
  "so the complete protocol, including authentication and the ring, can be exercised on one machine without "
  "a network. A watcher fails fast if a worker process dies, and fit() refuses to run inside a spawned "
  "child, which prevents the Windows re-execution hang described in Chapter 8. Simulation mode is used to test "
  "correctness and shows the communication pattern; by itself it does not measure real speedup, because all "
  "workers share one CPU. Simulation mode uses the spawn start method, because Windows has no fork, so the "
  "training script needs the if __name__ == \"__main__\": guard. Table [[T:run]] compares it with the other "
  "two ways of running TrainMesh.")
table(["", "Simulation mode", "Emulated cluster", "Real cluster"],
      [["How", "fit(local_workers=N)", "Simulation mode with local_threads=K and TRAINMESH_NET_* variables", "trainmesh join <ip>:29500 --token T --persist on each PC"],
       ["Workers", "N processes on 127.0.0.1", "N processes on 127.0.0.1", "one per machine"],
       ["Token", "generated automatically", "generated automatically", "chosen by the user"],
       ["Used for", "correctness, demonstration, tests", "the benchmarks in this report", "real deployment (not yet run)"]],
      K("run", "The three ways to run TrainMesh."), widths=[0.9, 1.5, 2.1, 1.9], size=9, align_num=False, bold_first=True)
H("4.8  Emulated cluster for one-machine benchmarks", 2)
J("Two properties of plain simulation would make one-machine benchmarks misleading, and both are addressed.")
B(["**Unfair threads.** By default each worker receives cores // N threads, so the one-worker baseline would use all cores. fit(local_threads=K) gives every worker the same K threads for any N (K = 2 in the benchmarks, so that four workers fit on the eight physical cores).",
   "**Free communication.** Loopback is almost instantaneous, which hides the parameter-server bottleneck. The environment variables TRAINMESH_NET_MBPS and TRAINMESH_NET_LATENCY_MS throttle every process's egress through a single per-node lock, which models one network card; latency is applied outside the lock. A parameter server must send N·L bytes through one throttled node, whereas each ring node sends about 2L.",
   "**Windows timer.** The default Windows timer tick of about 15.6 ms reversed the ring/PS ordering in an early check, because short sleeps were rounded up; the emulation therefore raises the process timer resolution to 1 ms with timeBeginPeriod(1). As a consequence a latency below 1 ms is effectively about 1 ms.",
   "**Limits.** Only egress is modelled and ingress is not; all connections of a process (control and ring) share one emulated card. The results are therefore an emulation (Chapter 6)."])
J("Every frame that a process sends passes through the function netem.throttle before it is written to the "
  "socket:")
N(["The function reads the configured bandwidth and latency; if neither is set it returns immediately.",
   "It takes the single egress lock of the process and sleeps for nbytes / bandwidth while holding it, so only one frame at a time is being \"transmitted\".",
   "It releases the lock and then sleeps for the latency, so that the propagation delays of different sends can overlap."])
J("**Why one lock per process.** All connections of a real machine share one network card. With one lock a "
  "parameter server has to push its N·L bytes one frame after another through a single limited link, while "
  "each ring node sends about 2L through its own; a limit per connection would have given the server N links "
  "at once and hidden the bottleneck. The benchmarks in Chapter 7 limited bandwidth only and added no latency.")
H("4.9  Metrics and monitoring", 2)
J("The coordinator writes one file, metrics.jsonl, into the run directory: one JSON object per line, each with "
  "a timestamp (ts) and an event name (event). A line is appended and flushed as soon as the event happens. "
  "The events are:")
B(["**worker_joined**, **run_start** (strategy, batch sizes, configuration) and **load_balance** (throughput and b_i per worker), written before training.",
   "**step**: one line per worker and step with loss, batch size, compute, communication and step time (plus staleness and applied in asynchronous mode).",
   "**step_summary**: once all workers have reported a step, the batch-weighted loss and the maximum of each time over the workers.",
   "**checkpoint**, **restart** (restart number, step, number of workers, reason) and **run_end** (steps and total time; in asynchronous mode also pushes applied and dropped)."])
J("One line from the straggler run:")
code(json.dumps(_lb[0]))
J("Workers send the measurements to the coordinator in METRICS messages, so there is a single log per run. "
  "**Why JSONL.** It needs no extra library, events with different fields can share one file, the file can be "
  "read while training is running, and a crash can damage at most the line being written. A CSV file would "
  "need one fixed set of columns, and a database or TensorBoard would add a dependency. The restart logic and "
  "the benchmark tables of this report read the same file.")
H("4.10  Testing", 2)
J(f"The test suite contains {N_TESTS} tests in 26 test modules (counted with pytest --collect-only). Unit tests run "
  "quickly; tests marked integration spawn processes and bind to 127.0.0.1. The key correctness tests are:")
B(["Weighted gradient sum equals the full-batch gradient (maximum error 1.7e-8).",
   "One worker versus four workers, including uneven batch sizes, give identical parameters within 1e-5.",
   "Ring all-reduce is exact for N = 1 to 5 and for buffer lengths not divisible by N, including 4 million elements over TCP.",
   "Resuming from a checkpoint equals an uninterrupted run; a restart with fewer workers equals a one-worker run.",
   "Robustness: wrong token, version mismatch, coordinator impersonation, surplus workers, silent workers, disconnects, dataset length mismatch, global batch smaller than the number of workers, an unguarded simulation script, a worker killed mid-run, an asynchronous straggler, and the asynchronous DONE wait beyond the step timeout."])
J("A real multi-machine run has not been tested (Chapter 8). A per-module summary is given in Appendix C.")

# ------------------------------------------------------------------ 5 PDC concepts
H("5  PDC Concepts Applied", 1)
J("Table [[T:pdc]] maps the concepts of the Parallel and Distributed Computing course to their place in TrainMesh and "
  "to the evidence in the tests or in the measurements of Chapter 7.")
table(["Concept", "Where in TrainMesh", "Evidence"],
      [["Data parallelism", "Fixed global batch, disjoint per-step shards (training/sampler.py)", "1-worker vs 4-worker equivalence test; matching losses in Section 7.1"],
       ["Message passing", "Length-prefixed TCP frames (protocol/framing.py, transport.py)", "Framing and transport tests; protocol table (Appendix B)"],
       ["Collective communication (all-reduce)", "Ring reduce-scatter and all-gather (worker/ring.py)", "Exact for N = 1–5 and 4M elements; Figures [[F:cnn_speed]]–[[F:cnn_psr]]"],
       ["Client–server / parameter server", "Sync and async parameter server (coordinator/param_server.py)", "PS vs ring comparison at 100 Mbps (Table [[T:mlp]], Figure [[F:mlp_psr]])"],
       ["Synchronisation and barriers", "Synchronous step; every step waits for all pushes or all ring chunks", "Straggler experiment (Table [[T:strag]])"],
       ["Deadlock avoidance", "Concurrent send and receive in the ring; timeouts on every wait", "4M-element ring test; ring tests"],
       ["Race conditions and locks", "Lock around asynchronous optimizer steps; per-node egress lock; cloudpickle registry lock", "Asynchronous tests; straggler run completes"],
       ["Consistency (stale data)", "Version numbers and max_staleness in async mode", "Async tests; staleness logged per push"],
       ["Load balancing", "Throughput profiling and b_i proportional to speed (worker/profile.py, coordinator/planner.py)", f"Straggler: {ST_X:.1f}× faster steps (Table [[T:strag]])"],
       ["Fault tolerance", "Heartbeats, abort, checkpoint, restart with N−1 workers", "Kill-worker test; Figure [[F:fault]]"],
       ["Failure detection", "Heartbeat timeout, EOF and COMM_FAILURE", "Registry and coordinator tests"],
       ["Security in distributed systems", "Mutual HMAC authentication, size caps, weights_only loading", "Wrong-token and impersonation tests"],
       ["Scalability metrics", "Speedup, efficiency, communication fraction, Karp–Flatt (benchmarks/analysis.py)", "Tables [[T:cnn]]–[[T:mlp]], Figures [[F:cnn_speed]]–[[F:mlp_psr]]"],
       ["Concurrency (asyncio, threads)", "Event loop plus executor on the coordinator; AsyncRunner thread on workers", "Heartbeat-starvation fix (Chapter 8)"]],
      K("pdc", "PDC concepts, their implementation and evidence."), widths=[1.5, 2.7, 2.3], size=8.5, align_num=False)

# ------------------------------------------------------------------ 6 Methodology
H("6  Evaluation Methodology", 1)
H("6.1  Emulated cluster: an important caveat", 2)
J("All benchmarks in this report were run on a single laptop that emulates a cluster. Each worker is a "
  "separate process with a fixed number of threads, and each process's outgoing network traffic is throttled "
  "in software to model one network card of the stated speed. This is an emulation. Ingress is not modelled, "
  "memory bandwidth and caches are shared by all worker processes, and the processors are shared and "
  "thermally limited, whereas real machines have independent memory systems. Results from a real local "
  "network may therefore differ, in either direction, and no real multi-machine measurement has been made.")
highlight("[NOTE FOR THE TEAM: the planned real-cluster run on laboratory PCs has not been performed. If it is "
          "done before submission, add its results to Chapter 7 and revise this section.]")
H("6.2  Hardware and software", 2)
table(["Item", "Value"],
      [["Processor", "AMD Ryzen 7 PRO 6850U, 8 cores / 16 threads"], ["Memory", "15 GB RAM"],
       ["Operating system", "Windows 11"], ["Python", "3.13"], ["PyTorch", "2.15 (CPU build)"],
       ["Cluster emulation", "2 threads per worker; per-node egress limited to 1 Gbps or 100 Mbps"],
       ["Global batch size", "G = 256 for every experiment"]],
      K("hw", "Evaluation environment."), widths=[1.8, 4.7], align_num=False)
H("6.3  Models and data", 2)
B(["**MnistMLP** (communication-bound): a multilayer perceptron 784→256→128→10 on MNIST (60,000 training images). It has about 235 thousand parameters, roughly 0.94 MB of fp32 gradient. (Parameter counts are computed from the layer sizes.)",
   "**CifarCNN** (compute-heavy): three 3×3 convolutional layers (32, 64, 128 channels) with max pooling and global average pooling, followed by a 128→10 linear layer, on CIFAR-10. It has about 94.5 thousand parameters, roughly 0.38 MB of fp32 gradient."])
H("6.4  Procedure", 2)
B(["Speedup and efficiency runs: 60 steps for the CNN (40 for the MLP), 10 warm-up steps (5 for the MLP) excluded, one repeat, median step time per run.",
   "Strategies: ring all-reduce, synchronous PS and asynchronous PS (CNN, N = 1 to 4); ring and synchronous PS (MLP, N = 1, 2, 4).",
   "Straggler runs: three workers, one given an extra delay of 3× its compute time (--straggler 3.0, about 4× slower), 40 steps, with and without load balancing.",
   "Accuracy run: CNN, ring, five epochs (975 steps), SGD with learning rate 0.05 and momentum 0.9, test accuracy on the CIFAR-10 test set, N = 1 and N = 4 at 1 Gbps.",
   "Fault-tolerance run: MNIST MLP, three workers, ring, one worker killed, max_restarts = 1."])
J("Because only one repeat was taken for each configuration, the numbers are single measurements of a median "
  "step time; no confidence intervals are reported, and small differences (for example between ring and PS "
  "at N = 3) should not be over-interpreted.")
H("6.5  Metrics", 2)
table(["Metric", "Definition"],
      [["Step time", "Median step time across the timed steps (milliseconds)"],
       ["Speedup S(N)", "T(1)/T(N) for the same strategy"], ["Efficiency", "S(N)/N"],
       ["Communication fraction", "comm_ms / (compute_ms + comm_ms), medians from metrics.jsonl"],
       ["Karp–Flatt serial fraction", "e = (1/S − 1/N)/(1 − 1/N)"],
       ["Accuracy", "Test-set accuracy after training"]],
      K("metrics", "Metrics used."), widths=[2.0, 4.5], align_num=False)
P("Note: step, compute and communication times are each the per-step maximum over the workers, and in ring mode the communication time includes the optimizer step. Hence compute + communication can exceed the step time.", italic=True, size=9.5)

# ------------------------------------------------------------------ 7 Results
H("7  Results and Discussion", 1)
P("All results in this chapter come from the emulated cluster described in Chapter 6.", italic=True)
H("7.1  Correctness", 2)
J(f"Every synchronous 60-step run, with ring and with the parameter server and with N = 1 to 4, ended at the "
  f"same loss, 2.279189 (the individual values lie between {sync_losses[0]} and {sync_losses[-1]}, "
  f"agreeing to about seven significant digits; the remaining differences are float32 rounding). This "
  f"confirms experimentally what the equivalence tests show: the number of workers and the synchronisation "
  f"strategy do not change the result. The asynchronous runs end at different losses because they perform a "
  f"different sequence of updates (Section 7.4).")
H("7.2  Scalability of the CIFAR CNN at an emulated 1 Gbps", 2)
rows = []
for r in cnn_rows:
    rows.append([SN[r["strat"]], r["n"], f"{r['step']:.0f}", f"{r['comp']:.0f}", f"{r['comm']:.0f}", f"{r['s']:.2f}",
                 f"{r['e']*100:.0f}%", f"{r['cf']*100:.1f}%", "-" if r["kf"] is None else f"{r['kf']:.2f}"])
table(["Strategy", "N", "Step (ms)", "Compute (ms)", "Comm (ms)", "Speedup", "Efficiency", "Comm fraction", "Karp–Flatt"],
      rows, K("cnn", "CIFAR CNN, emulated 1 Gbps, G = 256: median step time, speedup, efficiency, communication fraction and Karp–Flatt serial fraction (each strategy relative to its own N = 1 run)."),
      widths=[1.6, 0.35, 0.65, 0.8, 0.65, 0.65, 0.75, 0.75, 0.7], size=8.5)
J(f"Ring all-reduce reaches speedups of {get(cnn_rows,'ring',2)['s']:.2f}, {get(cnn_rows,'ring',3)['s']:.2f} and "
  f"{RING4:.2f} at two, three and four workers (efficiency {get(cnn_rows,'ring',4)['e']*100:.0f}% at N = 4). "
  f"The synchronous parameter server reaches {get(cnn_rows,'ps',2)['s']:.2f}, {get(cnn_rows,'ps',3)['s']:.2f} and "
  f"{PS4:.2f}, and the asynchronous server {get(cnn_rows,'ps-async',2)['s']:.2f}, "
  f"{get(cnn_rows,'ps-async',3)['s']:.2f} and {ASYNC4:.2f}. Efficiency lies between {min(r['e'] for r in cnn_rows if r['n']>=2)*100:.0f}% and {max(r['e'] for r in cnn_rows if r['n']>=2)*100:.0f}% across all "
  f"configurations with N ≥ 2. On this model and bandwidth the three strategies are close to each other, "
  f"because the gradient is small (about 0.38 MB) and 1 Gbps is fast enough that even the parameter-server "
  f"link is not yet saturated at N = 4.")
figure(FIG / "cnn-1g" / "speedup.png", "CIFAR CNN at an emulated 1 Gbps: speedup against the number of workers, with the ideal line.", 5.2, key="cnn_speed")
figure(FIG / "cnn-1g" / "efficiency.png", "CIFAR CNN at an emulated 1 Gbps: parallel efficiency against the number of workers.", 5.2, key="cnn_eff")
_r = {n: get(cnn_rows, "ring", n) for n in (1, 2, 3, 4)}
_ov = {n: _r[n]["step"] - _r[1]["step"] / n for n in (2, 3, 4)}
_ci = {n: _r[n]["comp"] - _r[1]["comp"] / n for n in (2, 3, 4)}
_cm = {n: _r[n]["comm"] - _r[1]["comm"] for n in (2, 3, 4)}
_out = {n: _r[n]["step"] - _r[n]["comp"] - _r[n]["comm"] for n in (1, 2, 3, 4)}
J("**Why the speedup is sub-linear.** The extra time per step beyond the ideal T(1)/N is, for ring, "
  f"{_ov[2]:.0f}, {_ov[3]:.0f} and {_ov[4]:.0f} ms at N = 2, 3 and 4: roughly constant while the ideal time "
  f"falls. The Karp–Flatt serial fraction of the ring therefore falls ({_r[2]['kf']:.2f}, {_r[3]['kf']:.2f}, "
  f"{_r[4]['kf']:.2f}) instead of rising, so the data do not show communication cost growing faster than the "
  "work is divided. The overhead has two parts. (a) Compute inefficiency: the per-worker compute time exceeds "
  f"the ideal T_c(1)/N by {_ci[2]:.0f}, {_ci[3]:.0f} and {_ci[4]:.0f} ms; this is consistent with the "
  "workers sharing memory bandwidth, caches and a thermally limited power budget on one laptop, but the "
  "experiment does not isolate these causes. (b) Communication: the communication time rises by "
  f"{_cm[2]:.0f}, {_cm[3]:.0f} and {_cm[4]:.0f} ms relative to N = 1 (communication fraction from 0.4% to "
  f"{_r[4]['cf']*100:.0f}%, Figure [[F:cnn_cc]]), and at N = 4 it is the larger of the two parts. The time "
  "outside both timers (step minus compute minus communication, mostly data loading, which is timed outside "
  f"compute) is {_out[1]:.0f}, {_out[2]:.0f}, {_out[3]:.0f} and {_out[4]:.0f} ms for N = 1 to 4, so it shrinks "
  "with N and is not a cause of the sub-linear speedup. In ring mode the optimizer step is included in the "
  "communication time.")
figure(FIG / "cnn-1g" / "compute_comm.png", "CIFAR CNN at an emulated 1 Gbps: compute and communication time per step.", 5.2, key="cnn_cc")
figure(FIG / "cnn-1g" / "ps_vs_ring.png", "CIFAR CNN at an emulated 1 Gbps: communication time of ring, parameter server and asynchronous parameter server.", 5.2, key="cnn_psr")
H("7.3  The communication-bound MNIST MLP at an emulated 100 Mbps", 2)
rows = []
for r in mlp_rows:
    rows.append([SN[r["strat"]], r["n"], f"{r['step']:.0f}", f"{r['comp']:.1f}", f"{r['comm']:.0f}", f"{r['s']:.2f}",
                 f"{r['e']*100:.0f}%", f"{r['cf']*100:.1f}%", "-" if r["kf"] is None else f"{r['kf']:.2f}"])
table(["Strategy", "N", "Step (ms)", "Compute (ms)", "Comm (ms)", "Speedup", "Efficiency", "Comm fraction", "Karp–Flatt"],
      rows, K("mlp", "MNIST MLP, emulated 100 Mbps, G = 256 (each strategy relative to its own N = 1 run)."),
      widths=[1.6, 0.35, 0.65, 0.8, 0.65, 0.65, 0.75, 0.75, 0.7], size=8.5)
_m1 = get(mlp_rows, "ring", 1)
_mo = _m1["step"] - _m1["comp"] - _m1["comm"]
_mr = [r for r in mlp_rows if r["n"] >= 2]
_sh = lambda strat: [get(mlp_rows, strat, n)["comm"] / get(mlp_rows, strat, n)["step"] for n in (2, 4)]
J(f"The MLP does not speed up at all: the speedups are below one for N = 2 and N = 4 for both strategies. "
  f"Communication is {min(r['cf'] for r in _mr)*100:.0f}\u2013{max(r['cf'] for r in _mr)*100:.0f}% of "
  f"compute-plus-communication time in every multi-worker run. As a share of the whole step it is "
  f"{min(_sh('ring'))*100:.0f}\u2013{max(_sh('ring'))*100:.0f}% for ring (N = 2, 4) and "
  f"{min(_sh('ps'))*100:.0f}\u2013{max(_sh('ps'))*100:.0f}% for the parameter server (N = 2, 4); the "
  f"remainder is mostly data loading. For ring at N = 1 the communication fraction is "
  f"{get(mlp_rows,'ring',1)['cf']*100:.0f}%, and about {_mo:.0f} ms of the {get(mlp_rows,'ring',1)['step']:.0f} ms "
  f"step is data loading (time outside compute and communication). This is a valid and expected negative "
  f"result. The compute time per step is only 3 to 5 ms, but the gradient is about 0.94 MB, which takes about "
  f"75 ms to transmit at 100 Mbps (0.94 MB \u00d7 8 / 100 Mbit/s). When the time to communicate is more than "
  f"an order of magnitude larger than the time to compute, adding workers can only add communication. "
  f"Distributing a model this small over a 100 Mbps link is not worthwhile; the benefit appears only when "
  f"computation per step is large compared with the gradient size, as for the CNN.")
J(f"The same data show the parameter-server bottleneck. From N = 1 to 2 to 4 the PS step time grows from "
  f"{get(mlp_rows,'ps',1)['step']:.0f} to {get(mlp_rows,'ps',2)['step']:.0f} to {MLP_PS4['step']:.0f} ms, "
  f"whereas the ring grows only from {get(mlp_rows,'ring',1)['step']:.0f} to "
  f"{get(mlp_rows,'ring',2)['step']:.0f} to {MLP_RING4['step']:.0f} ms. At N = 4 the ring is "
  f"{MLP_RATIO:.1f}× faster than the parameter server. This is the consequence of the traffic analysis "
  f"in Section 2.3 (Figure [[F:traffic]]: the per-node traffic of the server grows as N·L, "
  f"that of a ring node stays below 2L). (The N = 1 ring step of 88 ms has little communication because a "
  f"single worker has no peer; the one-worker parameter server still sends its gradient through the "
  f"throttled link, which is why its N = 1 baseline is higher.)")
figure(FIG / "mlp-100" / "speedup.png", "MNIST MLP at an emulated 100 Mbps: speedup against the number of workers (below the ideal line and below 1).", 5.0, key="mlp_speed")
figure(FIG / "mlp-100" / "efficiency.png", "MNIST MLP at an emulated 100 Mbps: efficiency against the number of workers.", 5.0, key="mlp_eff")
figure(FIG / "mlp-100" / "compute_comm.png", "MNIST MLP at an emulated 100 Mbps: compute and communication time per step.", 5.0, key="mlp_cc")
figure(FIG / "mlp-100" / "ps_vs_ring.png", "MNIST MLP at an emulated 100 Mbps: communication time of ring and parameter server, showing the server bottleneck.", 5.0, key="mlp_psr")
H("7.4  Asynchronous parameter server", 2)
rows = []
for n in (1, 2, 3, 4):
    a, s = get(cnn_rows, "ps-async", n), get(cnn_rows, "ps", n)
    rows.append([n, f"{s['loss']:.4f}", f"{s['acc']*100:.1f}%", f"{a['loss']:.4f}", f"{a['acc']*100:.1f}%"])
table(["N", "Sync PS final loss", "Sync PS test accuracy", "Async PS final loss", "Async PS test accuracy"], rows,
      K("async", "Loss and test accuracy after 60 steps, CIFAR CNN: synchronous against asynchronous parameter server."),
      widths=[0.5, 1.5, 1.5, 1.5, 1.5], size=9)
_ap = {n: async_pushes(n) for n in (1, 2, 3, 4)}
J(f"In the asynchronous runs the server applied {_ap[1][0]}, {_ap[2][0]}, {_ap[3][0]} and {_ap[4][0]} pushes at N = 1 to 4 and dropped {_ap[1][1]}, {_ap[2][1]}, {_ap[3][1]} and {_ap[4][1]} as too stale (from the run_end events of the metrics logs), i.e. N updates per step, as discussed below.")
J("After the same 60 steps, the asynchronous server reaches a lower loss and a higher accuracy than the "
  "synchronous runs (for example "
  f"{get(cnn_rows,'ps-async',4)['acc']*100:.1f}% against {get(cnn_rows,'ps',4)['acc']*100:.1f}% at N = 4). This "
  "must not be read as a better algorithm. In asynchronous mode every worker's push is one optimizer update, "
  "so with N workers the model receives N updates per “step”, each with a smaller batch, whereas the "
  "synchronous modes perform one update per step with the full batch. At a fixed step count the asynchronous run "
  "has simply made more updates. (The synchronous runs here are still near the start of training, where "
  "accuracy is at the level of 14%, so a fixed 60-step budget favours the method with more updates.) The "
  "asynchronous mode removes the barrier, which is its real benefit with stragglers; its convergence over a run of the same length (both runs consumed 60 \u00d7 256 samples) "
  "and the effect of stale gradients were not evaluated in this work.")
H("7.5  Straggler and load balancing", 2)
table(["Configuration", "Median step (ms)", "Compute (ms)", "Comm (ms)", "Samples/s"],
      [["Load balancing on", f"{st_lb['step_ms_median']:.0f}", f"{st_lb['compute_ms_median']:.0f}", f"{st_lb['comm_ms_median']:.0f}", f"{st_lb['samples_per_s']:.0f}"],
       ["Load balancing off (equal split)", f"{st_no['step_ms_median']:.0f}", f"{st_no['compute_ms_median']:.0f}", f"{st_no['comm_ms_median']:.0f}", f"{st_no['samples_per_s']:.0f}"]],
      K("strag", "Straggler experiment: three workers (ring, CIFAR CNN, 1 Gbps), one given an extra delay of 3× its compute time (about 4× slower)."),
      widths=[2.4, 1.2, 1.0, 0.9, 0.9], size=9)
J(f"With one of three workers given an extra delay of 3× its compute time (about 4× slower; the load-balanced split of the 256 samples was 29/116/111, a ratio of about 1:3.9), the step takes {st_lb['step_ms_median']:.0f} ms "
  f"with load balancing and {st_no['step_ms_median']:.0f} ms without, an improvement of {ST_X:.1f}× "
  f"({st_lb['samples_per_s']:.0f} against {st_no['samples_per_s']:.0f} samples per second). Without load "
  f"balancing every worker receives a third of the batch, so the synchronous step is as slow as the slowed "
  f"worker and the two fast workers wait. With load balancing the startup profile gives the slow worker "
  f"a smaller batch, so all three finish at about the same time. Gradients are still scaled by b_i/G, so the "
  f"update is identical in both cases. The communication time reported without load balancing is much larger "
  f"because it includes the time a fast worker spends waiting for its slower neighbour inside the all-reduce.")
figure(FIG / "straggler" / "straggler.png", "Straggler experiment: step time with and without load balancing (three workers, one given an extra delay of 3× its compute time, about 4× slower).", 4.8, key="strag")
H("7.6  Accuracy: same result in less time", 2)
table(["Workers", "Median step (ms)", "Total time for 975 steps (s)", "Final loss", "Test accuracy"],
      [[1, f"{acc[0]['step_ms_median']:.0f}", f"{t1:.1f}", f"{acc[0]['final_loss']:.4f}", f"{acc1*100:.2f}%"],
       [4, f"{acc[1]['step_ms_median']:.0f}", f"{t4:.1f}", f"{acc[1]['final_loss']:.4f}", f"{acc4*100:.2f}%"]],
      K("acc", "CIFAR CNN, ring, five epochs (975 steps), SGD with momentum 0.9, emulated 1 Gbps. Total time from the run_end event of each run's metrics.jsonl."),
      widths=[0.9, 1.3, 2.0, 1.0, 1.2], size=9)
J(f"Training for five epochs gives {acc1*100:.1f}% test accuracy with one worker and {acc4*100:.1f}% with four "
  f"workers, and the four-worker run is {t1/t4:.1f}× faster ({t1:.0f} s against {t4:.0f} s). The small "
  f"difference in final loss ({acc[0]['final_loss']:.4f} against {acc[1]['final_loss']:.4f}) is not a "
  f"difference in the method: the two runs perform mathematically identical updates, but over 975 momentum "
  f"steps the different order of floating-point summation (float32) in the ring all-reduce leads to small "
  f"rounding differences that accumulate. A difference of 0.14 percentage points in accuracy on a 10,000-image "
  f"test set is within what such rounding differences can cause; only one run per configuration was made, so "
  f"no variance estimate is available.")
H("7.7  Fault tolerance", 2)
J("In the fault-tolerance run three workers trained the MNIST MLP with ring all-reduce and max_restarts = 1. "
  "A worker was killed early in the run (in the demo script the worker process exits through os._exit(7) after 400 sample reads). The coordinator detected the disconnect, aborted the attempt, and "
  "fit() restarted from the latest checkpoint, the one at step 4, with two workers (the logged restart event "
  "records from_step = 4 and workers = 2; the batch split changed from 86/85/85 to 128/128). Training then "
  "continued to step 60 and finished, i.e. the resumed attempt ran the remaining 56 steps. Figure [[F:fault]] shows the "
  "loss curve with the restart marked: the curve continues smoothly through the restart, as expected because "
  "the global batch is fixed and the checkpoint contains the model and optimizer state. At most the steps since the "
  "last checkpoint are recomputed. A live check also showed that the final result matches a one-worker run.")
figure(FIG / "fault" / "loss_restart.png", "Loss curve of a fault-tolerance run: a worker is killed, and training restarts from the step-4 checkpoint with two workers and finishes.", 5.2, key="fault")
H("7.8  Summary of findings", 2)
table(["Experiment", "Result"],
      [["CIFAR CNN, 1 Gbps, speedup at N = 4", f"ring {RING4:.2f}×, PS {PS4:.2f}×, async PS {ASYNC4:.2f}×"],
       ["Correctness", "All sync runs end at loss 2.279189"],
       ["Accuracy, 5 epochs", f"{acc1*100:.1f}% (1 worker, {t1:.0f} s) against {acc4*100:.1f}% (4 workers, {t4:.0f} s)"],
       ["MNIST MLP, 100 Mbps", f"speedup below 1 (communication {min(r['cf'] for r in mlp_rows if r['n']>=2)*100:.0f}–{max(r['cf'] for r in mlp_rows if r['n']>=2)*100:.0f}% of compute-plus-communication time); ring {MLP_RATIO:.1f}× faster than PS at N = 4"],
       ["Straggler", f"{st_lb['step_ms_median']:.0f} ms against {st_no['step_ms_median']:.0f} ms ({ST_X:.1f}×)"],
       ["Fault tolerance", "Automatic restart from the step-4 checkpoint with 2 workers; run finished"]],
      K("summary", "Summary of the main results (emulated cluster on one machine)."), widths=[2.4, 4.1], align_num=False)

# ------------------------------------------------------------------ 8 Challenges
H("8  Challenges and Limitations", 1)
H("8.1  Real defects found and fixed", 2)
J("Table [[T:bugs]] lists real defects found by independent review or testing during the build, with their causes "
  "and fixes. Several concern concurrency and distributed-systems behaviour and illustrate why such systems "
  "are hard to get right.")
bugs = [
 ("Corrupted frames for some payloads", "len(memoryview) counts elements, not bytes, so a non-byte view gave a wrong length", "Count bytes via memoryview.cast(\"B\") (D2)"),
 ("Handshake crashed on malformed input", "A lone Unicode surrogate in the MAC raised UnicodeEncodeError", "Reject non-ASCII MACs; type-check every field"),
 ("Worker trusted any coordinator", "Authentication was one-way", "Mutual HMAC with domain separation (D11)"),
 ("AsyncRunner.stop() hung callers forever", "The loop stopped before cancelled tasks finished", "Await the cancelled tasks before stopping the loop"),
 ("Extra workers could abort a job they were not part of", "Surplus registrations stayed monitored", "close_registration(keep=...) releases surplus workers"),
 ("Healthy workers declared dead", "A lazy torch._dynamo import blocked the event loop for 2–4 s", "All heavy work moved to the executor (D19)"),
 ("Unguarded simulation script hung forever on Windows", "The planned parent_process() check never fires during Windows spawn", "Also check _inheriting, plus a worker watcher (D20)"),
 ("PS mode could deadlock at epoch end", "Epoch-end checkpoints were promised but not scheduled", "One shared checkpoint_due rule on both sides (D16)"),
 ("Async run aborted at the end", "A fast worker waited for DONE with only step_timeout", "Async DONE wait uses job_timeout (D15)"),
 ("Straggler tests flaky", "Delay = factor × a noisy single-step compute time", "Median-based StragglerDelay (D17)"),
 ("Mixed loopback and LAN ring failed obscurely", "A loopback address was advertised to remote peers", "Rejected with a clear error (D18)"),
]
table(["Problem", "Cause", "Fix"], [list(b) for b in bugs], K("bugs", "Defects found and fixed during the build."), widths=[1.9, 2.5, 2.1], size=8.5, align_num=False)
J("Two further lessons concern the measurement itself. First, without fixed threads per worker the "
  "one-worker baseline was unfairly fast, and without bandwidth limits loopback hid the parameter-server "
  "bottleneck. Second, on Windows the 15.6 ms timer tick reversed the ring/PS ordering in an early check until "
  "the timer was raised to 1 ms (D21).")
H("8.2  Limitations", 2)
B(["**Coordinator is a single point of failure.** If the coordinator dies the job is lost; it can be resumed manually from the on-disk checkpoint with fit(resume=...). Worker failure is handled, coordinator failure is not.",
   "**Weak ring-peer authentication.** PEER_HELLO is one-way and replayable (no nonce); acceptable only on a trusted LAN.",
   "**Trusted LAN only.** There is no TLS; anyone holding the token can run code on every worker, and an active network attacker can inject frames (Section 3.7).",
   "**CPU only.** The benchmarks were run on CPU, workers can select a device with join --device but GPU training and GPU-specific transports were not evaluated.",
   "**Ingress is not emulated.** The emulation throttles egress only; real network behaviour, including switch and receive-side limits, may differ.",
   "**No real multi-machine run yet.** All numbers come from one machine. Shared memory bandwidth and thermal limits affect them in ways a real cluster would not.",
   "**Single measurements.** One repeat per configuration; no confidence intervals.",
   "**Restart is not in-place recovery.** Recovery by restart repeats the work since the last checkpoint and requires surviving workers to rejoin (--persist); in-place re-planning is future work.",
   "**Dropped features.** The live dashboard (S3), fp16 compression (S4), top-k compression and dynamic re-balancing and late join (C1–C3) were not implemented. Compression options raise NotImplementedError.",
   "**Asynchronous convergence not evaluated.** Only throughput and the fixed-step loss were measured, not convergence to a target accuracy."])

# ------------------------------------------------------------------ 9 Conclusion
H("9  Conclusion and Future Work", 1)
H("9.1  Conclusion", 2)
J("TrainMesh achieves its objectives within its stated scope. It trains a PyTorch model on one to four "
  "workers with a single command per worker (G1); this was exercised as worker processes on one machine with emulated networking, and has not yet been demonstrated on separate machines; it implements ring all-reduce, a synchronous and an "
  "asynchronous parameter server over a custom protocol (G2); synchronous results agree for any "
  f"worker count and strategy to float32 rounding, shown by tests and by the same loss (2.279189) in all synchronous runs (G3); "
  f"it handles stragglers with a {ST_X:.1f}× improvement and a killed worker with an automatic restart (G4); "
  "and the measurements include a negative result (G5). On the emulated cluster, ring all-reduce reached a "
  f"speedup of {RING4:.2f}× with four workers, the same accuracy was reached in {t1/t4:.1f}× less time, "
  f"and at 100 Mbps the parameter server was the bottleneck, with the ring {MLP_RATIO:.1f}× faster at four "
  "workers. A small, communication-bound model did not benefit from distribution. Published on PyPI as trainmesh 0.1.0 "
  f"({URL_PYPI}), the installable package (G6) is achieved.")
J("The main caveat is that all performance numbers are from an emulation on one machine. They demonstrate "
  "the shape of the trade-offs, in particular the compute/communication ratio and the PS bottleneck, but they "
  "are not predictions of the speedup on a real laboratory network.")
H("9.2  Future work", 2)
B(["Run the benchmarks on a real wired network of two to four machines and compare with the emulation.",
   "In-place worker recovery (re-planning without restarting) and coordinator failover.",
   "Gradient compression (fp16 and top-k) to reduce the communication fraction.",
   "A live terminal dashboard, dynamic re-balancing during a run, and late joining of workers.",
   "Transport security (TLS) for use beyond a trusted LAN.",
   "GPU workers and overlap of communication with the backward pass.",
   "Convergence studies of the asynchronous mode with several repeats."])

# ------------------------------------------------------------------ References
H("References", 1)
refs = [
 "J. Dean et al., “Large scale distributed deep networks,” in Advances in Neural Information Processing Systems (NIPS), 2012.",
 "M. Li et al., “Scaling distributed machine learning with the parameter server,” in Proc. 11th USENIX Symp. Operating Systems Design and Implementation (OSDI), 2014.",
 "P. Patarasuk and X. Yuan, “Bandwidth optimal all-reduce algorithms for clusters of workstations,” J. Parallel and Distributed Computing, vol. 69, no. 2, pp. 117–124, 2009.",
 "A. Sergeev and M. Del Balso, “Horovod: fast and easy distributed deep learning in TensorFlow,” arXiv:1802.05799, 2018.",
 "S. Li et al., “PyTorch Distributed: Experiences on accelerating data parallel training,” Proc. VLDB Endowment, vol. 13, no. 12, pp. 3005\u20133018, 2020.",
 "P. Moritz et al., “Ray: A distributed framework for emerging AI applications,” in Proc. 13th USENIX Symp. Operating Systems Design and Implementation (OSDI), 2018.",
 "B. Recht, C. Re, S. Wright and F. Niu, “Hogwild!: A lock-free approach to parallelizing stochastic gradient descent,” in Advances in Neural Information Processing Systems (NIPS), 2011.",
 "Q. Ho et al., “More effective distributed ML via a stale synchronous parallel parameter server,” in Advances in Neural Information Processing Systems (NIPS), 2013.",
 "P. Goyal et al., “Accurate, large minibatch SGD: Training ImageNet in 1 hour,” arXiv:1706.02677, 2017.",
 "Y. Lin, S. Han, H. Mao, Y. Wang and W. J. Dally, “Deep gradient compression: Reducing the communication bandwidth for distributed training,” in Int. Conf. Learning Representations (ICLR), 2018.",
 "G. M. Amdahl, “Validity of the single processor approach to achieving large scale computing capabilities,” in Proc. AFIPS Spring Joint Computer Conf., 1967, pp. 483–485.",
 "A. H. Karp and H. P. Flatt, “Measuring parallel processor performance,” Commun. ACM, vol. 33, no. 5, pp. 539–543, 1990.",
]
for i, r in enumerate(refs, 1):
    p = doc.add_paragraph()
    p.paragraph_format.left_indent = Inches(0.4)
    p.paragraph_format.first_line_indent = Inches(-0.4)
    p.add_run(f"[{i}]\t{r}")
P("")
P("Citation details to be verified by the team before submission.", italic=True)

# ------------------------------------------------------------------ Appendices
H("Appendix A  User Guide", 1)
H("A.1  Installation", 2)
J(f"Python 3.10 or newer is required. TrainMesh 0.1.0 is published on PyPI ({URL_PYPI}), so the primary installation is:")
code("pip install trainmesh")
J("The benchmarks and examples need the bench extra (torchvision and matplotlib):")
code("pip install \"trainmesh[bench]\"")
J("Alternatively, install from a source checkout:")
code("pip install -e \".[bench]\"")
J("The dev extra (source checkout) adds pytest, build and twine. On machines without a GPU, the smaller CPU build "
  "of PyTorch can be installed first, before TrainMesh:")
code("pip install torch --index-url https://download.pytorch.org/whl/cpu\ntrainmesh version")
H("A.2  Simulation mode (one machine)", 2)
code("""
import torch
from torch import nn
from trainmesh import Trainer

def make_dataset():                      # runs on every worker
    from torchvision import datasets, transforms
    return datasets.MNIST("./data", train=True, download=True,
                          transform=transforms.ToTensor())

model = nn.Sequential(nn.Flatten(), nn.Linear(784, 128), nn.ReLU(), nn.Linear(128, 10))
trainer = Trainer(model, make_dataset, nn.CrossEntropyLoss(),
                  lambda params: torch.optim.SGD(params, lr=0.05, momentum=0.9),
                  strategy="ring", epochs=3, global_batch_size=256)

if __name__ == "__main__":               # required on Windows (spawn)
    make_dataset()                       # download once before workers start
    trained = trainer.fit(local_workers=4)
""")
J("The loss function must use mean reduction, and the optimizer must be passed as a factory so that each replica's "
  "optimizer is bound to its own parameters.")
H("A.3  Real cluster checklist", 2)
_a3 = N(["Install the same Python minor version, the same PyTorch version and the same TrainMesh on every machine; check with trainmesh version.",
   "Connect all machines to the same wired LAN and note the coordinator's LAN IP (ipconfig). Never use 127.0.0.1 for a multi-machine job; workers on the coordinator's own machine must also join with its LAN IP.",
   "Open the ports on every machine (needs an administrator PowerShell):",
   ])
code("New-NetFirewallRule -DisplayName \"TrainMesh\" -Direction Inbound -Protocol TCP -LocalPort 29500-29501 -Action Allow -Profile Private,Domain")
N(["On the main machine run the training script, which waits for min_workers: trainer.fit(host=\"0.0.0.0\", port=29500, token=\"lab-secret\", min_workers=3, max_restarts=1).",
   "On every worker machine run: trainmesh join <coordinator-ip>:29500 --token lab-secret --persist"], num=_a3)
J("Port 29500 is the control port and 29501 is the data port for ring traffic. The token can also be supplied in "
  "the environment variable TRAINMESH_TOKEN. Never expose these ports to the internet.")
table(["Option of trainmesh join", "Meaning"],
      [["address", "Coordinator HOST[:PORT]; the port defaults to 29500"],
       ["--token", "Shared secret (or environment variable TRAINMESH_TOKEN)"],
       ["--data-port", "Port for ring peers (default 29501)"], ["--data-host", "Interface for the data server (default 0.0.0.0)"],
       ["--device", "Torch device (default cpu)"], ["--connect-timeout", "Seconds to keep retrying the coordinator (default 30)"],
       ["--persist", "Rejoin after each job; needed for automatic restart in cluster mode"],
       ["--slowdown F", "Testing only: simulate a straggler"]],
      K("join", "Options of the join command."), widths=[2.0, 4.5], align_num=False)

H("Appendix B  Protocol Message Table", 1)
msgs = [
 ("HELLO", "W→C", "Versions, hostname, data port, device, CPU count, client_nonce"),
 ("CHALLENGE", "C→W", "32-byte nonce"),
 ("AUTH", "W→C", "HMAC(token, \"auth:\" + nonce)"),
 ("WELCOME", "C→W", "worker_id, heartbeat interval, server_mac = HMAC(token, \"server:\" + client_nonce)"),
 ("JOB_SPEC", "C→W", "cloudpickled job (sent only after mutual authentication)"),
 ("READY", "W→C", "Dataset length, measured throughput"),
 ("PLAN", "C→W", "Generation, rank, peers, batch_size, offset, G, steps per epoch, start/total steps, seed, strategy, mode, checkpoint schedule, step timeout"),
 ("PARAMS", "C→W", "Initial state (kind init) or step reply with fresh parameters (kind step; async adds version, applied, staleness)"),
 ("HEARTBEAT", "W→C", "Generation, step"),
 ("METRICS", "W→C", "Step, loss, b_i, compute/comm/step ms (async adds staleness, applied)"),
 ("GRAD_PUSH", "W→C", "Step, version, flat gradient"),
 ("RING_CHUNK", "W→W", "Generation, step, phase, chunk index, chunk bytes"),
 ("PEER_HELLO", "W→W", "Ring peer authentication: HMAC(token, \"peer:gen:rank\"), one-way, no nonce"),
 ("COMM_FAILURE", "W→C", "Ring peer closed or timed out"),
 ("CKPT_STATE", "W→C", "Rank 0 state on the checkpoint schedule: model, plus optimizer state in ring mode"),
 ("ABORT / DONE / ERROR", "C→W / both", "Job aborted / finished / failure reason"),
]
table(["Type", "Direction", "Purpose and content"], [list(m) for m in msgs], K("msgs", "Wire protocol message types (W = worker, C = coordinator)."), widths=[1.4, 0.9, 4.2], size=9, align_num=False)

H("Appendix C  Test Summary", 1)
J(f"The suite has {N_TESTS} tests in 26 test modules, counted with pytest --collect-only. Tests marked integration "
  "spawn processes and use 127.0.0.1. Commands:")
code("python -m pytest -q\npython -m pytest -q -m \"not integration\"\npython -m pytest -q -m integration")
table(["Area", "Test modules", "What is checked"],
      [["Protocol", "test_framing, test_transport, test_auth, test_netem", "Frame encoding, bounded reads, mutual HMAC, network emulation"],
       ["Coordinator", "test_registry, test_coordinator, test_planner, test_param_server, test_checkpoint", "Registration, heartbeats, planning, parameter server, atomic checkpoints"],
       ["Worker", "test_worker_agent, test_loop, test_ring, test_profile, test_runtime, test_cli", "Training loop, ring all-reduce exactness, profiling, CLI"],
       ["Training", "test_trainer, test_sampler, test_gradients, test_jobspec, test_config, test_async", "API validation, sharding, exact gradient averaging, async staleness"],
       ["End to end", "test_sim_integration", "N-worker vs 1-worker equivalence, kill-worker restart, unguarded script"],
       ["Benchmarks", "test_benchmark_analysis, test_plot_results, test_run_benchmark_dirs, test_metrics", "Metrics, analysis and plotting tools"]],
      K("tests", "Test modules by area."), widths=[1.2, 2.7, 2.6], size=9, align_num=False)
J("Not tested: a real multi-machine LAN run.")

H("Appendix D  Team Contributions", 1)
highlight("[To be completed by the team]")
table(["Member", "Roll number", "Contribution"],
      [[n, rno, "[To be completed by the team]"] for n, rno in team],
      K("team", "Team contributions (placeholder)."), widths=[2.2, 1.4, 2.9], align_num=False)

import re as _re, datetime as _dt
def _resolve(par):
    for r in par.runs:
        if "[[" in r.text:
            r.text = _re.sub(r"\[\[([FT]):(\w+)\]\]", lambda m: str(REFS[m.group(1) + ":" + m.group(2)]), r.text)
def _walk(container):
    for par in container.paragraphs:
        _resolve(par)
    for t in getattr(container, "tables", []):
        for row in t.rows:
            for c in row.cells:
                _walk(c)
_walk(doc)
for par in doc.paragraphs:
    assert "[[" not in par.text, par.text[:80]
cp = doc.core_properties
cp.author = "TrainMesh team"; cp.last_modified_by = "TrainMesh team"
cp.title = "TrainMesh: A Python Library for Distributed Machine Learning Training - Final Project Report"
cp.subject = "Parallel and Distributed Computing, BSDS-6-A, SMIU"; cp.comments = ""; cp.keywords = ""
cp.created = _dt.datetime.now(); cp.modified = _dt.datetime.now()
_st = doc.settings.element
_uf = OxmlElement("w:updateFields"); _uf.set(qn("w:val"), "true")
for tag in ("w:hdrShapeDefaults", "w:footnotePr", "w:endnotePr", "w:compat"):
    _x = _st.find(qn(tag))
    if _x is not None:
        _x.addprevious(_uf); break
else:
    _st.append(_uf)
assert TABN[0] == 21 and FIGN[0] == 17, (FIGN[0], TABN[0])
doc.save(OUT)
print("saved", OUT, "figures", FIGN[0], "tables", TABN[0])

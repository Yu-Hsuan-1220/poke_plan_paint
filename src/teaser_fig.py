"""Teaser figure of the report (Fig. 1): input with pokes -> our video, plus a one-line inference pipeline.

One layout, two outputs:
  report/fig/teaser/teaser.pptx  editable version (PowerPoint / Keynote / Google Slides); export it as PDF to
                                 report/fig/teaser.pdf to use an edited version in the report
  report/fig/teaser/teaser.tex   TikZ version of the same layout, compiled to report/fig/teaser.pdf

Frames are cut from the strips that src/paper_figs.py wrote to report/fig/qual/<id>/ours.jpg.

    python src/teaser_fig.py          (needs python-pptx; then: cd report/fig/teaser && tectonic teaser.tex)
"""

import json
import os

from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_CONNECTOR, MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.util import Inches, Pt

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
QUAL = os.path.join(ROOT, "report/fig/qual")
OUT = os.path.join(ROOT, "report/fig/teaser")
FW, FH, GAP = 480, 267, 4  # frame size and gap in the strips

ROWS = ["05585f3474", "b9e67165b5", "4c14263a8d"]  # cat, cows, osprey; pokes and prompt from the project page


def load_rows():
    """(id, number of pokes, prompt) of each row, from project_page/data.js (as src/paper_figs.py)."""
    s = open(os.path.join(ROOT, "project_page/data.js")).read()
    exs = {e["id"].split("_")[0]: e for e in json.loads(s[s.index("{"):s.rstrip().rstrip(";").rindex("}") + 1])["examples"]}
    return [(i, exs[i]["n"], exs[i]["caption"]) for i in ROWS]

# layout, inches (CVPR text width is 6.875 in)
W = 6.85
M = 0.02                    # outer margin
IW = 1.24                   # frame width
IH = IW * FH / FW           # frame height
AX, AW = M + IW, 0.36       # arrow column
OX = AX + AW                # first output frame
OG = 0.035                  # gap between output frames
HEAD = 0.20                 # header row
PROMPT = 0.25               # prompt under each row (up to two lines)
RGAP = 0.05                 # gap between rows
ROWH = IH + PROMPT + RGAP
PIPE_Y = HEAD + len(ROWS) * ROWH + 0.02
PIPE_H = 0.34
H = PIPE_Y + PIPE_H + M

BLUE, BLUE_L = (0x4A, 0x7B, 0xC8), (0xDC, 0xE8, 0xF8)   # pretrained, frozen (as in the method figures)
ORNG, ORNG_L = (0xE0, 0x7A, 0x4F), (0xFC, 0xE3, 0xD6)   # ours (trained)
GRAY, GRAY_L = (0x70, 0x70, 0x70), (0xF2, 0xF2, 0xF2)
GREEN, RED = (0x22, 0xC5, 0x5E), (0xE5, 0x3E, 0x3E)

FRAME_LABELS = ["$\\frac14$", "$\\frac12$", "$\\frac34$", "last frame"]
FRAME_LABELS_PPT = ["¼", "½", "¾", "last frame"]

# pipeline boxes: (x, w, title, subtitle, fill, line)
# Poke sits under the input column, the rest under the output frames, arrows as wide as the arrow column
_END = OX + 4 * IW + 3 * OG
_VW, _AG = 0.70, 0.30
_PW = (_END - OX - _VW - 2 * _AG) * 0.46
PIPE = [
    (M, IW, "Poke", "photo + 1–4 pokes", GRAY_L, GRAY),
    (OX, _PW, "Plan: ZipMo (frozen)", "samples dense point tracks", BLUE_L, BLUE),
    (OX + _PW + _AG, _END - OX - _PW - _VW - 2 * _AG, "Paint: Wan2.2-I2V-A14B + LoRA",
     "renders the video along the tracks", ORNG_L, ORNG),
    (_END - _VW, _VW, "Video", "", GRAY_L, GRAY),
]


def cut_frames(rows):
    os.makedirs(OUT, exist_ok=True)
    paths = {}
    for i, _, _ in rows:
        strip = Image.open(f"{QUAL}/{i}/ours.jpg")
        Image.open(f"{QUAL}/{i}/input.jpg").save(f"{OUT}/{i}_input.jpg", quality=95)
        paths[i] = [f"{i}_input.jpg"]
        for k in range(4):
            x = k * (FW + GAP)
            strip.crop((x, 0, x + FW, FH)).save(f"{OUT}/{i}_f{k}.jpg", quality=95)
            paths[i].append(f"{i}_f{k}.jpg")
    return paths


def out_x(k):
    return OX + k * (IW + OG)


# ---------------------------------------------------------------------------------------------------------- pptx
def _rgb(c):
    return RGBColor(*c)


def _text(slide, x, y, w, h, s, size, bold=False, italic=False, align=PP_ALIGN.CENTER, color=(0, 0, 0)):
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    tf.word_wrap = True
    p = tf.paragraphs[0]
    p.alignment = align
    r = p.add_run()
    r.text = s
    r.font.size, r.font.bold, r.font.italic = Pt(size), bold, italic
    r.font.name = "Times New Roman"
    r.font.color.rgb = _rgb(color)
    return tb


def _arrow(slide, x0, y0, x1, y1, color=GRAY, width=1.25):
    c = slide.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, Inches(x0), Inches(y0), Inches(x1), Inches(y1))
    c.line.color.rgb = _rgb(color)
    c.line.width = Pt(width)
    ln = c.line._get_or_add_ln()
    tail = ln.makeelement(qn("a:tailEnd"), {"type": "triangle", "w": "med", "len": "med"})
    ln.append(tail)
    return c


def build_pptx(paths, rows):
    prs = Presentation()
    prs.slide_width, prs.slide_height = Inches(W), Inches(H)
    s = prs.slides.add_slide(prs.slide_layouts[6])

    _text(s, M, 0, IW, HEAD, "Input: photo + pokes", 8, bold=True)
    for k, lab in enumerate(FRAME_LABELS_PPT):
        _text(s, out_x(k), 0, IW, HEAD, ("Ours, at " if k == 0 else "") + lab, 8, bold=k == 0)

    for r, (i, n, prompt) in enumerate(rows):
        y = HEAD + r * ROWH
        s.shapes.add_picture(f"{OUT}/{paths[i][0]}", Inches(M), Inches(y), Inches(IW), Inches(IH))
        for k in range(4):
            s.shapes.add_picture(f"{OUT}/{paths[i][k + 1]}", Inches(out_x(k)), Inches(y), Inches(IW), Inches(IH))
        a = s.shapes.add_shape(MSO_SHAPE.RIGHT_ARROW, Inches(AX + 0.06), Inches(y + IH / 2 - 0.09),
                               Inches(AW - 0.12), Inches(0.18))
        a.fill.solid()
        a.fill.fore_color.rgb = _rgb(ORNG)
        a.line.fill.background()
        _text(s, M, y + IH + 0.02, IW, 0.13, f"{n} pokes", 7, italic=True, color=GRAY)
        tb = _text(s, OX, y + IH + 0.02, out_x(3) + IW - OX, PROMPT - 0.02, f"Prompt: “{prompt}”", 7, italic=True,
                   align=PP_ALIGN.LEFT)
        tb.text_frame.vertical_anchor = MSO_ANCHOR.TOP

    yb = PIPE_Y
    for j, (x, w, title, sub, fill, line) in enumerate(PIPE):
        b = s.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(yb), Inches(w), Inches(PIPE_H))
        b.adjustments[0] = 0.18
        b.fill.solid()
        b.fill.fore_color.rgb = _rgb(fill)
        b.line.color.rgb = _rgb(line)
        b.line.width = Pt(0.75)
        tf = b.text_frame
        tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
        tf.vertical_anchor = MSO_ANCHOR.MIDDLE
        for li, (t, sz, bold) in enumerate([(title, 8, True)] + ([(sub, 7, False)] if sub else [])):
            p = tf.paragraphs[0] if li == 0 else tf.add_paragraph()
            p.alignment = PP_ALIGN.CENTER
            run = p.add_run()
            run.text = t
            run.font.size, run.font.bold, run.font.name = Pt(sz), bold, "Times New Roman"
            run.font.color.rgb = _rgb((0, 0, 0))
        if j + 1 < len(PIPE):
            _arrow(s, x + w + 0.03, yb + PIPE_H / 2, PIPE[j + 1][0] - 0.03, yb + PIPE_H / 2)
    prs.save(f"{OUT}/teaser.pptx")


# ---------------------------------------------------------------------------------------------------------- TikZ
def _c(name, c):
    return f"\\definecolor{{{name}}}{{RGB}}{{{c[0]},{c[1]},{c[2]}}}\n"


def build_tex(paths, rows):
    L = ["% Generated by src/teaser_fig.py: same layout as teaser.pptx. Build: tectonic teaser.tex; cp teaser.pdf ..",
         "\\documentclass[border=0pt]{standalone}", "\\usepackage{tikz}", "\\usetikzlibrary{arrows.meta}", "\\usepackage{fontspec}",
         "\\setmainfont{texgyretermes}[Extension=.otf, UprightFont=*-regular, BoldFont=*-bold, ItalicFont=*-italic, "
         "BoldItalicFont=*-bolditalic]",
         _c("cB", BLUE) + _c("cBl", BLUE_L) + _c("cO", ORNG) + _c("cOl", ORNG_L) + _c("cG", GRAY) + _c("cGl", GRAY_L),
         "\\begin{document}", "\\begin{tikzpicture}[x=1in,y=-1in,inner sep=0pt]",
         f"\\path[use as bounding box] (0,0) rectangle ({W},{H:.3f});"]

    def node(x, y, w, h, s, anchor="center", align="center", font="\\footnotesize"):
        return (f"\\node[anchor={anchor},align={align},text width={w:.3f}in,minimum height={h:.3f}in,font={{{font}}}] "
                f"at ({x:.3f},{y:.3f}) {{{s}}};")

    L.append(node(M + IW / 2, HEAD / 2, IW, HEAD, "\\textbf{Input: photo + pokes}", font="\\scriptsize"))
    for k, lab in enumerate(FRAME_LABELS):
        L.append(node(out_x(k) + IW / 2, HEAD / 2, IW, HEAD, ("\\textbf{Ours,} at " if k == 0 else "") + lab,
                      font="\\scriptsize"))
    for r, (i, n, prompt) in enumerate(rows):
        y = HEAD + r * ROWH
        L.append(f"\\node[anchor=north west] at ({M:.3f},{y:.3f}) "
                 f"{{\\includegraphics[width={IW:.3f}in]{{{paths[i][0]}}}}};")
        for k in range(4):
            L.append(f"\\node[anchor=north west] at ({out_x(k):.3f},{y:.3f}) "
                     f"{{\\includegraphics[width={IW:.3f}in]{{{paths[i][k + 1]}}}}};")
        ym = y + IH / 2
        L.append(f"\\draw[-{{Latex[length=2.2mm,width=3mm]}},line width=2.2pt,cO] "
                 f"({AX + 0.06:.3f},{ym:.3f}) -- ({AX + AW - 0.06:.3f},{ym:.3f});")
        L.append(node(M + IW / 2, y + IH + 0.085, IW, 0.13, f"\\textit{{{n} pokes}}",
                      font="\\scriptsize\\color{cG}"))
        L.append(node(OX, y + IH + 0.03, out_x(3) + IW - OX, 0, f"\\textit{{Prompt: ``{prompt}''}}",
                      anchor="north west", align="left", font="\\scriptsize"))
    yb = PIPE_Y + PIPE_H / 2
    cols = {GRAY_L: ("cGl", "cG"), BLUE_L: ("cBl", "cB"), ORNG_L: ("cOl", "cO")}
    for j, (x, w, title, sub, fill, _) in enumerate(PIPE):
        f, d = cols[fill]
        txt = f"\\textbf{{{title}}}" + (f"\\\\[-1pt]{{\\tiny {sub}}}" if sub else "")
        txt = txt.replace("–", "--")
        L.append(f"\\node[draw={d},fill={f},rounded corners=3pt,line width=0.6pt,align=center,"
                 f"minimum width={w:.3f}in,minimum height={PIPE_H:.3f}in] at ({x + w / 2:.3f},{yb:.3f}) "
                 f"{{\\scriptsize {txt}}};")
        if j + 1 < len(PIPE):
            L.append(f"\\draw[-{{Latex[length=1.6mm]}},line width=0.9pt,cG] ({x + w + 0.03:.3f},{yb:.3f}) -- "
                     f"({PIPE[j + 1][0] - 0.03:.3f},{yb:.3f});")
    L += ["\\end{tikzpicture}", "\\end{document}", ""]
    open(f"{OUT}/teaser.tex", "w").write("\n".join(L))


if __name__ == "__main__":
    rows = load_rows()
    p = cut_frames(rows)
    build_pptx(p, rows)
    build_tex(p, rows)
    print(f"{OUT}/teaser.pptx, {OUT}/teaser.tex ({W} x {H:.2f} in)")

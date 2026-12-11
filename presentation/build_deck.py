"""Build the 10-minute presentation deck from the Slidesgo template.

Run from the project root (needs python-pptx, which is not in requirements.txt):

    pip install python-pptx
    python presentation/build_deck.py

Input:  presentation/template/Architecture and Urban Planning by Slidesgo.pptx
            Not in git (17.5 MB). Download it free (Slidesgo account needed) from
            https://slidesgo.com/theme/architecture-and-urban-planning -> Download -> PowerPoint,
            and put it in presentation/template/.
        presentation/assets/app_estimate_not_sure.jpg (app screenshot, core case, "Not sure")
Output: presentation/Seattle_Permit_Planner.pptx

Numbers are read from reports/ where a JSON field exists. The few that are typed in are
segment results quoted in README.md (Results) and reports/final/test_segments.csv.
The template's "Thanks!" slide is kept: Slidesgo requires it for free users.
"""
import json
import sys
from copy import deepcopy
from pathlib import Path

from lxml import etree
from pptx import Presentation
from pptx.chart.data import CategoryChartData
from pptx.dml.color import RGBColor
from pptx.enum.chart import XL_CHART_TYPE, XL_LABEL_POSITION
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.util import Emu, Inches, Pt

ROOT = Path(__file__).resolve().parent.parent
TEMPLATE = ROOT / "presentation/template/Architecture and Urban Planning by Slidesgo.pptx"
SCREENSHOT = ROOT / "presentation/assets/app_estimate_not_sure.jpg"
OUT = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else ROOT / "presentation/Seattle_Permit_Planner.pptx"

# Template palette (theme accent2 / accent1 / accent3) and text colors.
BLUE = RGBColor(0x27, 0x41, 0xCC)
OCHRE = RGBColor(0xCA, 0x8D, 0x22)
CREAM = RGBColor(0xF4, 0xF3, 0xED)
DARK = RGBColor(0x1F, 0x1F, 0x1F)
MUTED = RGBColor(0x59, 0x59, 0x59)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
BLUE_TINT = RGBColor(0xB9, 0xC2, 0xF0)
OCHRE_TINT = RGBColor(0xEB, 0xD3, 0xA8)
GREY = RGBColor(0xB5, 0xB5, 0xB5)
MODEL_BLUE = RGBColor(0x93, 0xA0, 0xE6)
BODY, HEAD = "Cantarell", "Basic"      # the template's fonts

# Template slides used, in talk order (1-based numbers in the template).
ORDER = [1, 8, 7, 23, 30, 21, 9, 36, 20, 37]


# ---------------------------------------------------------------- numbers
def load(rel):
    return json.loads((ROOT / rel).read_text(encoding="utf-8"))


inv = load("reports/data_checks/dataset_investigation.json")
sel = load("reports/model_selection/selection.json")
test = load("reports/final/test_results.json")

target = inv["target"]
YEARS = list(range(2015, 2026))
MEDIAN_BY_YEAR = [target["median_by_year"][f"{y}.0"] for y in YEARS]
SAME_DAY_BY_YEAR = [round(100 * target["same_day_share_by_year"][f"{y}.0"]) for y in YEARS]
Q50, Q95 = target["wait_quantiles"]["0.5"], target["wait_quantiles"]["0.95"]
SAME_DAY_ALL = round(100 * target["same_day_share"])

VAL = {k: v["val_mae_mean"] for k, v in sel["results"].items()}
PT = test["point"]
IV = test["intervals"]["deployed (train-fit quantiles, val CQR per review path)"]
SD = test["same_day"]["deployed (train+val)"]
DIFF_B3 = PT["HGB"]["diff_vs B3 type x use x review path median"]
N_TEST = test["rows"]["test"]
N_TRAIN, N_VAL = test["rows"]["fit_train"], test["rows"]["calibration_val"]

# Quoted from README.md "Results" (reports/final/test_segments.csv, test_analysis.json).
SEG = {"plan_hgb": 72.5, "plan_b3": 76.6, "new_hgb": 85.4, "new_b3": 96.0,
       "long_cov": 53.2, "worst_cov": 77.3, "stfi_width": 10}


# Era summary quoted from README.md Phase 0 (dataset_investigation.json, by-year shares and medians).
ERA = {"sd_before": 37, "sd_after": 10, "med_before": 39, "med_after": 55}


def fmt1(x):
    """One decimal, rounding half up (3.55 -> 3.6, as in the README)."""
    from decimal import ROUND_HALF_UP, Decimal
    return str(Decimal(str(x)).quantize(Decimal("0.1"), rounding=ROUND_HALF_UP))


# ---------------------------------------------------------------- helpers
def remove(shape):
    el = shape._element
    el.getparent().remove(el)


def shape_by_id(slide, sid):
    for sh in slide.shapes:
        if sh.shape_id == sid:
            return sh
    raise KeyError(sid)


def style_run(run, size=None, bold=None, color=None, font=None, italic=None):
    f = run.font
    if size is not None:
        f.size = Pt(size)
    if bold is not None:
        f.bold = bold
    if italic is not None:
        f.italic = italic
    if color is not None:
        f.color.rgb = color
    if font is not None:
        f.name = font


def set_paras(shape, paras, **style):
    """Replace a template shape's text, keeping its first paragraph's and run's formatting.

    paras: list of str, or list of [(text, run_style), ...] for mixed runs.
    """
    body = shape.text_frame._txBody
    old = body.findall(qn("a:p"))
    p_pr = old[0].find(qn("a:pPr"))
    r_pr = None
    for p in old:
        r = p.find(qn("a:r"))
        if r is not None and r.find(qn("a:rPr")) is not None:
            r_pr = r.find(qn("a:rPr"))
            break
    for p in old:
        body.remove(p)
    for item in paras:
        p = etree.SubElement(body, qn("a:p"))
        if p_pr is not None:
            p.append(deepcopy(p_pr))
        for text, _ in (item if isinstance(item, list) else [(item, {})]):
            r = etree.SubElement(p, qn("a:r"))
            if r_pr is not None:
                r.append(deepcopy(r_pr))
            etree.SubElement(r, qn("a:t")).text = text
    for para, item in zip(shape.text_frame.paragraphs, paras):
        runs = item if isinstance(item, list) else [(item, {})]
        for run, (_, extra) in zip(para.runs, runs):
            style_run(run, **{**style, **extra})


def bulletize(paragraph, char="•", indent=0.16, color=None):
    p_pr = paragraph._p.get_or_add_pPr()
    p_pr.set("marL", str(Inches(indent)))
    p_pr.set("indent", str(-Inches(indent)))
    for tag in ("a:buClr", "a:buFont", "a:buChar", "a:buNone"):
        for el in p_pr.findall(qn(tag)):
            p_pr.remove(el)
    if color is not None:
        clr = etree.SubElement(p_pr, qn("a:buClr"))
        etree.SubElement(clr, qn("a:srgbClr")).set("val", str(color))
    etree.SubElement(p_pr, qn("a:buFont")).set("typeface", "Arial")
    etree.SubElement(p_pr, qn("a:buChar")).set("char", char)


def add_text(slide, x, y, w, h, paras, size=12, color=DARK, bold=False, font=BODY,
             align=PP_ALIGN.LEFT, anchor=MSO_ANCHOR.TOP, space_after=0, bullets=False,
             bullet_color=None, name=None):
    """Text box in inches. paras: list of str or [(text, run_style), ...]."""
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    if name:
        tb.name = name
    tf = tb.text_frame
    tf.word_wrap = True
    tf.auto_size = None
    tf.vertical_anchor = anchor
    tf.margin_left = tf.margin_right = Inches(0.02)
    tf.margin_top = tf.margin_bottom = Inches(0.02)
    for i, item in enumerate(paras):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = align
        p.space_after = Pt(space_after)
        for text, extra in (item if isinstance(item, list) else [(item, {})]):
            r = p.add_run()
            r.text = text
            style_run(r, **{**dict(size=size, color=color, bold=bold, font=font), **extra})
        if bullets:
            bulletize(p, color=bullet_color)
    return tb


def add_circle(slide, x, y, d, fill=None, line=None, line_w=1.5):
    c = slide.shapes.add_shape(MSO_SHAPE.OVAL, Inches(x), Inches(y), Inches(d), Inches(d))
    if fill is None:
        c.fill.background()
    else:
        c.fill.solid()
        c.fill.fore_color.rgb = fill
    if line is None:
        c.line.fill.background()
    else:
        c.line.color.rgb = line
        c.line.width = Pt(line_w)
    c.shadow.inherit = False
    return c


def legend_dot(slide, x, y, color):
    """Ring + dot, the template's legend marker."""
    add_circle(slide, x, y, 0.30, fill=WHITE, line=color, line_w=1.75)
    add_circle(slide, x + 0.08, y + 0.08, 0.14, fill=color)


def card(slide, x, y, w, h, fill=CREAM):
    s = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
    s.adjustments[0] = 0.08
    s.fill.solid()
    s.fill.fore_color.rgb = fill
    s.line.fill.background()
    s.shadow.inherit = False
    return s


def style_chart_text(chart, size=10):
    chart.font.name = BODY
    chart.font.size = Pt(size)
    chart.font.color.rgb = MUTED


def notes(slide, text):
    slide.notes_slide.notes_text_frame.text = text


def paste_icon(slide, src, cx, cy, size, color, name):
    """Copy a template icon (a freeform or group) onto slide, recoloured, scaled to `size` in, centred."""
    el = deepcopy(src)
    for clr in el.iter(qn("a:srgbClr")):
        clr.set("val", str(color))
    used = [int(e.get("id")) for e in slide.shapes._spTree.iter(qn("p:cNvPr"))]
    nxt = max(used) + 1
    for e in el.iter(qn("p:cNvPr")):          # fresh ids; drop the copied creation ids
        e.set("id", str(nxt))
        nxt += 1
        for ext in e.findall(qn("a:extLst")):
            e.remove(ext)
    el.find(qn("p:nvGrpSpPr") if el.tag == qn("p:grpSp") else qn("p:nvSpPr")).find(qn("p:cNvPr")).set("name", name)
    sp_pr = el.find(qn("p:grpSpPr") if el.tag == qn("p:grpSp") else qn("p:spPr"))
    xfrm = sp_pr.find(qn("a:xfrm"))
    off, ext = xfrm.find(qn("a:off")), xfrm.find(qn("a:ext"))
    w, h = int(ext.get("cx")), int(ext.get("cy"))
    k = Inches(size) / max(w, h)
    nw, nh = int(w * k), int(h * k)
    off.set("x", str(int(Inches(cx) - nw / 2)))
    off.set("y", str(int(Inches(cy) - nh / 2)))
    ext.set("cx", str(nw))
    ext.set("cy", str(nh))
    slide.shapes._spTree.append(el)


# ---------------------------------------------------------------- deck
prs = Presentation(TEMPLATE)

# Icons from the template's own icon library (slides 50-56, Flaticon, credited on the Thanks slide),
# copied before those slides are dropped: (template slide, shape id).
ICON_SRC = {"clean": (51, 9757), "target": (52, 10283), "features": (50, 9478), "select": (56, 11296)}
_tpl = list(prs.slides)
ICONS = {k: deepcopy(shape_by_id(_tpl[n - 1], sid)._element) for k, (n, sid) in ICON_SRC.items()}

# Keep and reorder slides; everything else is dropped (and not written on save).
id_list = prs.slides._sldIdLst
ids = list(id_list)
keep = [ids[i - 1] for i in ORDER]
for el in ids:
    id_list.remove(el)
    if el not in keep:
        prs.part.drop_rel(el.rId)
for el in keep:
    id_list.append(el)
S = list(prs.slides)

# ---- 0 Title
s = S[0]
title, sub = shape_by_id(s, 342), shape_by_id(s, 343)
set_paras(title, ["Seattle Permit Planner"])
set_paras(sub, ["How long will my building permit take?"], italic=True)
title.top, sub.top = Inches(1.8), Inches(2.95)
add_text(s, 3.08, 3.6, 6.2, 0.6,
         ["Shuhuan Ye · Junzhe Xu · Qi Zhou · Songze Zhu", "CS 6983 Practical AI · Final project"],
         size=12, color=MUTED, align=PP_ALIGN.CENTER, space_after=2)
notes(s, "(0:10) Hi, we are Shuhuan, Junzhe, Qi and Songze. Our project is the Seattle Permit Planner: an app that tells a homeowner "
         "how long their building permit is likely to take.")

# ---- 1 Problem + why it matters + why it's hard
s = S[1]
TOP_LEFT_TITLE = (Emu(226025), Emu(395630), Emu(5473845), Emu(572700))   # set by hand in PowerPoint (slides 2-3)


def place(shape, box):
    shape.left, shape.top, shape.width, shape.height = box


t = shape_by_id(s, 419)
set_paras(t, ["How long will my permit take?"])
place(t, TOP_LEFT_TITLE)
for sid in (420, 421, 422, 423):
    remove(shape_by_id(s, sid))
add_text(s, 0.537, 1.3, 3.85, 0.35, ["Problem we met"], size=15, bold=True, color=BLUE, font=HEAD)
add_text(s, 0.55, 1.65, 3.85, 0.85,
         ["A Seattle homeowner plans a renovation. How many calendar days from SDCI accepting the "
          "complete application to the permit being issued?"], size=12)
add_text(s, 0.55, 2.55, 3.85, 0.35, ["Why it matters"], size=15, bold=True, color=BLUE, font=HEAD)
add_text(s, 0.55, 2.9, 3.85, 1.0,
         ["Contractors, financing and move-out dates are planned around that day",
          "We give a typical wait, an 80% range, the same-day chance and similar past permits"],
         size=12, bullets=True, bullet_color=BLUE, space_after=4)
card(s, 5.6, 1.109, 4.3, 3.05, fill=WHITE)    # white card: the ochre shape and circle sit behind it
add_text(s, 5.85, 1.259, 3.85, 0.4, ["Why it's hard"], size=15, bold=True, color=OCHRE, font=HEAD)
add_text(s, 5.85, 1.659, 3.85, 2.4,
         [f"Very skewed: median {Q50:.0f} days, 95th percentile {Q95:.0f}; {SAME_DAY_ALL}% issued the same day",
          "Waits shifted in 2020, so older years are a different regime",
          "Recent applications are still open (right-censored)",
          "Only facts known at acceptance may be used; many fields are filled in later and leak the answer"],
         size=12, bullets=True, bullet_color=OCHRE, space_after=5)
notes(s, "(1:20) The user is a homeowner planning a renovation. The question is how many calendar days pass "
         "from the day SDCI accepts a complete application to the day the permit is issued. That date drives "
         "contractor booking, loans and moving out. It is hard for four reasons: the target is extremely skewed "
         "with a third of permits issued the same day; waits changed regimes in 2020; the most recent "
         "applications have not finished yet; and most columns in the dataset are filled in after acceptance, "
         "so using them would leak the answer.")

# ---- 2 Data and findings
s = S[2]
t = shape_by_id(s, 400)
set_paras(t, ["Data: Seattle building permits"])
place(t, TOP_LEFT_TITLE)
for sid in (401, 402, 405, 408, 411, 414):
    remove(shape_by_id(s, sid))


def year_columns(slide, y, values, title, strong, tint, label_fmt):
    cd = CategoryChartData()
    cd.categories = [str(v) for v in YEARS]
    cd.add_series(title, values)
    gf = slide.shapes.add_chart(XL_CHART_TYPE.COLUMN_CLUSTERED, Inches(0.55), Inches(y),
                                Inches(5.45), Inches(1.68), cd)
    ch = gf.chart
    style_chart_text(ch, 9)
    ch.has_legend = False
    ch.has_title = True
    ch.chart_title.text_frame.text = title
    tr = ch.chart_title.text_frame.paragraphs[0].runs[0]
    style_run(tr, size=11, bold=True, color=DARK, font=BODY)
    plot = ch.plots[0]
    plot.gap_width = 45
    plot.has_data_labels = True
    dl = plot.data_labels
    dl.number_format = label_fmt
    dl.number_format_is_linked = False
    dl.position = XL_LABEL_POSITION.OUTSIDE_END
    dl.font.size = Pt(9)
    dl.font.color.rgb = DARK
    ser = plot.series[0]
    ser.format.fill.solid()
    ser.format.fill.fore_color.rgb = strong
    for i, yr in enumerate(YEARS):
        if yr < 2020:
            pt = ser.points[i]
            pt.format.fill.solid()
            pt.format.fill.fore_color.rgb = tint
    va = ch.value_axis
    va.visible = False
    va.has_major_gridlines = False
    va.minimum_scale = 0
    va.maximum_scale = max(values) * 1.3
    ca = ch.category_axis
    ca.tick_labels.font.size = Pt(9)
    ca.format.line.color.rgb = GREY
    ca.has_major_gridlines = False
    return gf


year_columns(s, 1.15, MEDIAN_BY_YEAR, "Median wait (days), by year accepted", BLUE, BLUE_TINT, '0')
year_columns(s, 2.85, SAME_DAY_BY_YEAR, "Share issued the same day", OCHRE, OCHRE_TINT, '0"%"')
findings = [
    (BLUE, "Waits changed in 2020",
     f"Median about {ERA['med_before']} → {ERA['med_after']} days; same-day {ERA['sd_before']}% → "
     f"{ERA['sd_after']}%. We add an era feature"),
    (OCHRE, "A blank cost is not $0",
     "Blank means “not recorded”. It showed only after splitting by type × era"),
    (BLUE, "Later fields leak",
     "Two snapshots 18 days apart showed which fields are filled after acceptance; all excluded"),
]
for k, (col, head, text) in enumerate(findings):
    y = 1.3 + k * 1.08
    legend_dot(s, 6.2, y + 0.02, col)
    add_text(s, 6.62, y, 2.15, 0.32, [head], size=13, bold=True, color=col, font=HEAD)
    add_text(s, 6.62, y + 0.32, 2.15, 0.72, [text], size=11)
add_text(s, 2.35, 4.72, 7.1, 0.5,
         ["City of Seattle Building Permits (dataset 76t5-zqzr): frozen snapshot, 194,330 rows × 41 columns, "
          "rows updated to 2026-11-17. After cleaning: 148,111 applications, 139,178 issued."],
         size=10, color=MUTED)
notes(s, "(1:15) Open data from the City of Seattle, frozen as one snapshot. Three findings shaped the project. "
         "First, waits changed in 2020: before, about 37% of permits were issued the same day and the median was "
         "about 39 days; from 2021 the same-day share is around 10% and the median about 55. We train from 2015 "
         "with an era feature. Second, a blank cost does not mean zero; it means not recorded, which we only saw "
         "after splitting by permit type and era. Third, by comparing two snapshots we found which fields are "
         "filled after acceptance, and we excluded all of them.")

# ---- 3 Preprocessing and features
s = S[3]
set_paras(shape_by_id(s, 803), ["Preprocessing: no leakage"])
for sid in (828, 831, 832, 833):          # template icons; replaced by step numbers
    remove(shape_by_id(s, sid))
grp = shape_by_id(s, 804)
# Each node has text on one side; its icon fills the empty side (above for 1 and 3, below for 2 and 4).
node_icons = [("clean", 1.8), ("target", 4.55), ("features", 1.8), ("select", 4.55)]
for k, gid in enumerate((812, 814, 816, 818)):
    node = [g for g in grp.shapes if g.shape_id == gid][0]
    cx = Emu(node.left + node.width // 2).inches
    cy = Emu(node.top + node.height // 2).inches
    add_text(s, cx - 0.5, cy - 0.3, 1.0, 0.6, [str(k + 1)], size=24, bold=True, color=WHITE, font=HEAD,
             align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)
    icon, iy = node_icons[k]
    add_circle(s, cx - 0.48, iy - 0.48, 0.96, fill=CREAM)
    paste_icon(s, ICONS[icon], cx, iy, 0.52, BLUE, f"Icon {icon}")
steps = {   # (title box, text box): title, text
    (826, 827): ("Clean", "Check the snapshot hash, drop invalid dates, strip text SDCI adds after the outcome"),
    (820, 821): ("Target", "Days from acceptance to issue, for issued permits; split by date"),
    (822, 823): ("Features", "Cost status + log cost, era, review path; ZIP fill and rare-category pooling fit on train only"),
    (824, 825): ("Select", "Backward elimination + paired bootstrap → 10 inputs; review path matters most"),
}
for (tid, did), (head, text) in steps.items():
    t, d = shape_by_id(s, tid), shape_by_id(s, did)
    set_paras(t, [head], size=16, bold=True)
    set_paras(d, [text], size=11)
    d.height = Inches(0.95)
    if Emu(t.top).inches < 2:             # boxes above the line: lift them clear of the circles
        t.top, d.top = Inches(1.17), Inches(1.47)
notes(s, "(1:15) Four steps. Clean: we check the snapshot's hash, drop invalid dates and remove text SDCI adds "
         "after the outcome. Target: days from acceptance to issue, for permits that were issued, split by "
         "acceptance date. Features: a three-state cost status plus log cost, the era, and review-path flags; "
         "ZIP filling and pooling of rare categories are fitted on training rows only, and a whitelist rejects "
         "any input not known at acceptance. Selection: backward elimination judged by a paired bootstrap left "
         "10 inputs. The review path matters most: without it MAE gets 7 days worse.")

# ---- 4 Prediction setup and baselines
s = S[4]
set_paras(shape_by_id(s, 967), ["Prediction setup and baselines"])
tbl_shape = shape_by_id(s, 968)
tbl_shape.left, tbl_shape.top = Inches(0.8), Inches(1.3)
tbl = tbl_shape.table
for i, wdt in enumerate((1.3, 3.3, 1.7, 1.7)):
    tbl.columns[i].width = Inches(wdt)
for row in tbl.rows:
    row.height = Inches(0.34)
tbl_shape.width, tbl_shape.height = Inches(8.0), Inches(0.34 * 4)
cells = [
    ["", "Jan 2015 – Jun 2023", "Jul 2023 – Jun 2024", "Jul 2024 – Jun 2025"],
    ["Train", f"{N_TRAIN:,} permits", "", ""],
    ["Validation", "", f"{N_VAL:,}", ""],
    ["Test (once)", "", "", f"{N_TEST:,}"],
]
for r, row in enumerate(cells):
    for c, text in enumerate(row):
        cell = tbl.cell(r, c)
        if cell.text_frame.paragraphs[0].runs or text:
            set_paras(cell, [text], size=11)
add_text(s, 0.8, 3.15, 4.0, 0.35, ["What we predict"], size=15, bold=True, color=BLUE, font=HEAD)
add_text(s, 0.8, 3.5, 4.2, 1.2,
         ["Wait in calendar days, scored by MAE",
          "Plus an 80% interval and same-day chance",
          "Split by date: predict the future from the past"],
         size=12, bullets=True, bullet_color=BLUE, space_after=4)
add_text(s, 5.2, 3.15, 4.2, 0.35, ["Baselines: lookups"], size=15, bold=True, color=OCHRE, font=HEAD)
add_text(s, 5.2, 3.5, 4.2, 1.3,
         [[("B0  ", {"bold": True, "color": OCHRE}), ("training mean", {})],
          [("B1  ", {"bold": True, "color": OCHRE}), ("training median", {})],
          [("B2  ", {"bold": True, "color": OCHRE}), ("median by permit type × use", {})],
          [("B3  ", {"bold": True, "color": OCHRE}), ("B2 × review path, the app's “similar permits”", {})]],
         size=12, space_after=4)
notes(s, "(1:20) Now the model. It's a regression: it predicts how many calendar days pass from acceptance to "
         "issue. We score it by mean absolute error, which just means how many days we're off on average.\n"
         "The user answers six questions: permit type, building use, cost, ZIP, acceptance date and review path. "
         "We turn those into ten inputs, all known on the day the city accepts the application.\n"
         f"We trained on about {round(N_TRAIN, -3):,} past permits from 2015 to mid-2023, using gradient-boosted "
         "trees. When you hit predict, one model gives the typical wait, two more give an 80% range, and a "
         "classifier gives the chance it's issued the same day.\n"
         "Why split by date? Because in real life you predict the future from the past, and waits changed a lot "
         "after 2020. A random split would leak the future and make us look better than we are. So we tuned on "
         "one validation year, ran the test year just once, and dropped anything after June 2025, since those "
         "permits haven't finished yet. The app itself is retrained on train plus validation.\n"
         "The baselines are simple lookups. The best one, B3, is the median wait of similar permits: same type, "
         "use and review path.")

# ---- 5 Models (validation) + test results
s = S[5]
set_paras(shape_by_id(s, 781), ["Boosting wins, but narrowly"])
remove(shape_by_id(s, 782))
remove(shape_by_id(s, 784))
models = [("B0 mean", "B0 training mean"), ("B1 median", "B1 training median"),
          ("B2 type × use", "B2 type x use median"), ("B3 + review path", "B3 type x use x review path median"),
          ("Decision tree", "M3 Decision tree"), ("kNN (k = 400)", "M2 kNN"), ("Ridge", "M1 Ridge"),
          ("Random forest", "M4 Random forest"), ("HGB (chosen)", "M5 HGB")]
cd = CategoryChartData()
cd.categories = [m[0] for m in models]
cd.add_series("Validation MAE (days)", [round(VAL[m[1]], 1) for m in models])
gf = s.shapes.add_chart(XL_CHART_TYPE.BAR_CLUSTERED, Inches(0.55), Inches(1.15), Inches(5.85), Inches(3.05), cd)
ch = gf.chart
style_chart_text(ch, 10)
ch.has_legend = False
ch.has_title = True
ch.chart_title.text_frame.text = "Validation MAE in days (lower is better)"
style_run(ch.chart_title.text_frame.paragraphs[0].runs[0], size=11, bold=True, color=DARK, font=BODY)
plot = ch.plots[0]
plot.gap_width = 35
plot.has_data_labels = True
dl = plot.data_labels
dl.number_format = '0.0'
dl.number_format_is_linked = False
dl.position = XL_LABEL_POSITION.OUTSIDE_END
dl.font.size = Pt(10)
dl.font.color.rgb = DARK
ser = plot.series[0]
for i, (label, _) in enumerate(models):
    pt = ser.points[i]
    pt.format.fill.solid()
    pt.format.fill.fore_color.rgb = GREY if label.startswith("B") else MODEL_BLUE
pt = ser.points[len(models) - 1]
pt.format.fill.fore_color.rgb = BLUE
ca = ch.category_axis
ca.reverse_order = True
ca.tick_labels.font.size = Pt(10)
ca.tick_labels.font.color.rgb = DARK
ca.format.line.color.rgb = GREY
va = ch.value_axis
va.visible = False
va.has_major_gridlines = False
va.minimum_scale = 0
va.maximum_scale = 125

card(s, 6.65, 1.15, 2.75, 2.95)
add_text(s, 6.85, 1.27, 2.4, 0.3, ["Test year, run once"], size=12, bold=True)
stats = [
    (f"{fmt1(PT['HGB']['mae'])} days", f"MAE; B3 lookup {fmt1(PT['B3 type x use x review path median']['mae'])}, "
                                       f"mean {fmt1(PT['B0 training mean']['mae'])}"),
    (f"{fmt1(100 * IV['coverage'])}%", f"inside the 80% interval (mean width {IV['mean_width']:.0f} days)"),
    (f"{SD['roc_auc']:.3f}", "ROC-AUC for same-day issue"),
]
for k, (big, small) in enumerate(stats):
    y = 1.65 + k * 0.84
    add_text(s, 6.85, y, 2.4, 0.42, [big], size=22, bold=True, color=BLUE, font=HEAD)
    add_text(s, 6.85, y + 0.4, 2.4, 0.42, [small], size=10, color=MUTED)
cap = shape_by_id(s, 783)
cap.left, cap.width = Inches(0.8), Inches(8.6)
lo, hi = sorted(-x for x in DIFF_B3["95ci"])
set_paras(cap, [f"On {N_TEST:,} test permits, HGB beats the B3 lookup by {fmt1(-DIFF_B3['mean'])} days "
                f"(95% CI {fmt1(lo)}–{fmt1(hi)}, paired bootstrap)"], size=13)
notes(s, "(0:50) We tried ridge, kNN, a decision tree, random forest and boosting, all tuned on the validation "
         "year. Every model beats every lookup. Boosting is best, a small but real step ahead of random forest.\n"
         f"Then we ran the test year once, with everything fixed: boosting is off by {fmt1(PT['HGB']['mae'])} days "
         f"on average, against {fmt1(PT['B3 type x use x review path median']['mae'])} for B3 and "
         f"{PT['B0 training mean']['mae']:.0f} for the mean. So the gain over B3 is small, "
         f"{fmt1(-DIFF_B3['mean'])} days, but the bootstrap says it's real. The 80% range covers "
         f"{100 * IV['coverage']:.0f}% of test permits, and same-day AUC is {SD['roc_auc']:.2f}.\n"
         "Test error is lower than validation because the test year has fewer very long waits.")

# ---- 6 Limits
s = S[6]
set_paras(shape_by_id(s, 428), ["What the numbers mean, and their limits"])
quads = {
    (429, 430): ("Where it helps", f"Plan review ({SEG['plan_hgb']} vs {SEG['plan_b3']} days) and new "
                                   f"construction ({SEG['new_hgb']} vs {SEG['new_b3']}); for STFI the lookup is as good"),
    (431, 432): ("Long waits", f"Waits over a year are almost always underestimated; only {SEG['long_cov']:.0f}% "
                               "fall inside the interval"),
    (433, 434): ("Optimistic test", "Recent applications are still open; if all of them end late, "
                                          f"coverage drops to {SEG['worst_cov']}%"),
    (435, 436): ("STFI ranges", f"Narrow (median {SEG['stfi_width']} days), but about 1 in 6 STFI permits takes "
                                "longer than the upper end"),
}
for (tid, did), (head, text) in quads.items():
    set_paras(shape_by_id(s, tid), [head], size=15, bold=True)
    d = shape_by_id(s, did)
    set_paras(d, [text], size=11)
    d.height = Inches(1.05)
notes(s, "(0:45) Where the model really helps is plan-review permits and new construction; for STFI permits and "
         "typical remodels the similar-permits lookup is almost as good. Waits over a year cannot be predicted "
         "from what is known at acceptance. The test numbers are a bit optimistic because recent applications "
         "are still open. And STFI ranges are narrow, but about one in six STFI permits takes longer.")

# ---- 7 Demo
s = S[7]
pic = shape_by_id(s, 1019)
_, rid = s.part.get_or_add_image_part(str(SCREENSHOT))
pic._element.blipFill.blip.rEmbed = rid
img_aspect, box_aspect = 800 / 500, Emu(pic.width) / Emu(pic.height)
side = (1 - box_aspect / img_aspect) / 2
pic.crop_left = pic.crop_right = side
pic.crop_top = pic.crop_bottom = 0
set_paras(shape_by_id(s, 1020), ["Live demo"])
set_paras(shape_by_id(s, 1021), ["The core case"])
d = shape_by_id(s, 1022)
d.height = Inches(2.3)
set_paras(d, ["1  Enter the project: $30,000 single-family addition, ZIP 98122",
              "2  Not sure of the review path? See both: STFI 1.5 days (0–18), plan review 89 days (22–358)",
              "3  Check similar past permits and the history tab"], size=12)
for para in d.text_frame.paragraphs:
    para.space_after = Pt(6)
notes(s, "(2:15) Demo, core case: a $30,000 single-family addition in ZIP 98122. Choose 'Not sure' for the "
         "review path: the timeline shows STFI at about a day and a half and plan review at about 89 days with a "
         "wide range. Scroll to similar past permits, then open 'Explore past permits'. "
         "Run: .venv\\Scripts\\streamlit run app\\streamlit_app.py")

# ---- 8 Summary
s = S[8]
set_paras(shape_by_id(s, 752), ["Summary"])
for sid in (765, 769, 773):               # template finance icons; replaced by numbers
    remove(shape_by_id(s, sid))
for k, sid in enumerate((762, 763, 764)):
    c = shape_by_id(s, sid)
    add_text(s, Emu(c.left).inches, Emu(c.top).inches, Emu(c.width).inches, Emu(c.height).inches,
             [str(k + 1)], size=24, bold=True, color=WHITE, font=HEAD, align=PP_ALIGN.CENTER,
             anchor=MSO_ANCHOR.MIDDLE)
columns = [   # (heading, text, big number, caption) per column
    ((756, 753, 761), "Data", "Only facts known at acceptance; an era feature for the 2020 break; "
                              "blank cost ≠ $0",
     "10 inputs", "all known at acceptance"),
    ((754, 755, 760), "Model", "Gradient boosting with absolute-error loss beats every model and lookup; "
                               "test run once",
     f"{fmt1(PT['HGB']['mae'])} days", f"test MAE (B3 lookup {fmt1(PT['B3 type x use x review path median']['mae'])})"),
    ((757, 758, 759), "App", "Typical wait, 80% range, same-day chance and similar permits; "
                             "helps most for plan review",
     f"{fmt1(100 * IV['coverage'])}%", "test permits inside the 80% range"),
]
for (hid, did, nid), head, text, big, small in columns:
    for sid in (hid, did, nid):           # widen each column a little, keeping its centre
        sh = shape_by_id(s, sid)
        sh.left, sh.width = sh.left - Inches(0.1), sh.width + Inches(0.2)
    set_paras(shape_by_id(s, hid), [head], size=16, bold=True)
    set_paras(shape_by_id(s, did), [text], size=11)
    num = shape_by_id(s, nid)
    set_paras(num, [big], size=22)
    add_text(s, Emu(num.left).inches, Emu(num.top + num.height).inches, Emu(num.width).inches, 0.4,
             [small], size=10, color=MUTED, align=PP_ALIGN.CENTER)
notes(s, "(0:20) To sum up. Data: we only use what is known when SDCI accepts the application, handle the "
         "2020 break with an era feature, and treat a blank cost as not recorded. Model: gradient boosting beats "
         "every model and lookup, with a test MAE of 52.7 days. App: a homeowner gets a typical wait, an 80% "
         "range that held for 84% of test permits, the same-day chance and similar past permits.")

# ---- 9 Thanks (kept for Slidesgo attribution; credits text is in its layout)
s = S[9]
set_paras(shape_by_id(s, 1091), ["Questions?",
                                 [("Shuhuan Ye · Junzhe Xu · Qi Zhou · Songze Zhu",
                                   {"size": 14, "bold": False, "color": DARK})]])
for sid in (1092, 1093, 1094, 1095, 1096, 1097, 1102):
    remove(shape_by_id(s, sid))
notes(s, "Thank you. Happy to take questions.")

prs.save(OUT)
print(f"saved {OUT} ({len(prs.slides)} slides)")

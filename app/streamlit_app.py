"""Seattle Permit Planner: Streamlit app (phase 5).

Run from the project folder:
    .venv\\Scripts\\streamlit run app\\streamlit_app.py

Two tabs, as in the proposal's app walkthrough:
* Estimate: form -> the estimate as a headline (typical issue date and 80% range) with the permit
  timeline, then one card per review path: model numbers, review rounds (plan review), similar past
  permits with their wait distribution.
* Explore past permits: filters (by default the project in the form) -> wait bands, yearly medians
  and counts, the permits themselves.
Below both: data date, sample counts, source and limits. Model evaluation tables belong in the
slides and the report, not in the app. Logic lives in app/planner.py; this file only lays out the
page. Theme colors and fonts are in .streamlit/config.toml; the page's own styles are in CSS below.
"""
from datetime import date, datetime
from html import escape
from zoneinfo import ZoneInfo

import altair as alt
import pandas as pd
import streamlit as st

import planner as P

st.set_page_config(page_title="Seattle Permit Planner", page_icon="🏠", layout="wide")

# Chart colors: dataviz reference palette slots 1-2, validated for color-vision deficiency on white.
# Color follows the review path everywhere (plan review blue, STFI orange).
PATH_COLORS = {"plan review": "#2a78d6", "STFI": "#eb6834", "not stated": "#898781"}
PATH_SHORT = {"plan review": "Plan review", "STFI": "STFI", "not stated": "Not stated"}
ALL_COLOR = PATH_COLORS["plan review"]          # single-series charts in Explore
INK, MUTED, GRID = "#17212b", "#5d6670", "#ebe9e3"

# Page styles. Colors repeat .streamlit/config.toml (paper background, white cards, Seattle-blue
# accent); headings use Source Serif, which Streamlit ships, so nothing is loaded from the web.
CSS = """
<style>
:root {--ink: #17212b; --muted: #5d6670; --line: #e4e1d9; --soft-line: #efede7; --tile: #f8f7f3;
       --accent: #1c5cab; --serif: "Source Serif", Georgia, "Times New Roman", serif;}
.block-container {padding-top: 4.25rem; padding-bottom: 2.5rem; max-width: 1240px;}

/* Masthead */
.masthead {display: grid; grid-template-columns: minmax(0, 1fr) auto; gap: 1.25rem 3rem; align-items: end;
           padding: 0.25rem 0 1.35rem; border-bottom: 1px solid var(--line);}
.eyebrow {display: flex; align-items: center; gap: 0.55rem; font-size: 0.76rem; font-weight: 700;
          letter-spacing: 0.08em; text-transform: uppercase; color: var(--accent); margin: 0 0 0.55rem;}
.mark {width: 1.7rem; height: 1.7rem; border-radius: 0.5rem; flex: none; display: inline-block;
       background: var(--accent) center / 15px 15px no-repeat url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='white' stroke-width='2.2' stroke-linecap='round' stroke-linejoin='round'%3E%3Cpath d='M3 10.5 12 3l9 7.5'/%3E%3Cpath d='M5 9.5V20h14V9.5'/%3E%3Cpath d='M10 20v-5h4v5'/%3E%3C/svg%3E");}
.mast-title {font-family: var(--serif); font-size: 2.7rem; font-weight: 600; line-height: 1.08;
             letter-spacing: -0.015em; color: var(--ink); margin: 0 0 0.6rem;}
.mast-lead {font-size: 1.08rem; line-height: 1.55; color: var(--muted); max-width: 41rem; margin: 0;}
dl.facts {display: flex; gap: 2.4rem; margin: 0; padding: 0 0 0.2rem !important;}
.fact dt {font-size: 0.78rem; font-weight: 600; color: var(--muted); margin: 0 0 0.15rem;}
.fact dd {margin: 0; font-size: 1.3rem; font-weight: 650; color: var(--ink); line-height: 1.2; white-space: nowrap;}
.fact .sub {display: block; font-size: 0.8rem; font-weight: 400; color: var(--muted); margin-top: 0.1rem;}
@media (max-width: 900px) {.masthead {grid-template-columns: 1fr;} .mast-title {font-size: 2.15rem;}
                           dl.facts {gap: 1.6rem; flex-wrap: wrap;}}

/* Tabs */
[data-testid="stTabs"] [role="tablist"] {gap: 1.9rem;}
[data-testid="stTab"] {padding: 0.7rem 0 0.65rem; background: transparent;}
[data-testid="stTab"] p {font-size: 1.03rem; font-weight: 600; color: var(--muted);}
[data-testid="stTab"][aria-selected="true"] p {color: var(--ink);}

/* Cards */
div[class*="st-key-card"] {background: #ffffff; border: 1px solid var(--line); border-radius: 1rem;
                           padding: 1.35rem 1.5rem 1.45rem;
                           box-shadow: 0 1px 2px rgba(23, 33, 43, 0.04), 0 8px 24px -16px rgba(23, 33, 43, 0.16);}
@media (max-width: 640px) {div[class*="st-key-card"] {padding: 1.05rem 1rem 1.15rem;}
                           [data-testid="stHorizontalBlock"] {gap: 1rem !important;}}
.section-head {font-family: var(--serif); font-size: 1.32rem; font-weight: 600; line-height: 1.25;
               color: var(--ink); margin: 0 0 0.3rem;}
.section-sub {font-size: 0.95rem; line-height: 1.55; color: var(--muted); margin: 0 0 0.35rem;}
.path-head {display: flex; align-items: center; gap: 0.6rem; font-family: var(--serif); font-size: 1.5rem;
            font-weight: 600; color: var(--ink); line-height: 1.2; margin: 0;}
.path-tag {width: 0.75rem; height: 0.75rem; border-radius: 3px; flex: none; display: inline-block;}
.path-sub {font-size: 0.92rem; color: var(--muted); margin: 0.2rem 0 0.35rem 1.35rem;}
.note {border-left: 3px solid var(--line); padding: 0.1rem 0 0.1rem 0.85rem; margin: 0.35rem 0 0;
       font-size: 0.9rem; line-height: 1.55; color: var(--muted);}

/* The estimate, as a headline */
.answer-title {font-family: var(--serif); font-size: 2rem; font-weight: 500; line-height: 1.2;
               letter-spacing: -0.01em; color: var(--ink); margin: 0 0 0.45rem;}
.answer-title strong {font-weight: 700;}
.answer-sub {font-size: 1rem; line-height: 1.55; color: var(--muted); margin: 0;}
.answer-sub b {font-weight: 600; color: var(--ink);}
.scenarios {display: grid; grid-template-columns: repeat(auto-fit, minmax(15rem, 1fr)); gap: 0.75rem; margin: 0.8rem 0 0;}
.scen {display: flex; gap: 0.7rem; align-items: flex-start; background: var(--tile); border: 1px solid var(--soft-line);
       border-radius: 0.8rem; padding: 0.8rem 1rem;}
.scen .path-tag {margin-top: 0.35rem;}
.scen-name {font-size: 0.85rem; font-weight: 600; color: var(--muted);}
.scen-date {font-family: var(--serif); font-size: 1.35rem; color: var(--ink); line-height: 1.3;}
.scen-date strong {font-weight: 700;}
.scen-meta {font-size: 0.88rem; color: var(--muted); margin-top: 0.1rem;}
.answer-note {font-size: 0.9rem; line-height: 1.55; color: var(--muted); margin: 0.8rem 0 0;}

/* Stat tiles (st.metric inside cards) */
div[class*="st-key-card"] [data-testid="stMetric"] {background: var(--tile); border: 1px solid var(--soft-line);
                                                    border-radius: 0.8rem; padding: 0.8rem 1rem 0.85rem;}
[data-testid="stMetricLabel"] p {font-size: 0.84rem; font-weight: 600; color: var(--muted);}
/* On phones the stacked tiles become compact rows: label on the left, number on the right. */
@media (max-width: 640px) {
  div[class*="st-key-card"] [data-testid="stMetric"] {padding: 0.55rem 0.9rem;}
  div[class*="st-key-card"] [data-testid="stMetric"] > div {display: flex; align-items: center;
                                                           justify-content: space-between; gap: 0.75rem;}
  div[class*="st-key-card"] [data-testid="stMetricValue"] {font-size: 1.45rem;}
}

/* Review rounds: a table with one bar per row */
.rtable {width: 100%; border-collapse: collapse; border: 0; font-size: 0.95rem; margin: 0.5rem 0 0.35rem;}
.rtable tr, .rtable th, .rtable td {border: 0; background: transparent;}
.rtable th {text-align: left; font-size: 0.78rem; font-weight: 600; color: var(--muted); padding: 0 0.9rem 0.5rem 0;
            border-bottom: 1px solid var(--line);}
.rtable td {padding: 0.62rem 0.9rem 0.62rem 0; border-bottom: 1px solid var(--soft-line); color: var(--ink);
            vertical-align: middle;}
.rtable tr:last-child td {border-bottom: 0;}
.rtable .lab {font-weight: 600; white-space: nowrap;}
.rtable .share {display: flex; align-items: center; gap: 0.65rem; min-width: 10rem;}
.rtable .track {flex: 1; height: 8px; border-radius: 4px; background: #e8f0fb;}
.rtable .fill {height: 8px; border-radius: 0 4px 4px 0; background: #2a78d6;}
.rtable .pct {width: 2.6rem; text-align: right; color: var(--muted); font-variant-numeric: tabular-nums;}
.rtable .typ {font-weight: 600; white-space: nowrap;}
.rtable .half {color: var(--muted); white-space: nowrap;}
.rtable th {white-space: nowrap;}
@media (max-width: 640px) {.rtable .track, .rtable .wide {display: none;} .rtable .share {min-width: 0;}
                           .rtable {font-size: 0.88rem;} .rtable td, .rtable th {padding-right: 0.6rem;}}

/* Similar permits: label / value rows */
dl.stats {margin: 0.2rem 0 0; padding: 0 !important;}
.stats div {display: flex; justify-content: space-between; align-items: baseline; gap: 1rem; padding: 0.55rem 0;
            border-bottom: 1px solid var(--soft-line);}
.stats div:last-child {border-bottom: 0;}
.stats dt {font-size: 0.93rem; color: var(--muted);}
.stats dt span {display: block; font-size: 0.8rem;}
.stats dd {margin: 0; font-size: 1rem; font-weight: 600; color: var(--ink); text-align: right; white-space: nowrap;}
.stats .lead dd {font-size: 1.25rem;}

/* Streamlit pieces */
/* Streamlit fades captions to 60% opacity; full opacity keeps the gray at about 5.8:1 contrast on white. */
[data-testid="stCaptionContainer"] {opacity: 1;}
[data-testid="stCaptionContainer"], [data-testid="stCaptionContainer"] p {color: var(--muted) !important;
                                                                          font-size: 0.87rem; line-height: 1.55;}
[data-testid="stWidgetLabel"] p {font-weight: 600;}
[data-testid="stExpander"] details {border: 1px solid var(--line); border-radius: 0.8rem; background: #ffffff;}
[data-testid="stExpander"] summary p {font-weight: 600;}
hr {border-color: var(--line) !important;}

/* Footer */
.footer {display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 1.25rem 2.5rem;
         border-top: 1px solid var(--line); padding-top: 1.3rem; margin-top: 0.5rem;}
.footer .f-head {font-size: 0.76rem; font-weight: 700; letter-spacing: 0.08em; text-transform: uppercase;
                 color: var(--muted); margin-bottom: 0.35rem;}
.footer p {font-size: 0.86rem; line-height: 1.55; color: var(--muted); margin: 0;}
@media (max-width: 900px) {.footer {grid-template-columns: 1fr;}}
</style>
"""

# ---------------------------------------------------------------- cached loads (read-only)
@st.cache_resource(show_spinner="Loading the model...")
def model():
    return P.load_model()


@st.cache_resource(show_spinner="Loading past permits...")
def history():
    return P.load_history()


@st.cache_resource
def counts():
    return P.training_counts(history(), model())


@st.cache_resource
def report():
    return P.test_report()


pct = P.fmt_pct


def month_year(iso: str) -> str:
    d = date.fromisoformat(iso)
    return f"{d:%b} {d.year}"


def last_month(iso_end: str) -> str:
    """'2025-07-01' (exclusive end) -> 'Jun 2025'."""
    d = date.fromisoformat(iso_end)
    m = d.month - 1 or 12
    return f"{date(d.year if d.month > 1 else d.year - 1, m, 1):%b %Y}"


bundle, hist, train_counts, rep = model(), history(), counts(), report()
win = P.windows(bundle)
opts = P.form_options(bundle, train_counts)
recent_text = f"{month_year(win['recent'][0])} to {last_month(win['recent'][1])}"
data_date = P.fmt_date(date.fromisoformat(win["data_date"]))

st.html(CSS)
st.html(f"""
<div class="masthead">
  <div>
    <div class="eyebrow"><span class="mark" aria-hidden="true"></span>Seattle building permits</div>
    <div class="mast-title" role="heading" aria-level="1">Seattle Permit Planner</div>
    <p class="mast-lead">How long a building permit may take, from the day SDCI accepts your complete application
    to the day the permit is issued &mdash; so you can plan a flexible start date with your contractor.
    An estimate, not a promised date.</p>
  </div>
  <dl class="facts">
    <div class="fact"><dt>Past applications</dt><dd>{len(hist):,}</dd>
      <span class="sub">{month_year(win['history'][0])} to {last_month(win['history'][1])}</span></div>
    <div class="fact"><dt>Data updated</dt><dd>{data_date}</dd><span class="sub">City of Seattle open data</span></div>
  </dl>
</div>""")

tab_est, tab_hist = st.tabs(["Estimate", "Explore past permits"])


# ---------------------------------------------------------------- charts
def on_card(chart):
    """White background (the cards are white) and no frame around the plot area."""
    return chart.properties(background="#ffffff").configure_view(strokeWidth=0)


def path_color_scale():
    return alt.Scale(domain=list(PATH_COLORS), range=list(PATH_COLORS.values()))


def timeline_chart(tl: pd.DataFrame, accepted: date) -> alt.LayerChart:
    """80% range of the issue date as a bar, the typical issue date as a labeled dot, acceptance as a dashed rule."""
    d = tl.assign(Label=tl["path"].map(PATH_SHORT))
    height = 70 + 58 * len(d)
    tips = [alt.Tooltip("Path:N", title="Review path"),
            alt.Tooltip("Typical:T", title="Typical issue date", format="%b %d, %Y"),
            alt.Tooltip("Typical wait:N"),
            alt.Tooltip("Lower:T", title="80% range from", format="%b %d, %Y"),
            alt.Tooltip("Upper:T", title="80% range to", format="%b %d, %Y"),
            alt.Tooltip("Range:N", title="80% range")]
    y = alt.Y("Label:N", sort=list(d["Label"]), title=None,
              axis=alt.Axis(labelFontSize=13, labelFontWeight=600, labelColor=INK, labelPadding=12, ticks=False,
                            domain=False))
    base = alt.Chart(d).encode(y=y)
    bar = base.mark_bar(size=16, cornerRadius=8).encode(
        x=alt.X("Lower:T", title=None, axis=alt.Axis(gridColor=GRID, labelColor=MUTED, domain=False, tickColor=GRID,
                                                      labelFontSize=12, format="%b %Y", tickCount=6, labelPadding=8)),
        x2="Upper:T", color=alt.Color("path:N", scale=path_color_scale(), legend=None), tooltip=tips)
    dot = base.mark_point(filled=True, size=190, color=INK, stroke="#ffffff", strokeWidth=2.5, opacity=1).encode(
        x="Typical:T", tooltip=tips)
    # Label to the upper right of the dot, so a dot right next to the acceptance rule keeps it readable.
    typical = base.mark_text(align="left", dx=7, dy=-15, fontSize=12, fontWeight=600, color=INK).encode(
        x="Typical:T", text=alt.Text("Typical:T", format="%b %-d"))
    # The acceptance date is named in the caption below the chart: a label here would collide with
    # the typical-date label of a short STFI wait, which sits right next to the rule.
    rule = alt.Chart(pd.DataFrame({"Accepted": [pd.Timestamp(accepted)]})).mark_rule(
        color=MUTED, strokeDash=[4, 3], strokeWidth=1.5).encode(x="Accepted:T")
    return on_card((bar + rule + dot + typical).properties(height=height))


def band_chart(bands: pd.DataFrame, color: str, highlight=None, height: int = 230) -> alt.Chart:
    """Share of issued permits per wait band; the band holding `highlight` is drawn darker."""
    data = bands.assign(Mark=bands["Wait"].eq(highlight) if highlight else True)
    opacity = alt.condition("datum.Mark", alt.value(1.0), alt.value(0.38)) if highlight else alt.value(1.0)
    return alt.Chart(data).mark_bar(size=16, cornerRadiusEnd=4, color=color).encode(
        y=alt.Y("Wait:N", sort=list(bands["Wait"]), title=None,
                axis=alt.Axis(labelColor=INK, ticks=False, domain=False, labelFontSize=12, labelOverlap=False,
                              labelPadding=8)),
        x=alt.X("Share:Q", title="Share of issued permits",
                axis=alt.Axis(format="%", gridColor=GRID, labelColor=MUTED, domain=False, tickColor=GRID, tickCount=5,
                              titleColor=MUTED, titleFontWeight="normal", titlePadding=10)),
        opacity=opacity,
        tooltip=["Wait", alt.Tooltip("Permits:Q", format=","), alt.Tooltip("Share:Q", format=".1%")],
    ).properties(height=height)


# ---------------------------------------------------------------- Estimate
STFI_ABOVE = P.interval_row(rep, "path", "STFI")["above_upper"]
LONG_COVER = P.interval_row(rep, "wait_band", ">365")["coverage"]
PATH_NOTES = {
    "STFI": (f"STFI ranges are narrow, but in the test year about {pct(STFI_ABOVE)} of STFI permits "
             f"(roughly 1 in {round(1 / STFI_ABOVE)}) took longer than the upper end."),
    "plan review": ("Plan-review ranges are wide because these waits really do vary a lot. Very long waits are "
                    f"hard to foresee: of test permits that took over a year, only {pct(LONG_COVER)} were "
                    "inside their range; the rest took longer."),
}
PATH_CAPTIONS = {
    "plan review": "Plans are reviewed before the permit is issued; the usual path for larger work.",
    "STFI": "Small projects that meet SDCI's criteria (Tip 316); the work is checked at inspection instead of "
            "plan review.",
    P.NOT_SURE: "Shows both.",
}


def when(accepted: date, days: float) -> str:
    return P.fmt_date(P.issue_date(accepted, days))


def span(accepted: date, lo: float, hi: float) -> str:
    """'Dec 2 – Dec 20, 2026', or 'Dec 24, 2026 – Nov 25, 2027' across a year end."""
    a, b = P.issue_date(accepted, lo), P.issue_date(accepted, hi)
    first = f"{a:%b} {a.day}" if a.year == b.year else P.fmt_date(a)
    return f"{first} – {P.fmt_date(b)}"


def answer_html(shown: dict, accepted: date, shares_note: str) -> str:
    """The estimate as a headline: one sentence for one review path, one tile per path for "not sure"."""
    if len(shown) == 1:
        sc, e = next(iter(shown.items()))
        body = (f'<div class="eyebrow">Your estimate &middot; {PATH_SHORT[sc]}</div>'
                f'<div class="answer-title">Typically issued around <strong>{when(accepted, e["pred_days"])}</strong>'
                f'</div><p class="answer-sub">{P.fmt_days(e["pred_days"])} after SDCI accepts the application on '
                f'{P.fmt_date(accepted)}. 80% range: <b>{span(accepted, e["lower"], e["upper"])}</b>.</p>')
    else:
        tiles = "".join(
            f'<div class="scen"><span class="path-tag" style="background:{PATH_COLORS[sc]}"></span><div>'
            f'<div class="scen-name">{PATH_SHORT[sc]}</div>'
            f'<div class="scen-date">around <strong>{when(accepted, e["pred_days"])}</strong></div>'
            f'<div class="scen-meta">{P.fmt_days(e["pred_days"])} &middot; 80% range '
            f'{span(accepted, e["lower"], e["upper"])}</div></div></div>' for sc, e in shown.items())
        body = ('<div class="eyebrow">Your estimate &middot; two scenarios</div>'
                '<div class="answer-title">It depends on the review path</div>'
                f'<p class="answer-sub">If SDCI accepts the application on {P.fmt_date(accepted)}:</p>'
                f'<div class="scenarios">{tiles}</div>')
    if shares_note:
        body += f'<p class="answer-note">{shares_note}</p>'
    return body


def show_model_estimate(e, n_train, path):
    if e is None:
        st.warning(f"The model saw only {n_train} past permits of this type, use and review path "
                   f"(it needs at least {P.MIN_LEVEL}), so it gives no estimate. Use the similar permits below "
                   "as a rough guide.")
        return
    c1, c2, c3 = st.columns(3)
    c1.metric("Typical wait", P.fmt_days(e["pred_days"]),
              help="The model's median estimate: about half of permits like this take longer.")
    c2.metric("80% range (days)", f"{e['lower']:,}–{e['upper']:,}",
              help="About 8 in 10 permits like this were issued within this range in the test year.")
    c3.metric("Same-day issue", pct(e["p_same_day"]),
              help="Chance the permit is issued on the day the application is accepted.")
    if e["cost_used"] is not None:
        st.caption(f"Cost not given: the estimate uses ${e['cost_used']:,.0f}, the typical cost of past permits "
                   "of this type and use, so it is coarser than with your own figure.")
    st.html(f'<p class="note">{PATH_NOTES[path]}</p>')


def rounds_table(cells: list) -> str:
    """HTML table: rounds, share (bar + percent), typical wait, middle half. One line, so Markdown keeps it."""
    top = max(c["share_value"] for c in cells) or 1
    rows = "".join(
        f'<tr><td class="lab">{c["rounds"]}</td>'
        f'<td><div class="share"><div class="track"><div class="fill" style="width:{100 * c["share_value"] / top:.1f}%">'
        f'</div></div><span class="pct">{c["share"]}</span></div></td>'
        f'<td class="typ">{c["typical"]}</td><td class="half">{c["half"]}</td></tr>' for c in cells)
    return ('<table class="rtable"><thead><tr><th>Rounds<span class="wide"> of review</span></th>'
            '<th>Share<span class="wide"> of projects</span></th><th>Typical<span class="wide"> wait</span></th>'
            f'<th>Middle half</th></tr></thead><tbody>{rows}</tbody></table>')


def show_rounds(s):
    """Split the wide plan-review range by the number of review rounds similar projects needed."""
    rs = P.round_scenarios(s["issued"])
    if not rs["enough"]:
        return
    st.divider()
    st.html('<div class="section-head">Why the range is wide: rounds of review</div>'
            '<p class="section-sub">In plan review, SDCI checks the plans, sends corrections, and checks them again '
            'after you resubmit. Among similar plan-review projects, the number of rounds made most of the '
            'difference.</p>')
    st.markdown(rounds_table(P.round_cells(rs)), unsafe_allow_html=True)
    note = f"Based on the {rs['n']:,} of {rs['total']:,} similar projects with a recorded number of rounds."
    if rs["covered"] < 0.9:
        note += " That is only " + pct(rs["covered"]) + ", so treat the shares as rough."
    st.caption(note + " You won't know the number of rounds when you apply, so the model's estimate does not use "
               "it; this only shows what happened to similar past projects. Bigger or more complex projects tend "
               "to need more rounds, and much of the time is spent on the applicant's side making corrections, so "
               "complete drawings and quick answers to correction notices can save a round.")


def stats_html(w: dict, o: dict) -> str:
    rows = [("lead", "Median wait", P.fmt_days(w["median"])),
            ("", "Middle half of them", P.fmt_range(w["p25"], w["p75"])),
            ("", "8 in 10 of them", P.fmt_range(w["p10"], w["p90"])),
            ("", "Issued the same day", pct(w["same_day"])),
            ("", f"Never issued<span>of {o['n']:,} applications: withdrawn, canceled or expired</span>",
             pct(o["terminated"])),
            ("", f"Still in review<span>on {data_date}</span>", pct(o["open"]))]
    return '<dl class="stats">' + "".join(f'<div class="{cls}"><dt>{label}</dt><dd>{value}</dd></div>'
                                          for cls, label, value in rows) + "</dl>"


def show_similar(s, cost, zip_code, path, e):
    w, o = s["waits"], s["outcomes"]
    st.html('<div class="section-head">Similar past permits</div>')
    if w["n"] == 0:
        st.info(f"No issued permits of this type were accepted {recent_text}.")
        return
    st.caption(f"{w['n']:,} issued projects accepted {recent_text}, matched on {s['level']}. "
               "Each project (same address, same day) is counted once. These are historical ranges, "
               "separate from the model's 80% range.")
    if not s["enough"]:
        st.warning(f"Only {w['n']} similar permits: treat these numbers as rough.")
    left, right = st.columns([5, 6], gap="large")
    with left:
        st.html(stats_html(w, o))
    with right:
        highlight = P.wait_band(e["pred_days"]) if e else None
        st.altair_chart(on_card(band_chart(P.band_table(s["issued"]), PATH_COLORS[path], highlight, height=270)),
                        width="stretch")
        if highlight:
            st.caption(f"Darker bar: where the model's typical wait ({P.fmt_days(e['pred_days'])}) falls.")
    with st.expander("Show 20 similar permits (same ZIP and closest cost first)"):
        st.dataframe(P.example_rows(s["issued"], cost, zip_code), hide_index=True,
                     column_config={"Accepted": st.column_config.DateColumn(format="YYYY-MM-DD"),
                                    "Issued": st.column_config.DateColumn(format="YYYY-MM-DD"),
                                    "Wait (days)": st.column_config.NumberColumn(format="%d"),
                                    "Est. cost ($)": st.column_config.NumberColumn(format="localized"),
                                    "Description": st.column_config.TextColumn(width="large")})


with tab_est:
    form_col, out_col = st.columns([1, 2.15], gap="large")
    with form_col:
        with st.container(key="card_form"):
            st.html('<div class="section-head">Your project</div>'
                    '<p class="section-sub">Fill in what you know; the estimate updates as you go.</p>')
            ptype = st.selectbox("Permit type", opts["types"],
                                 help="Addition/Alteration covers most remodels (kitchen, bathroom, basement, deck). "
                                      "New is a new building; Demolition removes one.")
            pclass = st.selectbox("Building use", opts["classes"],
                                  help="What the building is used for. Houses and duplexes are Single Family/Duplex.")
            cost_unknown = st.checkbox("I don't know the cost yet")
            cost_value = st.number_input("Estimated project cost ($)", min_value=0, max_value=1_000_000_000,
                                         value=30_000, step=1_000, disabled=cost_unknown,
                                         help="Value of the work (labor and materials), as you would enter it on "
                                              "the SDCI application.")
            cost = None if cost_unknown else float(cost_value)
            zip_code = st.selectbox("ZIP code", opts["zips"], index=opts["zips"].index("98122"),
                                    help="Seattle ZIP codes with at least 30 past permits in the training data.")
            # Today in Seattle, not in the server's time zone (hosted servers usually run on UTC, which is
            # already tomorrow on a Seattle evening).
            today = datetime.now(ZoneInfo("America/Los_Angeles")).date()
            accepted = st.date_input("Expected acceptance date", value=today, min_value=date(2024, 1, 1),
                                     max_value=date(2028, 12, 31),
                                     help="The day SDCI accepts the application as complete. Pre-screening and "
                                          "fixing an incomplete submittal come before this and are not counted.")
            path = st.radio("Review path", P.FORM_PATHS,
                            format_func=lambda p: "Not sure" if p == P.NOT_SURE else P.PATH_LABELS[p],
                            captions=[PATH_CAPTIONS[p] for p in P.FORM_PATHS])

    with out_col:
        scenarios = ["STFI", "plan review"] if path == P.NOT_SURE else [path]
        n_train = {sc: int(train_counts.get((ptype, pclass, sc), 0)) for sc in scenarios}
        ests = {sc: (P.estimate(bundle, ptype, pclass, cost, zip_code, accepted, sc)
                     if n_train[sc] >= P.MIN_LEVEL else None) for sc in scenarios}

        shares_note = ""
        if path == P.NOT_SURE:
            sh = P.path_shares(hist, bundle, ptype, pclass)
            if sh["n"]:
                shares_note = (f"Of {sh['n']:,} similar issued projects ({escape(ptype)}, {escape(pclass)}, accepted "
                               f"{recent_text}), {pct(sh['STFI'])} went through STFI and {pct(sh['plan review'])} "
                               f"through plan review ({pct(sh['not stated'])} did not say). STFI has eligibility "
                               "criteria; SDCI Tip 316 lists them, and they were expanded in November 2026.")

        shown = {sc: e for sc, e in ests.items() if e is not None}
        if shown:
            with st.container(key="card_timeline"):
                st.html(answer_html(shown, accepted, shares_note))
                st.altair_chart(timeline_chart(P.timeline_table(accepted, shown), accepted), width="stretch")
                st.caption("Bar: 80% range of the issue date. Dot: typical issue date. "
                           f"Dashed line: the day SDCI accepts the application ({P.fmt_date(accepted)}).")
        elif shares_note:
            st.info(shares_note)

        for sc in scenarios:   # stacked, not side by side, so the numbers stay readable on narrow screens
            with st.container(key=f"card_{sc.replace(' ', '_')}"):
                st.html(f'<div class="path-head"><span class="path-tag" style="background:{PATH_COLORS[sc]}">'
                        f'</span>{P.PATH_LABELS[sc]}</div><p class="path-sub">{PATH_CAPTIONS[sc]}</p>')
                similar = P.similar_permits(hist, bundle, ptype, pclass, sc)
                show_model_estimate(ests[sc], n_train[sc], sc)
                if sc == "plan review":
                    show_rounds(similar)
                st.divider()
                show_similar(similar, cost, zip_code, sc, ests[sc])

        with st.expander("How to read these numbers"):
            st.markdown(
                "- The clock starts when SDCI accepts a **complete** application. Pre-screening and fixing an "
                "incomplete submittal come first, so the whole process takes longer than shown.\n"
                "- The wait includes time you spend on corrections and paying fees, not only City review time.\n"
                "- The **model estimate** uses permit type, building use, cost, ZIP, the year and the review path. "
                "The **similar permits** are a plain lookup of past permits with the same type, use and review "
                "path. For typical home remodels the two are close; the model helps most for new construction "
                "and other plan-review permits.\n"
                f"- The model learned from permits accepted {month_year(win['point_fit'][0])} to "
                f"{last_month(win['point_fit'][1])}. Any later date is treated like 2024, so the date you pick "
                "mainly sets the calendar dates shown.\n"
                "- The STFI criteria were expanded in November 2026, so future STFI permits may differ from past ones.")


# ---------------------------------------------------------------- Explore past permits
ALL = "All"


def choice(label, values, key, mine, locked, fmt=None):
    """Filter selectbox. Locked: shows the project's own value (the key includes it, so a change in the
    form shows up here). Unlocked: free choice, starting from the project's value."""
    options = [ALL] + list(values)
    index = options.index(mine) if mine in options else 0
    v = st.selectbox(label, options, index=index, format_func=fmt or str, disabled=locked,
                     key=f"{key}_mine_{mine}" if locked else f"{key}_any")
    return None if v == ALL else v


with tab_hist:
    mine = {"type": ptype, "class": pclass, "zip": zip_code, "band": P.cost_band_of(cost),
            "path": None if path == P.NOT_SURE else path}
    with st.container(key="card_filters"):
        st.html('<div class="section-head">Past permits</div>'
                f'<p class="section-sub">Every application SDCI accepted from {month_year(win["history"][0])} to '
                f'{last_month(win["history"][1])}, with how long it took.</p>')
        match = st.toggle("Match the project in the Estimate tab", value=True, key="h_match",
                          help="On: type, use, review path, cost band and ZIP follow the form. Off: pick any filters.")
        f1, f2, f3 = st.columns(3)
        with f1:
            h_type = choice("Permit type", hist["PermitType"].value_counts().index, "h_type", mine["type"], match)
            h_band = choice("Cost band", P.COST_ORDER, "h_band", mine["band"], match)
        with f2:
            h_class = choice("Building use", hist["PermitClass"].value_counts().index, "h_class", mine["class"], match)
            h_zip = choice("ZIP code", sorted(hist["zip_raw"].dropna().unique()), "h_zip", mine["zip"], match)
        with f3:
            h_path = choice("Review path", list(P.PATH_LABELS), "h_path", mine["path"], match,
                            fmt=lambda p: P.PATH_LABELS.get(p, p))
            years = st.slider("Years accepted", 2015, 2025, (2021, 2025), key="h_years",
                              help="2025 covers January to June only.")
        st.caption("Each project (same address, same day) is counted once. Later applications are left out because "
                   "many are not issued yet, which would make waits look shorter than they are.")

    apps = P.filter_history(hist, h_type, h_class, h_path, h_band, h_zip, years)
    issued = apps[apps["Outcome"].eq("issued")]
    if len(issued) == 0:
        st.info("No issued permits match these filters. "
                + ("Turn off “Match the project” or widen the years." if match else "Widen the filters or the years."))
    else:
        w, o = P.wait_summary(issued["wait_days"]), P.outcome_shares(apps)
        with st.container(key="card_summary"):
            m = st.columns(5)
            m[0].metric("Applications", f"{o['n']:,}")
            m[1].metric("Median wait", P.fmt_days(w["median"]))
            m[2].metric("Middle half (days)", f"{w['p25']:,.0f}–{w['p75']:,.0f}",
                        help="A quarter of permits were faster than this range and a quarter slower.")
            m[3].metric("Issued same day", pct(w["same_day"]))
            m[4].metric("Not issued", pct(o["terminated"] + o["open"]),
                        help=f"Never issued: {pct(o['terminated'])}; still in review on {data_date}: {pct(o['open'])}.")
            if len(issued) < P.MIN_LEVEL:
                st.warning(f"Only {len(issued)} issued permits match: treat these numbers as rough.")

        with st.container(key="card_bands"):
            st.html('<div class="section-head">How long issued permits took</div>')
            bands = P.band_table(issued)
            c_chart, c_table = st.columns([3, 2], gap="large")
            with c_chart:
                st.altair_chart(on_card(band_chart(bands, ALL_COLOR, height=300)), width="stretch")
            with c_table:
                st.dataframe(bands[["Wait", "Permits"]].assign(**{"Share (%)": 100 * bands["Share"]}),
                             hide_index=True, column_config={"Share (%)": st.column_config.NumberColumn(format="%.1f")})

        yt = P.yearly_table(P.filter_history(hist, h_type, h_class, h_path, h_band, h_zip, None))
        if len(yt):
            with st.container(key="card_years"):
                st.html('<div class="section-head">Waits by year</div>')
                st.caption("Same filters except the years. Waits got longer from 2020 on. 2025 covers January to "
                           "June, and some long waits from recent years are still in review, so the latest years "
                           "look a little shorter than they will end up.")
                per_year = int(yt["Issued"].median())
                if per_year < P.MIN_LEVEL:
                    st.warning(f"Only about {per_year} issued permit{'' if per_year == 1 else 's'} per year match "
                               "these filters, so the swings "
                               "from year to year are mostly noise. Set ZIP code or cost band to All (turn off "
                               "“Match the project” first) to see the trend.")
                x = alt.X("Year:O", title="Year accepted", axis=alt.Axis(labelAngle=0, labelColor=MUTED,
                                                                         titleColor=MUTED, titleFontWeight="normal",
                                                                         titlePadding=10))
                tips = ["Year", alt.Tooltip("Issued:Q", format=","), alt.Tooltip("Median wait:Q", format=".0f"),
                        alt.Tooltip("25th pct:Q", format=".0f"), alt.Tooltip("75th pct:Q", format=".0f")]
                yaxis = alt.Axis(gridColor=GRID, labelColor=MUTED, domain=False, tickColor=GRID, titleColor=MUTED,
                                 titleFontWeight="normal")
                base = alt.Chart(yt).encode(x=x)
                median_chart = (
                    base.mark_area(opacity=0.12, color=ALL_COLOR).encode(
                        y=alt.Y("25th pct:Q", title="Wait (days)", axis=yaxis), y2="75th pct:Q", tooltip=tips)
                    + base.mark_line(color=ALL_COLOR, strokeWidth=2).encode(y="Median wait:Q", tooltip=tips)
                    + base.mark_point(filled=True, size=70, color=ALL_COLOR, stroke="#ffffff", strokeWidth=2,
                                      opacity=1).encode(y="Median wait:Q", tooltip=tips)
                ).properties(title=alt.Title("Median wait (line) and middle half (band)", anchor="start",
                                             color=INK, fontWeight=600, fontSize=13, offset=10), height=260)
                count_chart = base.mark_bar(color=ALL_COLOR, size=22, cornerRadiusEnd=4).encode(
                    y=alt.Y("Issued:Q", title="Issued permits", axis=yaxis), tooltip=tips,
                ).properties(title=alt.Title("Issued permits per year", anchor="start", color=INK,
                                             fontWeight=600, fontSize=13, offset=10), height=260)
                y1, y2 = st.columns(2, gap="large")
                y1.altair_chart(on_card(median_chart), width="stretch")
                y2.altair_chart(on_card(count_chart), width="stretch")
                with st.expander("Data behind these charts"):
                    shares = {"Same-day share": "Same-day (%)", "Not issued": "Not issued (%)"}
                    st.dataframe(yt.assign(**{new: 100 * yt[old] for old, new in shares.items()})
                                 .drop(columns=list(shares)), hide_index=True,
                                 column_config={c: st.column_config.NumberColumn(format="%.1f")
                                                for c in ["Median wait", "25th pct", "75th pct", *shares.values()]})

        with st.container(key="card_permits"):
            st.html('<div class="section-head">The permits</div>')
            recent_first = apps.sort_values("AppliedDate", ascending=False).head(200)
            st.caption(f"Most recent {len(recent_first):,} of {len(apps):,} matching applications.")
            st.dataframe(
                recent_first[["PermitNum", "AppliedDate", "IssuedDate", "Outcome", "wait_days", "PermitType",
                              "PermitClass", "path", "Cost", "zip_raw", "Description"]].rename(columns={
                    "PermitNum": "Permit", "AppliedDate": "Accepted", "IssuedDate": "Issued",
                    "wait_days": "Wait (days)", "PermitType": "Type", "PermitClass": "Use", "path": "Review path",
                    "Cost": "Est. cost ($)", "zip_raw": "ZIP"}),
                hide_index=True,
                column_config={"Accepted": st.column_config.DateColumn(format="YYYY-MM-DD"),
                               "Issued": st.column_config.DateColumn(format="YYYY-MM-DD"),
                               "Wait (days)": st.column_config.NumberColumn(format="%d"),
                               "Est. cost ($)": st.column_config.NumberColumn(format="localized"),
                               "Description": st.column_config.TextColumn(width="large")})


# ---------------------------------------------------------------- data, sample counts, source, limits
fit = bundle["version"]["point_model_and_classifier_fit"]
n_recent = len(P.filter_history(hist, years=(int(win["recent"][0][:4]), int(last_month(win["recent"][1])[-4:]))))
st.html(f"""
<div class="footer">
  <div><div class="f-head">Data</div><p>City of Seattle Building Permits (data.seattle.gov, dataset 76t5-zqzr),
  a frozen snapshot with rows updated {data_date}.</p></div>
  <div><div class="f-head">Model</div><p>Gradient boosting fitted on {fit['rows']:,} issued permits accepted
  {month_year(win['point_fit'][0])} to {last_month(win['point_fit'][1])}; similar permits come from
  {n_recent:,} projects accepted {recent_text}.</p></div>
  <div><div class="f-head">Limits</div><p>Estimates cover permits that are eventually issued, count from SDCI's
  acceptance of a complete application, and are not a promised issue date. Very long waits (several rounds of
  corrections) are hard to foresee from what is known at acceptance.</p></div>
</div>""")

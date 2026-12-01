"""Seattle Permit Planner: Streamlit app (phase 5).

Run from the project folder:
    .venv\\Scripts\\streamlit run app\\streamlit_app.py

Two tabs, as in the proposal's app walkthrough:
* Estimate: form -> permit timeline, model estimate (deployed bundle), 80% range, same-day chance,
  similar past permits with their wait distribution.
* Explore past permits: filters (by default the project in the form) -> wait bands, yearly medians
  and counts, the permits themselves.
Below both: data date, sample counts, source and limits. Model evaluation tables belong in the
slides and the report, not in the app. Logic lives in app/planner.py; this file only lays out the
page. Theme colors are in .streamlit/config.toml.
"""
from datetime import date

import altair as alt
import pandas as pd
import streamlit as st

import planner as P

st.set_page_config(page_title="Seattle Permit Planner", page_icon="🏠", layout="wide")

# Chart colors: dataviz reference palette slots 1-2, validated for color-vision deficiency on white.
# Color follows the review path everywhere (plan review blue, STFI orange).
PATH_COLORS = {"plan review": "#2a78d6", "STFI": "#eb6834", "not stated": "#898781"}
ALL_COLOR = PATH_COLORS["plan review"]          # single-series charts in Explore
INK, MUTED, GRID = "#1f2933", "#6b7280", "#e1e5eb"

CSS = """
<style>
.block-container {padding-top: 4.5rem; max-width: 1240px;}
.hero {background: linear-gradient(120deg, #0d366b 0%, #1c5cab 62%, #2a78d6 100%); color: #ffffff;
       border-radius: 1rem; padding: 1.5rem 1.8rem 1.3rem; margin-bottom: 0.25rem;}
.hero .title {font-size: 2.1rem; font-weight: 750; line-height: 1.2; margin-bottom: 0.4rem;}
.hero .lead {color: #dbe7f7; font-size: 1.05rem; max-width: 54rem; line-height: 1.5;}
.hero .chips {margin-top: 0.9rem; display: flex; flex-wrap: wrap; gap: 0.5rem;}
.hero .chip {background: rgba(255, 255, 255, 0.14); border: 1px solid rgba(255, 255, 255, 0.28);
             border-radius: 999px; padding: 0.15rem 0.75rem; font-size: 0.85rem;}
div[class*="st-key-card"] {background: #ffffff; border: 1px solid #d5dce5; border-radius: 0.9rem;
                           padding: 1.1rem 1.25rem 1.2rem; box-shadow: 0 1px 3px rgba(16, 24, 40, 0.06);}
.path-head {font-size: 1.35rem; font-weight: 700; margin: 0.1rem 0 0.2rem; display: flex; align-items: center;}
.path-tag {display: inline-block; width: 0.8rem; height: 0.8rem; border-radius: 3px; margin-right: 0.55rem;}
.section-head {font-size: 1.15rem; font-weight: 700; margin: 0 0 0.3rem;}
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
<div class="hero">
  <div class="title">Seattle Permit Planner</div>
  <div class="lead">How long a Seattle building permit may take, from the day SDCI accepts your complete
  application to the day the permit is issued &mdash; so you can plan a flexible start date with your contractor.</div>
  <div class="chips">
    <span class="chip">{len(hist):,} past applications, {month_year(win['history'][0])} to {last_month(win['history'][1])}</span>
    <span class="chip">Data updated {data_date}</span>
    <span class="chip">An estimate, not a promised date</span>
  </div>
</div>""")

tab_est, tab_hist = st.tabs(["Estimate", "Explore past permits"])


# ---------------------------------------------------------------- charts
def on_card(chart):
    """White background (the cards are white) and no frame around the plot area."""
    return chart.properties(background="#ffffff").configure_view(strokeWidth=0)


def path_color_scale():
    return alt.Scale(domain=list(PATH_COLORS), range=list(PATH_COLORS.values()))


def timeline_chart(tl: pd.DataFrame, accepted: date) -> alt.LayerChart:
    """80% range of the issue date as a bar, the typical issue date as a dot, acceptance as a dashed rule."""
    tips = [alt.Tooltip("Path:N", title="Review path"),
            alt.Tooltip("Typical:T", title="Typical issue date", format="%b %d, %Y"),
            alt.Tooltip("Typical wait:N"),
            alt.Tooltip("Lower:T", title="80% range from", format="%b %d, %Y"),
            alt.Tooltip("Upper:T", title="80% range to", format="%b %d, %Y"),
            alt.Tooltip("Range:N", title="80% range")]
    y = alt.Y("Path:N", sort=list(tl["Path"]), title=None,
              axis=alt.Axis(labelLimit=240, labelFontSize=13, labelColor=INK, ticks=False, domain=False))
    base = alt.Chart(tl).encode(y=y)
    bar = base.mark_bar(height=18, cornerRadius=4).encode(
        x=alt.X("Lower:T", title=None, axis=alt.Axis(gridColor=GRID, labelColor=MUTED, domain=False, tickColor=GRID,
                                                      labelFontSize=12, format="%b %Y", tickCount=6)),
        x2="Upper:T", color=alt.Color("path:N", scale=path_color_scale(), legend=None), tooltip=tips)
    dot = base.mark_point(filled=True, size=170, color=INK, stroke="#ffffff", strokeWidth=2, opacity=1).encode(
        x="Typical:T", tooltip=tips)
    acc = alt.Chart(pd.DataFrame({"Accepted": [pd.Timestamp(accepted)], "label": ["Accepted"]}))
    rule = acc.mark_rule(color=MUTED, strokeDash=[4, 3], strokeWidth=1.5).encode(x="Accepted:T")
    label = acc.mark_text(align="left", baseline="top", dx=5, color=MUTED, fontSize=11).encode(
        x="Accepted:T", y=alt.value(2), text="label:N")
    return on_card((bar + rule + dot + label).properties(height=56 + 44 * len(tl)))


def band_chart(bands: pd.DataFrame, color: str, highlight=None, height: int = 230) -> alt.Chart:
    """Share of issued permits per wait band; the band holding `highlight` is drawn darker."""
    data = bands.assign(Mark=bands["Wait"].eq(highlight) if highlight else True)
    opacity = alt.condition("datum.Mark", alt.value(1.0), alt.value(0.42)) if highlight else alt.value(1.0)
    return alt.Chart(data).mark_bar(cornerRadiusEnd=4, color=color).encode(
        y=alt.Y("Wait:N", sort=list(bands["Wait"]), title=None,
                axis=alt.Axis(labelColor=INK, ticks=False, domain=False, labelFontSize=12, labelOverlap=False)),
        x=alt.X("Share:Q", title="Share of issued permits",
                axis=alt.Axis(format="%", gridColor=GRID, labelColor=MUTED, domain=False, tickColor=GRID,
                              titleColor=MUTED, titleFontWeight="normal")),
        opacity=opacity,
        tooltip=["Wait", alt.Tooltip("Permits:Q", format=","), alt.Tooltip("Share:Q", format=".1%")],
    ).properties(height=height)


def rounds_chart(rows: pd.DataFrame) -> alt.LayerChart:
    """Share of similar plan-review projects per number of review rounds, labeled with the typical wait."""
    d = rows.assign(Label=rows["Median wait"].map(lambda v: "" if pd.isna(v) else P.fmt_days(v)))
    tips = ["Rounds", alt.Tooltip("Projects:Q", format=","), alt.Tooltip("Share:Q", format=".1%"),
            alt.Tooltip("Median wait:Q", title="Typical wait (days)", format=".0f"),
            alt.Tooltip("25th pct:Q", title="Half took from (days)", format=".0f"),
            alt.Tooltip("75th pct:Q", title="Half took to (days)", format=".0f")]
    base = alt.Chart(d).encode(
        y=alt.Y("Rounds:N", sort=list(d["Rounds"]), title=None,
                axis=alt.Axis(labelColor=INK, ticks=False, domain=False, labelFontSize=12, labelOverlap=False)),
        x=alt.X("Share:Q", title="Share of similar projects",
                scale=alt.Scale(domain=[0, max(0.5, float(d["Share"].max()) * 2.0)]),
                axis=alt.Axis(format="%", gridColor=GRID, labelColor=MUTED, domain=False, tickColor=GRID,
                              titleColor=MUTED, titleFontWeight="normal")),
        tooltip=tips)
    bars = base.mark_bar(cornerRadiusEnd=4, color=PATH_COLORS["plan review"])
    text = base.mark_text(align="left", dx=6, color=INK, fontSize=12).encode(text="Label:N")
    return on_card((bars + text).properties(height=200))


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


def show_model_estimate(e, n_train, accepted, path):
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
    st.write(f"If SDCI accepts the application on **{P.fmt_date(accepted)}**, the permit would typically be "
             f"issued around **{P.fmt_date(P.issue_date(accepted, e['pred_days']))}**, with an 80% range of "
             f"{P.fmt_date(P.issue_date(accepted, e['lower']))} to {P.fmt_date(P.issue_date(accepted, e['upper']))}.")
    if e["cost_used"] is not None:
        st.caption(f"Cost not given: the estimate uses ${e['cost_used']:,.0f}, the typical cost of past permits "
                   "of this type and use, so it is coarser than with your own figure.")
    st.caption(PATH_NOTES[path])


def show_rounds(s):
    """Split the wide plan-review range by the number of review rounds similar projects needed."""
    rs = P.round_scenarios(s["issued"])
    if not rs["enough"]:
        return
    st.divider()
    st.html('<div class="section-head">Why the range is wide: rounds of review</div>')
    st.write("In plan review, SDCI checks the plans, sends corrections, and checks them again after you "
             "resubmit. Among the similar plan-review projects below, the number of rounds made most of the "
             "difference:")
    left, right = st.columns([5, 6], gap="medium")
    with left:
        st.markdown("\n".join(f"- {line}" for line in P.round_lines(rs)))
        note = f"Based on the {rs['n']:,} of {rs['total']:,} similar projects with a recorded number of rounds."
        if rs["covered"] < 0.9:
            note += " That is only " + pct(rs["covered"]) + ", so treat the shares as rough."
        st.caption(note)
    with right:
        st.altair_chart(rounds_chart(pd.DataFrame(rs["rows"])), width="stretch")
    st.caption("You won't know the number of rounds when you apply, so the model's estimate does not use it; "
               "this only shows what happened to similar past projects. Bigger or more complex projects tend to "
               "need more rounds, and much of the time is spent on the applicant's side making corrections, so "
               "complete drawings and quick answers to correction notices can save a round.")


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
    left, right = st.columns([5, 6], gap="medium")
    with left:
        st.markdown(
            f"- Median wait: **{P.fmt_days(w['median'])}**\n"
            f"- Half of them waited {P.fmt_days(w['p25'])} to {P.fmt_days(w['p75'])}\n"
            f"- 8 in 10 waited {P.fmt_days(w['p10'])} to {P.fmt_days(w['p90'])}\n"
            f"- Issued the same day: {pct(w['same_day'])}\n"
            f"- Never issued: {pct(o['terminated'])} of {o['n']:,} applications (withdrawn, canceled or expired); "
            f"still in review on {data_date}: {pct(o['open'])}")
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
            st.html('<div class="section-head">Your project</div>')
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
            accepted = st.date_input("Expected acceptance date", value="today", min_value=date(2024, 1, 1),
                                     max_value=date(2028, 12, 31),
                                     help="The day SDCI accepts the application as complete. Pre-screening and "
                                          "fixing an incomplete submittal come before this and are not counted.")
            path = st.radio("Review path", P.FORM_PATHS,
                            format_func=lambda p: "Not sure" if p == P.NOT_SURE else P.PATH_LABELS[p],
                            captions=["Plans are reviewed before the permit is issued; the usual path for larger "
                                      "work.",
                                      "Small projects that meet SDCI's criteria (Tip 316); the work is checked at "
                                      "inspection instead of plan review.",
                                      "Shows both."])

    with out_col:
        scenarios = ["STFI", "plan review"] if path == P.NOT_SURE else [path]
        n_train = {sc: int(train_counts.get((ptype, pclass, sc), 0)) for sc in scenarios}
        ests = {sc: (P.estimate(bundle, ptype, pclass, cost, zip_code, accepted, sc)
                     if n_train[sc] >= P.MIN_LEVEL else None) for sc in scenarios}

        if path == P.NOT_SURE:
            sh = P.path_shares(hist, bundle, ptype, pclass)
            if sh["n"]:
                st.info(f"Of {sh['n']:,} similar issued projects ({ptype}, {pclass}, accepted {recent_text}), "
                        f"{pct(sh['STFI'])} went through STFI and {pct(sh['plan review'])} through plan review "
                        f"({pct(sh['not stated'])} did not say). STFI has eligibility criteria; SDCI Tip 316 lists "
                        "them, and they were expanded in November 2026.")

        shown = {sc: e for sc, e in ests.items() if e is not None}
        if shown:
            with st.container(key="card_timeline"):
                st.html('<div class="section-head">Your permit timeline</div>')
                st.altair_chart(timeline_chart(P.timeline_table(accepted, shown), accepted), width="stretch")
                st.caption("Bar: 80% range of the issue date. Dot: typical issue date. "
                           "Dashed line: the day SDCI accepts the application.")

        for sc in scenarios:   # stacked, not side by side, so the numbers stay readable on narrow screens
            with st.container(key=f"card_{sc.replace(' ', '_')}"):
                st.html(f'<div class="path-head"><span class="path-tag" style="background:{PATH_COLORS[sc]}">'
                        f'</span>{P.PATH_LABELS[sc]}</div>')
                similar = P.similar_permits(hist, bundle, ptype, pclass, sc)
                show_model_estimate(ests[sc], n_train[sc], accepted, sc)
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
        st.html('<div class="section-head">Past permits</div>')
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
        st.caption(f"Applications accepted {month_year(win['history'][0])} to {last_month(win['history'][1])}, "
                   "each project (same address, same day) counted once. Later applications are left out because "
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
                                                                         titleColor=MUTED, titleFontWeight="normal"))
                tips = ["Year", alt.Tooltip("Issued:Q", format=","), alt.Tooltip("Median wait:Q", format=".0f"),
                        alt.Tooltip("25th pct:Q", format=".0f"), alt.Tooltip("75th pct:Q", format=".0f")]
                yaxis = alt.Axis(gridColor=GRID, labelColor=MUTED, domain=False, tickColor=GRID, titleColor=MUTED,
                                 titleFontWeight="normal")
                base = alt.Chart(yt).encode(x=x)
                median_chart = (
                    base.mark_area(opacity=0.18, color=ALL_COLOR).encode(
                        y=alt.Y("25th pct:Q", title="Wait (days)", axis=yaxis), y2="75th pct:Q", tooltip=tips)
                    + base.mark_line(color=ALL_COLOR, strokeWidth=2).encode(y="Median wait:Q", tooltip=tips)
                    + base.mark_point(filled=True, size=70, color=ALL_COLOR, stroke="#ffffff", strokeWidth=1.5,
                                      opacity=1).encode(y="Median wait:Q", tooltip=tips)
                ).properties(title=alt.Title("Median wait (line) and middle half (band)", anchor="start",
                                             color=INK, fontWeight="normal", fontSize=13), height=260)
                count_chart = base.mark_bar(color=ALL_COLOR, cornerRadiusEnd=4).encode(
                    y=alt.Y("Issued:Q", title="Issued permits", axis=yaxis), tooltip=tips,
                ).properties(title=alt.Title("Issued permits per year", anchor="start", color=INK,
                                             fontWeight="normal", fontSize=13), height=260)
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
st.divider()
st.caption(
    f"**Data**: City of Seattle Building Permits (data.seattle.gov, dataset 76t5-zqzr), a frozen snapshot with rows "
    f"updated {data_date}. **Model**: gradient boosting fitted on {fit['rows']:,} issued permits accepted "
    f"{month_year(win['point_fit'][0])} to {last_month(win['point_fit'][1])}; similar permits come from "
    f"{n_recent:,} projects accepted {recent_text}. **Limits**: estimates cover permits that are eventually issued, "
    "count from SDCI's acceptance of a complete application, and are not a promised issue date. Very long waits "
    "(several rounds of corrections) are hard to foresee from what is known at acceptance.")

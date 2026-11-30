"""Seattle Permit Planner: Streamlit app (phase 5).

Run from the project folder:
    .venv\\Scripts\\streamlit run app\\streamlit_app.py

Three tabs:
* Estimate: form -> model estimate (deployed bundle), 80% range, same-day chance, similar past permits.
* Explore past permits: filters -> wait bands, waits by year, the permits themselves.
* Model and data notes: test-run numbers read from reports/, data window, limits.
Logic lives in app/planner.py; this file only lays out the page.
"""
from datetime import date

import altair as alt
import pandas as pd
import streamlit as st

import planner as P

st.set_page_config(page_title="Seattle Permit Planner", page_icon="🏠", layout="wide")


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

st.title("Seattle Permit Planner")
st.write("How long a Seattle building permit may take, counted from the day SDCI (Seattle Department of "
         "Construction and Inspections) **accepts your complete application** to the day the permit is "
         "**issued**. These are estimates from past permits, not a promised date.")

tab_est, tab_hist, tab_notes = st.tabs(["Estimate", "Explore past permits", "Model and data notes"])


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


def show_model_estimate(ptype, pclass, cost, zip_code, accepted, path):
    n_train = int(train_counts.get((ptype, pclass, path), 0))
    if n_train < P.MIN_LEVEL:
        st.warning(f"The model saw only {n_train} past permits of this type, use and review path "
                   f"(it needs at least {P.MIN_LEVEL}), so it gives no estimate. Use the similar permits below "
                   "as a rough guide.")
        return
    e = P.estimate(bundle, ptype, pclass, cost, zip_code, accepted, path)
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


def show_similar(ptype, pclass, cost, zip_code, path):
    s = P.similar_permits(hist, bundle, ptype, pclass, path)
    w, o = s["waits"], s["outcomes"]
    st.markdown("**Similar past permits**")
    if w["n"] == 0:
        st.info(f"No issued permits of this type were accepted {recent_text}.")
        return
    st.caption(f"{w['n']:,} issued projects accepted {recent_text}, matched on {s['level']}. "
               "Each project (same address, same day) is counted once.")
    if not s["enough"]:
        st.warning(f"Only {w['n']} similar permits: treat these numbers as rough.")
    st.markdown(
        f"- Median wait: **{P.fmt_days(w['median'])}**\n"
        f"- Half of them waited {P.fmt_days(w['p25'])} to {P.fmt_days(w['p75'])}; "
        f"8 in 10 waited {P.fmt_days(w['p10'])} to {P.fmt_days(w['p90'])}\n"
        f"- Issued the same day: {pct(w['same_day'])}\n"
        f"- Of {o['n']:,} similar applications, {pct(o['terminated'])} were never issued (withdrawn, canceled or "
        f"expired) and {pct(o['open'])} were still in review on {data_date}. The estimates above cover only "
        "permits that are eventually issued.")
    with st.expander("Show 20 similar permits (same ZIP and closest cost first)"):
        st.dataframe(P.example_rows(s["issued"], cost, zip_code), hide_index=True,
                     column_config={"Accepted": st.column_config.DateColumn(format="YYYY-MM-DD"),
                                    "Issued": st.column_config.DateColumn(format="YYYY-MM-DD"),
                                    "Wait (days)": st.column_config.NumberColumn(format="%d"),
                                    "Est. cost ($)": st.column_config.NumberColumn(format="localized"),
                                    "Description": st.column_config.TextColumn(width="large")})


with tab_est:
    form_col, out_col = st.columns([1, 2], gap="large")
    with form_col:
        st.subheader("Your project")
        ptype = st.selectbox("Permit type", opts["types"],
                             help="Addition/Alteration covers most remodels (kitchen, bathroom, basement, deck). "
                                  "New is a new building; Demolition removes one.")
        pclass = st.selectbox("Building use", opts["classes"],
                              help="What the building is used for. Houses and duplexes are Single Family/Duplex.")
        cost_unknown = st.checkbox("I don't know the cost yet")
        cost_value = st.number_input("Estimated project cost ($)", min_value=0, max_value=1_000_000_000,
                                     value=30_000, step=1_000, disabled=cost_unknown,
                                     help="Value of the work (labor and materials), as you would enter it on the "
                                          "SDCI application.")
        cost = None if cost_unknown else float(cost_value)
        zip_code = st.selectbox("ZIP code", opts["zips"], index=opts["zips"].index("98122"),
                                help="Seattle ZIP codes with at least 30 past permits in the training data.")
        accepted = st.date_input("Expected acceptance date", value="today", min_value=date(2024, 1, 1),
                                 max_value=date(2028, 12, 31),
                                 help="The day SDCI accepts the application as complete. Pre-screening and fixing "
                                      "an incomplete submittal come before this and are not counted.")
        path = st.radio("Review path", P.FORM_PATHS,
                        format_func=lambda p: "Not sure" if p == P.NOT_SURE else P.PATH_LABELS[p],
                        captions=["Plans are reviewed before the permit is issued; the usual path for larger work.",
                                  "Small projects that meet SDCI's criteria (Tip 316); the work is checked at "
                                  "inspection instead of plan review.",
                                  "Shows both."])

    with out_col:
        scenarios = ["STFI", "plan review"] if path == P.NOT_SURE else [path]
        if path == P.NOT_SURE:
            sh = P.path_shares(hist, bundle, ptype, pclass)
            if sh["n"]:
                st.info(f"Of {sh['n']:,} similar issued projects ({ptype}, {pclass}, accepted {recent_text}), "
                        f"{pct(sh['STFI'])} went through STFI and {pct(sh['plan review'])} through plan review "
                        f"({pct(sh['not stated'])} did not say). STFI has eligibility criteria; SDCI Tip 316 lists "
                        "them, and they were expanded in November 2026.")
        for sc in scenarios:   # stacked, not side by side, so the numbers stay readable on narrow screens
            with st.container(border=True):
                st.subheader(P.PATH_LABELS[sc])
                show_model_estimate(ptype, pclass, cost, zip_code, accepted, sc)
                st.divider()
                show_similar(ptype, pclass, cost, zip_code, sc)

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


def choice(label, values, key, fmt=None):
    v = st.selectbox(label, [ALL] + list(values), key=key, format_func=fmt or str)
    return None if v == ALL else v


with tab_hist:
    st.subheader("Past permits")
    st.caption(f"Applications accepted {month_year(win['history'][0])} to {last_month(win['history'][1])}, "
               "each project (same address, same day) counted once. Later applications are left out because many "
               "are not issued yet, which would make waits look shorter than they are.")
    type_order = hist["PermitType"].value_counts().index
    class_order = hist["PermitClass"].value_counts().index
    f1, f2, f3 = st.columns(3)
    with f1:
        h_type = choice("Permit type", type_order, "h_type")
        h_band = choice("Cost band", P.COST_ORDER, "h_band")
    with f2:
        h_class = choice("Building use", class_order, "h_class")
        h_zip = choice("ZIP code", sorted(hist["zip_raw"].dropna().unique()), "h_zip")
    with f3:
        h_path = choice("Review path", list(P.PATH_LABELS), "h_path", fmt=lambda p: P.PATH_LABELS.get(p, p))
        years = st.slider("Years accepted", 2015, 2025, (2021, 2025), key="h_years",
                          help="2025 covers January to June only.")

    apps = P.filter_history(hist, h_type, h_class, h_path, h_band, h_zip, years)
    issued = apps[apps["Outcome"].eq("issued")]
    if len(issued) == 0:
        st.info("No issued permits match these filters.")
    else:
        w, o = P.wait_summary(issued["wait_days"]), P.outcome_shares(apps)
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

        st.markdown("#### How long issued permits took")
        bands = P.band_table(issued)
        c_chart, c_table = st.columns([3, 2], gap="large")
        with c_chart:
            chart = alt.Chart(bands).mark_bar().encode(
                y=alt.Y("Wait:N", sort=list(bands["Wait"]), title="Wait from acceptance to issue"),
                x=alt.X("Share:Q", title="Share of issued permits", axis=alt.Axis(format="%")),
                tooltip=["Wait", alt.Tooltip("Permits:Q", format=","), alt.Tooltip("Share:Q", format=".1%")]
            ).properties(height=300)
            st.altair_chart(chart, width="stretch")
        with c_table:
            st.dataframe(bands[["Wait", "Permits"]].assign(**{"Share (%)": 100 * bands["Share"]}), hide_index=True,
                         column_config={"Share (%)": st.column_config.NumberColumn(format="%.1f")})

        st.markdown("#### Waits by year")
        st.caption("Same filters except the years. Same-day issue became much rarer from 2020 on. "
                   "2025 covers January to June, and some long waits from recent years are still in review, "
                   "so the latest years look a little shorter than they will end up.")
        apps_all_years = P.filter_history(hist, h_type, h_class, h_path, h_band, h_zip, None)
        yt = P.yearly_table(apps_all_years)
        if len(yt):
            base = alt.Chart(yt).encode(x=alt.X("Year:O", title="Year accepted", axis=alt.Axis(labelAngle=0)))
            tips = ["Year", alt.Tooltip("Issued:Q", format=","), alt.Tooltip("Median wait:Q", format=".0f"),
                    alt.Tooltip("25th pct:Q", format=".0f"), alt.Tooltip("75th pct:Q", format=".0f"),
                    alt.Tooltip("Same-day share:Q", format=".1%")]
            median_chart = (base.mark_area(opacity=0.25).encode(y=alt.Y("25th pct:Q", title="Wait (days)"),
                                                                  y2="75th pct:Q", tooltip=tips)
                            + base.mark_line(point=True).encode(y="Median wait:Q", tooltip=tips)
                            ).properties(title="Median wait (line) and middle half (band)", height=260)
            same_chart = base.mark_line(point=True).encode(
                y=alt.Y("Same-day share:Q", title="Issued the same day", axis=alt.Axis(format="%"),
                        scale=alt.Scale(domain=[0, 1])),
                tooltip=tips).properties(title="Share issued the same day", height=260)
            y1, y2 = st.columns(2, gap="large")
            y1.altair_chart(median_chart, width="stretch")
            y2.altair_chart(same_chart, width="stretch")
            with st.expander("Data behind these charts"):
                shares = {"Same-day share": "Same-day (%)", "Not issued": "Not issued (%)"}
                st.dataframe(yt.assign(**{new: 100 * yt[old] for old, new in shares.items()}).drop(columns=list(shares)),
                             hide_index=True,
                             column_config={c: st.column_config.NumberColumn(format="%.1f")
                                            for c in ["Median wait", "25th pct", "75th pct", *shares.values()]})

        st.markdown("#### The permits")
        shown = apps.sort_values("AppliedDate", ascending=False).head(200)
        st.caption(f"Most recent {len(shown):,} of {len(apps):,} matching applications.")
        st.dataframe(
            shown[["PermitNum", "AppliedDate", "IssuedDate", "Outcome", "wait_days", "PermitType", "PermitClass",
                   "path", "Cost", "zip_raw", "Description"]].rename(columns={
                "PermitNum": "Permit", "AppliedDate": "Accepted", "IssuedDate": "Issued", "wait_days": "Wait (days)",
                "PermitType": "Type", "PermitClass": "Use", "path": "Review path", "Cost": "Est. cost ($)",
                "zip_raw": "ZIP"}),
            hide_index=True,
            column_config={"Accepted": st.column_config.DateColumn(format="YYYY-MM-DD"),
                           "Issued": st.column_config.DateColumn(format="YYYY-MM-DD"),
                           "Wait (days)": st.column_config.NumberColumn(format="%d"),
                           "Est. cost ($)": st.column_config.NumberColumn(format="localized"),
                           "Description": st.column_config.TextColumn(width="large")})


# ---------------------------------------------------------------- Model and data notes
MODEL_NAMES = {"HGB": "Model (gradient boosting, deployed)",
               "B3 type x use x review path median": "Lookup: median of type × use × review path",
               "B2 type x use median": "Lookup: median of type × use",
               "B1 training median": "Overall training median",
               "B0 training mean": "Overall training mean"}
SEGMENTS = [("All test permits", "segment", "all"),
            ("Core case: home add/alt", "segment", "core_addalt_residential"),
            ("Issued the same day", "segment", "same_day"),
            ("New construction", "segment", "type=New"),
            ("STFI", "path", "STFI"),
            ("Plan review", "path", "plan review"),
            ("Actual wait over a year", "wait_band", ">365")]
INTERVAL_SEGMENTS = [("All test permits", "all", "all"), ("STFI", "path", "STFI"),
                     ("Plan review", "path", "plan review"),
                     ("Residential addition/alteration", "segment", "core_addalt_residential"),
                     ("Actual wait over a year", "wait_band", ">365")]
FEATURE_NAMES = {"kw_per_plan": "Plan review", "PermitType": "Permit type", "LogCost": "Cost", "kw_stfi": "STFI",
                 "Zip": "ZIP", "PermitClass": "Building use", "Era": "Era", "AppliedYear": "Year",
                 "CostStatus": "Cost recorded?", "ZipImputed": "ZIP filled in"}

with tab_notes:
    res = rep["results"]
    rows = res["rows"]
    st.subheader("What the estimate is")
    st.markdown(
        "- **Target**: calendar days from SDCI accepting a complete application to issuing the permit, "
        "for permits that are eventually issued.\n"
        "- **Data**: City of Seattle Building Permits (data.seattle.gov, dataset `76t5-zqzr`), a frozen snapshot "
        f"with rows last updated {data_date}.\n"
        f"- **Model**: gradient boosting (scikit-learn HistGradientBoosting) predicting the median wait, fitted on "
        f"{rows['fit_train_val']:,} permits accepted {month_year(win['point_fit'][0])} to "
        f"{last_month(win['point_fit'][1])}. The 80% range comes from two more models for the 10th and 90th "
        f"percentiles ({rows['fit_train']:,} permits, to {last_month(win['interval_fit'][1])}), calibrated "
        f"separately for each review path on the next year ({rows['calibration_val']:,} permits). The same-day "
        "chance comes from a gradient-boosting classifier.\n"
        "- **Inputs** (all from the form): permit type, building use, cost (or the typical cost when not known), "
        "ZIP, year and review path.")

    st.subheader(f"How well it did on {rows['test']:,} test permits")
    st.caption("Test permits were accepted July 2024 to June 2025 and never used for fitting or tuning. "
               "The test was run once, after every setting was fixed. MAE = mean absolute error in days.")
    pt = pd.DataFrame([{"Method": MODEL_NAMES[k], "MAE (days)": P.round1(v["mae"]),
                        "95% interval": f"{v['mae_95ci'][0]:.1f}–{v['mae_95ci'][1]:.1f}",
                        "Median abs. error": P.round1(v["median_ae"])}
                       for k, v in res["point"].items() if k in MODEL_NAMES]).sort_values("MAE (days)")
    st.dataframe(pt, hide_index=True, column_config={
        "MAE (days)": st.column_config.NumberColumn(format="%.1f"),
        "Median abs. error": st.column_config.NumberColumn(format="%.1f")})

    seg = rep["segments"]
    seg_rows = []
    for label, by, level in SEGMENTS:
        s = seg[(seg["by"] == by) & (seg["level"] == level)].set_index("model")
        seg_rows.append({"Permits": label, "Count": int(s["n"].iloc[0]), "Model": P.round1(s.loc["HGB", "mae"]),
                         "Type × use × review path": P.round1(s.loc["B3 type x use x review path median", "mae"]),
                         "Type × use": P.round1(s.loc["B2 type x use median", "mae"])})
    st.markdown("**Mean absolute error by group (days)**")
    st.dataframe(pd.DataFrame(seg_rows), hide_index=True,
                 column_config={c: st.column_config.NumberColumn(format="%.1f")
                                for c in ("Model", "Type × use × review path", "Type × use")})
    st.caption("The model beats the lookups mainly for plan-review permits and new construction. For STFI permits "
               "and typical home remodels the similar-permits lookup is about as good. Waits over a year are "
               "underestimated by both.")

    st.markdown("**80% range**")
    iv_rows = []
    for label, by, level in INTERVAL_SEGMENTS:
        r = P.interval_row(rep, by, level)
        iv_rows.append({"Permits": label, "Count": int(r["n"]), "Inside the range (%)": P.round1(100 * r["coverage"]),
                        "Faster (%)": P.round1(100 * r["below_lower"]), "Slower (%)": P.round1(100 * r["above_upper"]),
                        "Median width (days)": r["median_width"]})
    st.dataframe(pd.DataFrame(iv_rows), hide_index=True, column_config={
        c: st.column_config.NumberColumn(format="%.1f") for c in ("Inside the range (%)", "Faster (%)", "Slower (%)")})
    st.caption("Faster / slower: share of permits issued before the lower end or after the upper end of their range.")

    sd = res["same_day"]
    st.markdown("**Same-day chance**")
    st.dataframe(pd.DataFrame([
        {"Method": "Model (classifier, deployed)", **{k: sd["deployed (train+val)"][k] for k in ("roc_auc", "brier")}},
        {"Method": "Same-day share of the same type × use × review path",
         **{k: sd["group share lookup (B3 keys, 2021+)"][k] for k in ("roc_auc", "brier")}},
        {"Method": "One rate for everyone", **{k: sd["constant recent training rate (2021+)"][k]
                                               for k in ("roc_auc", "brier")}},
    ]).rename(columns={"roc_auc": "ROC-AUC (higher is better)", "brier": "Brier score (lower is better)"}),
        hide_index=True, column_config={"ROC-AUC (higher is better)": st.column_config.NumberColumn(format="%.3f"),
                                        "Brier score (lower is better)": st.column_config.NumberColumn(format="%.4f")})
    st.caption(f"{pct(sd['deployed (train+val)']['observed_rate'])} of test permits were issued the same day. "
               "The model ranks permits well but adds little over the same-group share: information available at "
               "acceptance can say a permit has a good chance of same-day issue, not which one will get it.")

    st.markdown("**Which inputs matter** (validation year)")
    imp = rep["importance"].assign(Input=lambda d: d["feature"].map(FEATURE_NAMES))
    c_imp, c_imp_t = st.columns([3, 2], gap="large")
    with c_imp:
        st.altair_chart(alt.Chart(imp).mark_bar().encode(
            x=alt.X("mae_increase:Q", title="Increase in MAE when the input is shuffled (days)",
                    scale=alt.Scale(nice=False)),
            y=alt.Y("Input:N", sort="-x", title=None),
            tooltip=["Input", alt.Tooltip("mae_increase:Q", title="MAE increase", format=".2f"),
                     alt.Tooltip("sd:Q", title="SD over repeats", format=".2f")]), width="stretch")
    with c_imp_t:
        st.dataframe(imp[["Input", "mae_increase", "sd"]].rename(columns={"mae_increase": "MAE increase (days)",
                                                                          "sd": "SD"}), hide_index=True)
    st.caption("Year and era show 0 here only because the validation year has a single era; leaving them out "
               "made the model about 2 days worse in feature selection.")

    st.subheader("Limits")
    st.markdown(
        "- **Only permits that are eventually issued.** Applications that are withdrawn, canceled or still in "
        "review have no wait to learn from. The similar-permits panel shows how common those are.\n"
        f"- **Test numbers are a little optimistic.** The newest test permits had only about 17 months (505 days) "
        f"to be issued before {data_date}, so the slowest ones are not in the test yet. In the worst case the 80% "
        "range would cover about 77% instead of 84%.\n"
        "- **Very long waits are hard to foresee.** Information known at acceptance cannot tell who will face "
        "several rounds of corrections.\n"
        "- **Things change.** The ranges were calibrated on one year (July 2023 to June 2024), and SDCI expanded "
        "the STFI criteria in November 2026. The model should be recalibrated on newer permits over time.\n"
        "- Methods, checks and every number: `docs/data_investigation_log.md` in the project repository.")

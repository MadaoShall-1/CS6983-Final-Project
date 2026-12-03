"""Core-case check for the app (phase 5 "fresh environment" criterion).

Runs app/streamlit_app.py headless with Streamlit's AppTest, fills in the core case from the
proposal ($30,000 single-family addition/alteration, ZIP 98122, accepted 2026-07-15) for each
review path with the cost known and not known, and checks what the page shows against the
example predictions saved with the deployed model (models/model_info.json, written by
src/evaluate_test.py). It also checks the review-rounds breakdown (shown for plan review only, with
the same numbers as planner.round_scenarios), renders the Explore tab and checks that nothing raises.

Run from the project folder:
    .venv\\Scripts\\python app\\check_app.py
Exit code 0 = all checks passed.
"""
import json
import platform
import sys
from datetime import date
from importlib.metadata import version
from pathlib import Path

from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "app"))
import planner as P  # noqa: E402

APP = ROOT / "app" / "streamlit_app.py"
EXAMPLES = json.loads((ROOT / "models" / "model_info.json").read_text(encoding="utf-8"))["example_core_case"]
CORE_DATE = date(2026, 7, 15)              # the date final_models.example_predictions() used
PATHS = ["plan review", "STFI", "not sure"]  # radio order in the form (planner.FORM_PATHS)


def run(path: str, cost_unknown: bool) -> AppTest:
    at = AppTest.from_file(str(APP), default_timeout=180)
    at.run()
    at.date_input[0].set_value(CORE_DATE)
    at.radio[0].set_value(at.radio[0].options[PATHS.index(path)])
    at.checkbox[0].set_value(cost_unknown)
    at.run()
    if at.exception:
        raise AssertionError([e.value for e in at.exception])
    return at


def expected(path: str, cost_unknown: bool) -> list:
    e = next(x for x in EXAMPLES if x["review_path"] == path and (x["cost"] == "not known") == cost_unknown)
    lo, hi = (int(v) for v in e["interval_80"])
    return [("Typical wait", P.fmt_days(e["pred_days"])), ("80% range (days)", f"{lo:,}–{hi:,}"),
            ("Same-day issue", P.fmt_pct(e["p_same_day"]))]


def expected_rounds() -> list:
    """Table rows for the core case, computed straight from planner (not from the page):
    one list of cell texts per round count (rounds, share, typical wait, middle half)."""
    s = P.similar_permits(P.load_history(), P.load_model(), "Addition/Alteration", "Single Family/Duplex",
                          "plan review")
    rs = P.round_scenarios(s["issued"])
    shares = sum(r["Share"] for r in rs["rows"])
    medians = [r["Median wait"] for r in rs["rows"] if r["Median wait"] == r["Median wait"]]
    assert rs["enough"] and abs(shares - 1) < 1e-9 and medians == sorted(medians), rs
    return [[c["rounds"], c["share"], c["typical"], c["half"]] for c in P.round_cells(rs)]


def rounds_shown(at: AppTest, rows: list) -> int:
    """How many times the page shows the review-rounds table with every expected cell, in row order."""
    def has(text):
        cells = [f">{cell}<" for row in rows for cell in row if cell]
        pos = [text.find(cell) for cell in cells]
        return all(p >= 0 for p in pos) and pos == sorted(pos)
    return sum(has(m.value) for m in at.markdown)


def main() -> int:
    sys.stdout.reconfigure(errors="replace")   # the en dash in "22–358" on consoles without it
    print(f"Python {platform.python_version()}; " + ", ".join(
        f"{p} {version(p)}" for p in ("streamlit", "scikit-learn", "pandas", "numpy", "joblib", "altair", "scipy")))
    failures = 0
    lines = expected_rounds()
    for path in PATHS:
        for cost_unknown in (False, True):
            at = run(path, cost_unknown)
            want_rounds = 0 if path == "STFI" else 1   # plan review card only (also under "not sure")
            if rounds_shown(at, lines) != want_rounds:
                failures += 1
                print(f"FAIL {path:<11} review-rounds breakdown shown {rounds_shown(at, lines)} time(s), "
                      f"expected {want_rounds}")
            shown = [(m.label, m.value) for m in at.metric]
            scenarios = ["STFI", "plan review"] if path == "not sure" else [path]
            want = [m for sc in scenarios for m in expected(sc, cost_unknown)]
            ok = shown[:len(want)] == want
            if cost_unknown:
                ok &= any(c.value.startswith("Cost not given") for c in at.caption)
            failures += not ok
            print(f"{'OK  ' if ok else 'FAIL'} {path:<11} cost {'not known' if cost_unknown else '$30,000':<9} "
                  + " | ".join(f"{label}: {value}" for label, value in shown[:len(want)]))
            if not ok:
                print("     expected", want)
    print("OK   review-rounds breakdown (plan review, core case): " + " | ".join(
        f"{rounds} {share}: typically {typical}, middle half {half}" for rounds, share, typical, half in lines))
    at = run("plan review", False)
    n_tabs, n_tables = len(at.tabs), len(at.dataframe)
    ok = n_tabs == 2 and n_tables >= 4   # Estimate: similar permits; Explore: bands, years, permits
    print(f"{'OK  ' if ok else 'FAIL'} both tabs rendered without errors ({n_tabs} tabs, {n_tables} tables)")
    failures += not ok
    print("PASSED" if failures == 0 else f"FAILED: {failures} check(s)")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())

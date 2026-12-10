"""Figures and two small tables for the final report (figures go to report/figures/ as PDF).

Run from the project folder:  python report/make_figures.py
Needs pandas and matplotlib. matplotlib is not in requirements.txt (the app does
not use it), so install it separately: pip install matplotlib.

Reads only committed files:
  data/processed/permits.csv.gz        (cleaned data, src/clean.py)
  reports/final/test_segments.csv      (test MAE by actual-wait band, src/evaluate_test.py)
Prints the numbers each figure and table shows, so they can be checked against the text.
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "report" / "figures"
OUT.mkdir(parents=True, exist_ok=True)

# Categorical slots 1-3 of the dataviz reference palette (validated all-pairs on
# white), always in this order; plan review is blue as in the app.
BLUE = "#257de0"
ORANGE = "#f47230"
AQUA = "#00b894"
TEXT = "#191919"
TEXT2 = "#666666"
GRID = "#e6e6e6"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 8.5,
    "axes.edgecolor": "#bfbfbf",
    "axes.labelcolor": TEXT2,
    "axes.titlesize": 9,
    "axes.titleweight": "bold",
    "axes.titlecolor": TEXT,
    "xtick.color": TEXT2,
    "ytick.color": TEXT2,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "pdf.fonttype": 42,
})


def style_grid(ax, axis="y"):
    ax.grid(axis=axis, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)


def review_path(df):
    """Same rule as src/train.review_path: STFI wins when both phrases appear."""
    return np.select([df["kw_stfi"].eq(1), df["kw_per_plan"].eq(1)],
                     ["STFI", "plan review"], "not stated")


permits = pd.read_csv(ROOT / "data" / "processed" / "permits.csv.gz",
                      usecols=["Outcome", "wait_days", "AppliedYear", "Era", "PermitType",
                               "kw_stfi", "kw_per_plan"])
issued = permits[permits["Outcome"] == "issued"].copy()
issued["path"] = review_path(issued)
w = issued["wait_days"]
print(f"issued permits: {len(issued):,}; median {w.median():.0f}, p95 {w.quantile(0.95):.0f}, "
      f"same-day {(w == 0).mean() * 100:.1f}%")

# ---------- Figure 1: wait in labelled bands, split by review path ----------
bands = [("Same day", 0, 0), ("1-7 days", 1, 7), ("8-30 days", 8, 30),
         ("31-90 days", 31, 90), ("91-180 days", 91, 180),
         ("181-365 days", 181, 365), ("1-2 years", 366, 730),
         ("Over 2 years", 731, 10**6)]
paths = [("plan review", "Plan review", BLUE), ("STFI", "STFI", ORANGE),
         ("not stated", "Not stated", AQUA)]
share = pd.DataFrame({p: [((w >= lo) & (w <= hi) & (issued["path"] == p)).mean() * 100
                          for _, lo, hi in bands] for p, _, _ in paths},
                     index=[b[0] for b in bands])
print("Figure 1, share of all issued permits (%):\n", share.round(1).to_string())
print(" band totals (%):", share.sum(axis=1).round(1).to_dict())

by_path = issued.groupby("path")["wait_days"].agg(
    permits="size", median="median", same_day=lambda s: (s == 0).mean() * 100,
    p90=lambda s: s.quantile(0.9), over_year=lambda s: (s > 365).mean() * 100)
by_path["share"] = by_path["permits"] / len(issued) * 100
print("By review path:\n", by_path.round(1).to_string())
same, slow = issued[w == 0], issued[w > 365]
print("same-day permits by path (%):", (same["path"].value_counts(normalize=True) * 100).round(1).to_dict())
print("waits over a year by path (%):", (slow["path"].value_counts(normalize=True) * 100).round(1).to_dict())
print("waits over a year by type (%):",
      (slow["PermitType"].value_counts(normalize=True) * 100).round(1).head(4).to_dict())
print(f"new buildings among all issued permits: {(issued['PermitType'] == 'New').mean() * 100:.1f}%")

fig, ax = plt.subplots(figsize=(6.3, 2.45))
x = np.arange(len(bands))
bottom = np.zeros(len(bands))
for p, label, color in paths:
    vals = share[p].to_numpy()
    ax.bar(x, vals, bottom=bottom, width=0.62, color=color, label=label,
           edgecolor="white", linewidth=0.8)
    bottom += vals
for xi, total in zip(x, bottom):
    ax.text(xi, total + 0.6, f"{total:.1f}%", ha="center", va="bottom", fontsize=8, color=TEXT)
ax.set_xticks(x, [b[0].replace(" ", "\n", 1) for b in bands])
ax.set_ylabel("Share of issued permits (%)")
ax.set_ylim(0, bottom.max() * 1.18)
style_grid(ax)
ax.legend(frameon=False, loc="upper right", fontsize=8, handlelength=1.2)
fig.tight_layout()
fig.savefig(OUT / "wait_by_path.pdf")
plt.close(fig)

# ---------- Table: same-day share and median wait by era and review path ----------
# Applications accepted from 2015 on (the training window), so "<=2019" is 2015-2019.
era_order = ["<=2019", "2020", "2021+"]
recent = issued[issued["AppliedYear"] >= 2015]
rows = []
for era in era_order:
    e = recent[recent["Era"] == era]
    row = {"era": era, "permits": len(e), "stfi_share": (e["path"] == "STFI").mean() * 100,
           "all_same_day": (e["wait_days"] == 0).mean() * 100, "all_median": e["wait_days"].median()}
    for p in ("STFI", "plan review"):
        s = e.loc[e["path"] == p, "wait_days"]
        row[f"{p}_same_day"] = (s == 0).mean() * 100
        row[f"{p}_median"] = s.median()
    rows.append(row)
print("Era x review path:\n", pd.DataFrame(rows).set_index("era").round(1).to_string())

# ---------- Figure 2: test MAE by actual-wait band, model vs lookups ----------
seg = pd.read_csv(ROOT / "reports" / "final" / "test_segments.csv")
seg = seg[seg["by"] == "wait_band"]
order = ["0", "1-30", "31-90", "91-180", "181-365", ">365"]
names = {"0": "Same day", "1-30": "1-30 days", "31-90": "31-90 days",
         "91-180": "91-180 days", "181-365": "181-365 days", ">365": "Over 1 year"}
models = [("HGB", "HGB (deployed)", BLUE),
          ("B3 type x use x review path median", "B3 lookup (type x use x path)", ORANGE),
          ("B2 type x use median", "B2 lookup (type x use)", AQUA)]
table = seg.pivot_table(index="level", columns="model", values="mae").loc[order]
counts = seg.drop_duplicates("level").set_index("level")["n"].loc[order]
print("Figure 2 MAE by band:\n", table[[m[0] for m in models]].round(1).to_string())
print(" counts:", counts.to_dict())

fig, ax = plt.subplots(figsize=(6.3, 2.6))
n_groups, bar_h = len(order), 0.24
for j, (key, label, color) in enumerate(models):
    ys = [i + (j - 1) * (bar_h + 0.02) for i in range(n_groups)]
    vals = table[key].to_numpy()
    ax.barh(ys, vals, height=bar_h, color=color, label=label)
    for y, v in zip(ys, vals):
        ax.text(v + 3, y, f"{v:.0f}", va="center", fontsize=7, color=TEXT)
ax.set_yticks(range(n_groups),
              [f"{names[b]}  (n={counts[b]:,})" for b in order])
ax.invert_yaxis()
ax.set_xlabel("Test MAE (days)")
ax.set_xlim(0, table.to_numpy().max() * 1.12)
style_grid(ax, axis="x")
ax.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.45, 1.0), ncol=3,
          fontsize=7.5, handlelength=1.2, columnspacing=1.2)
fig.tight_layout()
fig.savefig(OUT / "test_mae_by_wait.pdf")
plt.close(fig)

print("wrote wait_by_path.pdf, test_mae_by_wait.pdf")

"""Figures for the final report (written to report/figures/ as PDF).

Run from the project folder:  python report/make_figures.py
Needs pandas and matplotlib. matplotlib is not in requirements.txt (the app does
not use it), so install it separately: pip install matplotlib.

Reads only committed files:
  data/processed/permits.csv.gz        (cleaned data, src/clean.py)
  reports/final/test_segments.csv      (test MAE by actual-wait band, src/evaluate_test.py)
Prints the numbers each figure shows, so they can be checked against the text.
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "report" / "figures"
OUT.mkdir(parents=True, exist_ok=True)

# Colors: plan-review blue as in the app; categorical slots 1-3 of the dataviz
# reference palette for the three models (validated all-pairs on white).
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


permits = pd.read_csv(ROOT / "data" / "processed" / "permits.csv.gz",
                      usecols=["Outcome", "wait_days", "AppliedYear"])
issued = permits[permits["Outcome"] == "issued"].copy()
print(f"issued permits: {len(issued):,}")

# ---------- Figure 1: distribution of the wait, in labelled bands ----------
bands = [("Same day", 0, 0), ("1-7 days", 1, 7), ("8-30 days", 8, 30),
         ("31-90 days", 31, 90), ("91-180 days", 91, 180),
         ("181-365 days", 181, 365), ("1-2 years", 366, 730),
         ("Over 2 years", 731, 10**6)]
w = issued["wait_days"]
shares = [((w >= lo) & (w <= hi)).mean() * 100 for _, lo, hi in bands]
labels = [b[0] for b in bands]
print("Figure 1 shares (%):", dict(zip(labels, [round(s, 1) for s in shares])))
print(f"  median {w.median():.0f}, p95 {w.quantile(0.95):.0f}, "
      f"same-day {(w == 0).mean() * 100:.1f}%")

fig, ax = plt.subplots(figsize=(6.3, 2.5))
x = range(len(bands))
ax.bar(x, shares, width=0.62, color=BLUE)
for xi, s in zip(x, shares):
    ax.text(xi, s + 0.6, f"{s:.1f}%", ha="center", va="bottom", fontsize=8, color=TEXT)
ax.set_xticks(list(x), [label.replace(" ", "\n", 1) for label in labels])
ax.set_ylabel("Share of issued permits (%)")
ax.set_ylim(0, max(shares) * 1.18)
style_grid(ax)
fig.tight_layout()
fig.savefig(OUT / "wait_distribution.pdf")
plt.close(fig)

# ---------- Figure 2: median wait and same-day share by year ----------
yr = issued[(issued["AppliedYear"] >= 2015) & (issued["AppliedYear"] <= 2025)]
by_year = yr.groupby("AppliedYear")["wait_days"].agg(
    median="median", same_day=lambda s: (s == 0).mean() * 100, n="size")
print("Figure 2 by year:\n", by_year.round(1).to_string())

fig, (a1, a2) = plt.subplots(1, 2, figsize=(6.3, 2.4))
years = by_year.index.to_numpy()
for ax, col, title, unit in [(a1, "median", "Median wait (days)", ""),
                             (a2, "same_day", "Issued the same day (%)", "%")]:
    ax.axvspan(2019.5, 2020.5, color="#f1f1f1", zorder=0)
    ax.plot(years, by_year[col], color=BLUE, linewidth=2, marker="o",
            markersize=4.5, markeredgecolor="white", markeredgewidth=1)
    ax.set_title(title, loc="left")
    ax.set_xticks([2015, 2017, 2019, 2021, 2023, 2025])
    ax.set_ylim(0, by_year[col].max() * 1.25)
    style_grid(ax)
    first, last = by_year[col].iloc[0], by_year[col].iloc[-1]
    ax.annotate(f"{first:.0f}{unit}", (years[0], first), textcoords="offset points",
                xytext=(0, 7), ha="center", fontsize=8, color=TEXT)
    ax.annotate(f"{last:.0f}{unit}", (years[-1], last), textcoords="offset points",
                xytext=(0, 7), ha="center", fontsize=8, color=TEXT)
a1.text(2020, a1.get_ylim()[1] * 0.06, "2020", ha="center", fontsize=7.5, color=TEXT2)
a2.text(2020, a2.get_ylim()[1] * 0.06, "2020", ha="center", fontsize=7.5, color=TEXT2)
fig.supxlabel("Year SDCI accepted the application", fontsize=8.5, color=TEXT2)
fig.tight_layout()
fig.savefig(OUT / "by_year.pdf")
plt.close(fig)

# ---------- Figure 3: test MAE by actual-wait band, model vs lookups ----------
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
print("Figure 3 MAE by band:\n", table[[m[0] for m in models]].round(1).to_string())
print(" counts:", counts.to_dict())

fig, ax = plt.subplots(figsize=(6.3, 2.9))
n_groups, n_models, bar_h = len(order), len(models), 0.24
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

print("wrote", ", ".join(p.name for p in sorted(OUT.glob("*.pdf"))))

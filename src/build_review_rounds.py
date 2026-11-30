"""Review rounds per permit, for the app's "how many review rounds" breakdown.

`NumberReviewCycles` is filled only after review, so it is never a model input (plan, problem 7;
it is not in features.ALLOWED_RAW and clean.py does not read it). The app uses it only to describe
what happened to similar past plan-review permits, which splits the wide plan-review range into
"2 rounds ~2 months, 3 rounds ~3.5 months, 4 or more ~7 months" (docs/data_investigation_log.md
sections 11.7 and 12). The cleaned data and the deployed model are unchanged.

Run from the project folder (after clean.py):
    .venv/Scripts/python src/build_review_rounds.py
Writes data/processed/review_rounds.csv.gz (PermitNum, review_rounds)
"""
import pandas as pd

import config as C

OUT = C.PROCESSED_DIR / "review_rounds.csv.gz"


def main():
    raw = pd.read_csv(C.RAW_SNAPSHOT, dtype=str, usecols=["permitnum", "numberreviewcycles"], low_memory=False)
    permits = pd.read_csv(C.PERMITS_PATH, dtype={"PermitNum": str}, usecols=["PermitNum"])
    out = (permits.merge(raw, left_on="PermitNum", right_on="permitnum", how="left")
           .assign(review_rounds=lambda d: pd.to_numeric(d["numberreviewcycles"], errors="coerce").astype("Int64"))
           [["PermitNum", "review_rounds"]])
    out.to_csv(OUT, index=False, compression="gzip")
    filled = out["review_rounds"].notna()
    print(f"wrote {OUT.relative_to(C.ROOT)}: {len(out):,} permits, review rounds filled for {filled.sum():,} "
          f"({filled.mean():.1%}); distribution {out['review_rounds'].value_counts().sort_index().head(8).to_dict()}")


if __name__ == "__main__":
    main()

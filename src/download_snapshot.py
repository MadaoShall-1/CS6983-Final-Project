"""Download a full, frozen snapshot of Seattle Building Permits (dataset 76t5-zqzr).

Run from the project folder:
    .venv/Scripts/python src/download_snapshot.py            # label = today's date
    .venv/Scripts/python src/download_snapshot.py 2026-11-18

Writes data/raw/snapshot_<label>/:
    building_permits_full.csv.gz  every column, every row, values kept as raw text
    snapshot_info.json            row count, SHA-256, query, download time, and the
                                  dataset's own column definitions
An existing snapshot folder is never overwritten, so results stay reproducible.
"""
import datetime as dt
import gzip
import hashlib
import io
import json
import sys
from urllib.parse import urlencode
from urllib.request import Request, urlopen

import pandas as pd

import config as C

DATA_URL = "https://data.seattle.gov/resource/76t5-zqzr"
META_URL = "https://data.seattle.gov/api/views/76t5-zqzr.json"
HEADERS = {"User-Agent": "CS6983-course-project/1.0"}
PAGE = 50_000


def fetch(url: str) -> bytes:
    with urlopen(Request(url, headers=HEADERS), timeout=600) as resp:
        return resp.read()


def main() -> None:
    label = sys.argv[1] if len(sys.argv) > 1 else dt.date.today().isoformat()
    out_dir = C.ROOT / "data" / "raw" / f"snapshot_{label}"
    if out_dir.exists():
        raise SystemExit(f"{out_dir} already exists; refusing to overwrite a frozen snapshot.")

    meta = json.loads(fetch(META_URL))
    count_rows = json.loads(fetch(f"{DATA_URL}.json?" + urlencode({"$select": "count(*)"})))
    expected = int(next(iter(count_rows[0].values())))
    print(f"Dataset reports {expected:,} rows; last updated "
          f"{dt.datetime.fromtimestamp(meta['rowsUpdatedAt'], dt.UTC):%Y-%m-%d %H:%M} UTC")

    pages = []
    for offset in range(0, expected, PAGE):
        query = urlencode({"$order": "permitnum", "$limit": PAGE, "$offset": offset})
        raw = fetch(f"{DATA_URL}.csv?{query}").decode("utf-8")
        page = pd.read_csv(io.StringIO(raw), dtype=str, keep_default_na=False)
        pages.append(page)
        print(f"  rows {offset:,}-{offset + len(page):,}")
    df = pd.concat(pages, ignore_index=True)

    assert len(df) == expected, f"downloaded {len(df):,} rows, expected {expected:,}"
    assert df["permitnum"].is_unique, "PermitNum is not unique"

    out_dir.mkdir(parents=True)
    path = out_dir / "building_permits_full.csv.gz"
    buf = io.BytesIO()
    with gzip.GzipFile(fileobj=buf, mode="wb", mtime=0) as gz:
        gz.write(df.to_csv(index=False).encode("utf-8"))
    path.write_bytes(buf.getvalue())

    info = {
        "label": label,
        "downloaded_utc": dt.datetime.now(dt.UTC).isoformat(timespec="seconds"),
        "dataset_rows_updated_utc": dt.datetime.fromtimestamp(meta["rowsUpdatedAt"], dt.UTC).isoformat(),
        "source": f"{DATA_URL}.csv ($order=permitnum, pages of {PAGE})",
        "rows": len(df),
        "columns": list(df.columns),
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "column_definitions": {c["fieldName"]: {"name": c["name"], "type": c["dataTypeName"],
                                                "description": c.get("description", "")}
                               for c in meta["columns"]},
    }
    (out_dir / "snapshot_info.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    print(f"Saved {len(df):,} rows x {df.shape[1]} columns to {path} (sha256 {info['sha256'][:12]}...)")


if __name__ == "__main__":
    main()

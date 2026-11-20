"""Shared paths and constants for the Seattle Permit Planner project."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# Frozen full snapshot (41 columns), downloaded by src/download_snapshot.py.
RAW_DIR = ROOT / "data" / "raw" / "snapshot_2026-11-18"
RAW_SNAPSHOT = RAW_DIR / "building_permits_full.csv.gz"
SNAPSHOT_INFO = RAW_DIR / "snapshot_info.json"   # SHA-256 and official field definitions
DATA_DATE = "2026-11-17"                          # dataset rows last updated

PROCESSED_DIR = ROOT / "data" / "processed"
PERMITS_PATH = PROCESSED_DIR / "permits.csv.gz"
AUDIT_PATH = PROCESSED_DIR / "issuance_audit.csv"
CLEAN_SUMMARY_PATH = PROCESSED_DIR / "clean_summary.json"

REPORTS_DIR = ROOT / "reports"
INVESTIGATION_PATH = REPORTS_DIR / "data_checks" / "dataset_investigation.json"

SEED = 42

# Chronological split by application date. Training starts in 2015 (decided
# 2026-11-18 from reports/experiments/window_start.json). Applications from
# LABEL_CUTOFF on are excluded because many are not issued yet (right-censoring).
TIME_TRAIN_START = "2015-01-01"
VAL_START = "2023-07-01"
TEST_START = "2024-07-01"
LABEL_CUTOFF = "2025-07-01"
FOLLOWUP_MIN_DAYS = 540   # 95.4% of eventual issues happen within 540 days (2018-22 cohorts)

INTERVAL_LEVEL = 0.80

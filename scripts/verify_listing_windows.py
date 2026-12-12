"""Cross-check constructed listing windows against an official export.

Supply a CSV with columns ticker, exchange, listing_start, listing_end.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from vci_panel_dml_v2 import LISTING_WINDOWS_FILE, RESULTS_DIR


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--official", required=True, type=Path)
    parser.add_argument("--out", type=Path, default=RESULTS_DIR / "official_listing_crosswalk.csv")
    args = parser.parse_args()
    official = pd.read_csv(args.official)
    required = {"ticker", "exchange", "listing_start", "listing_end"}
    missing = required.difference(official.columns)
    if missing:
        raise ValueError(f"Official file is missing columns: {sorted(missing)}")
    constructed = pd.read_csv(LISTING_WINDOWS_FILE)
    for frame in [official, constructed]:
        frame["ticker"] = frame["ticker"].astype(str).str.upper().str.strip()
        frame["exchange"] = frame["exchange"].astype(str).str.upper().str.strip()
        frame["listing_start"] = pd.to_datetime(frame["listing_start"], errors="coerce")
        frame["listing_end"] = pd.to_datetime(frame["listing_end"], errors="coerce").fillna(pd.Timestamp("2099-12-31"))
    official = official.dropna(subset=["ticker", "exchange", "listing_start"])
    constructed = constructed.dropna(subset=["ticker", "exchange", "listing_start"])
    left = constructed.rename(columns={"listing_start": "constructed_start", "listing_end": "constructed_end"})
    right = official.rename(columns={"listing_start": "official_start", "listing_end": "official_end"})
    out = left.merge(right[["ticker", "exchange", "official_start", "official_end"]], on=["ticker", "exchange"], how="outer", indicator=True)
    out["start_days"] = (out["constructed_start"] - out["official_start"]).dt.days
    out["end_days"] = (out["constructed_end"] - out["official_end"]).dt.days
    out["status"] = out["_merge"].map({"both": "matched_key", "left_only": "constructed_only", "right_only": "official_only"})
    args.out.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.out, index=False, encoding="utf-8-sig")
    print(f"Wrote {args.out}: {len(out)} rows; matched keys={(out['status'] == 'matched_key').sum()}")


if __name__ == "__main__":
    main()

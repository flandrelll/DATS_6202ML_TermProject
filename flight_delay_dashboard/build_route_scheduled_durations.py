"""Export directional historical BTS scheduled block-time references.

Usage:
  python build_route_scheduled_durations.py "C:/path/to/bts_sample.csv.gz"

This is a HISTORICAL REFERENCE (not a verified flight-specific schedule).
CRS_ELAPSED_TIME is in minutes and is different from actual airborne time.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import pandas as pd


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="BTS CSV/CSV.GZ containing ORIGIN, DEST, CRS_ELAPSED_TIME")
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parent / "data" / "route_scheduled_durations.csv")
    parser.add_argument("--min-flights", type=int, default=10, help="Minimum records per directional route (default 10)")
    args = parser.parse_args()
    if args.min_flights < 1:
        parser.error("--min-flights must be >= 1")
    if not args.source.is_file():
        parser.error(f"Data source does not exist: {args.source}")
    data = pd.read_csv(args.source, usecols=["ORIGIN", "DEST", "CRS_ELAPSED_TIME"], low_memory=False)
    data["ORIGIN"] = data["ORIGIN"].astype("string").str.strip().str.upper()
    data["DEST"] = data["DEST"].astype("string").str.strip().str.upper()
    data["CRS_ELAPSED_TIME"] = pd.to_numeric(data["CRS_ELAPSED_TIME"], errors="coerce")
    valid = (data["ORIGIN"].str.fullmatch(r"[A-Z]{3}").fillna(False)
             & data["DEST"].str.fullmatch(r"[A-Z]{3}").fillna(False)
             & data["ORIGIN"].ne(data["DEST"]).fillna(False)
             & data["CRS_ELAPSED_TIME"].between(30, 1440))
    data = data.loc[valid]
    if data.empty:
        raise ValueError("No valid scheduled elapsed time records")
    result = (data.groupby(["ORIGIN", "DEST"])["CRS_ELAPSED_TIME"]
              .agg(MEDIAN_MINUTES="median", N_FLIGHTS="size",
                   P10_MINUTES=lambda x: x.quantile(.1),
                   P90_MINUTES=lambda x: x.quantile(.9))
              .reset_index())
    result = result.loc[result["N_FLIGHTS"] >= args.min_flights].sort_values(["ORIGIN", "DEST"])
    if result.empty:
        raise ValueError("No routes met the minimum sample threshold")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(args.output, index=False, float_format="%.2f")
    print(f"Saved {len(result):,} directional routes to: {args.output}")
    print("Historical BTS scheduled block time only; not an actual flight schedule.")
    match = result.loc[(result.ORIGIN == "JFK") & (result.DEST == "LAX")]
    if not match.empty:
        item = match.iloc[0]
        print(f"JFK -> LAX median {item.MEDIAN_MINUTES:.1f} min (n={int(item.N_FLIGHTS):,})")


if __name__ == "__main__":
    main()

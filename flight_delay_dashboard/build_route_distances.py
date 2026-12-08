"""Build a BTS route-distance lookup for the Flight Delay Streamlit dashboard.

Run from any working directory:
    python build_route_distances.py "C:/path/to/bts_weather_Maurice_combined_sample.csv.gz"

By default, writes data/route_distances.csv relative to the location of this script.
Uses the median observed BTS DISTANCE for each directional ORIGIN/DEST pair.
No flight or passenger data is written to the output.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import pandas as pd


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="BTS sample CSV or CSV.GZ with ORIGIN, DEST and DISTANCE")
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parent / "data" / "route_distances.csv")
    args = parser.parse_args()
    if not args.source.is_file():
        parser.error(f"Source file not found: {args.source}")

    # Load only the columns needed for the route lookup.
    data = pd.read_csv(args.source, usecols=["ORIGIN", "DEST", "DISTANCE"], low_memory=False)
    data["ORIGIN"] = data["ORIGIN"].astype("string").str.strip().str.upper()
    data["DEST"] = data["DEST"].astype("string").str.strip().str.upper()
    data["DISTANCE"] = pd.to_numeric(data["DISTANCE"], errors="coerce")
    data = data.loc[
        data["ORIGIN"].str.fullmatch(r"[A-Z]{3}").fillna(False)
        & data["DEST"].str.fullmatch(r"[A-Z]{3}").fillna(False)
        & data["DISTANCE"].between(1, 10000)
        & (data["ORIGIN"] != data["DEST"])
    ]
    if data.empty:
        raise ValueError("No valid route-distance records in source file")
    routes = (data.groupby(["ORIGIN", "DEST"], as_index=False)["DISTANCE"]
              .median().sort_values(["ORIGIN", "DEST"]))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    routes.to_csv(args.output, index=False)
    print(f"Wrote {len(routes):,} directional routes to {args.output}")
    print("Values are median BTS DISTANCE values, not airport great-circle distances.")


if __name__ == "__main__":
    main()

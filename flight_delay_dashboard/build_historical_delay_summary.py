#%%
"""Generate daily BTS historical-delay aggregates for the Streamlit dashboard.

Example (from repository root):
  python flight_delay_dashboard/build_historical_delay_summary.py \
    --source data/processed_data/bts_weather_2024_2025_clean_exploratory.csv.gz

No network access or API key is needed. Raw data is read in chunks.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import pandas as pd

REQUIRED = ["FL_DATE", "ORIGIN", "DEST", "CANCELLED", "DIVERTED", "ARR_DELAY"]
GROUP = ["FL_DATE", "ORIGIN", "DEST", "OP_UNIQUE_CARRIER"]
OUT_COLUMNS = GROUP + ["N_FLIGHTS", "N_DELAY_ELIGIBLE", "N_DELAYED", "SUM_ARR_DELAY"]


def build(source: Path, output: Path, chunksize: int = 200_000) -> None:
    if not source.is_file():
        raise FileNotFoundError(f"Source not found: {source}")
    headers = pd.read_csv(source, nrows=0).columns.tolist()
    missing = set(REQUIRED).difference(headers)
    if missing:
        raise ValueError(f"Source CSV is missing required columns: {sorted(missing)}")
    if "OP_UNIQUE_CARRIER" not in headers:
        raise ValueError("Source CSV must contain OP_UNIQUE_CARRIER for carrier-level grouping")
    selected = REQUIRED + ["OP_UNIQUE_CARRIER"]
    parts: list[pd.DataFrame] = []
    read_count = 0
    for chunk in pd.read_csv(source, usecols=selected, chunksize=chunksize, low_memory=False):
        read_count += len(chunk)
        chunk["FL_DATE"] = pd.to_datetime(chunk["FL_DATE"], errors="coerce").dt.date
        for col in ("ORIGIN", "DEST", "OP_UNIQUE_CARRIER"):
            chunk[col] = chunk[col].astype("string").str.strip().str.upper()
        chunk = chunk.dropna(subset=GROUP)
        chunk = chunk.loc[chunk["FL_DATE"].notna() & chunk["ORIGIN"].ne("") & chunk["DEST"].ne("") & chunk["OP_UNIQUE_CARRIER"].ne("")].copy()
        if chunk.empty:
            continue
        cancelled = pd.to_numeric(chunk["CANCELLED"], errors="coerce")
        diverted = pd.to_numeric(chunk["DIVERTED"], errors="coerce")
        delay = pd.to_numeric(chunk["ARR_DELAY"], errors="coerce")
        eligible = cancelled.eq(0) & diverted.eq(0) & delay.notna()
        chunk["N_FLIGHTS"] = 1
        chunk["N_DELAY_ELIGIBLE"] = eligible.astype("int64")
        chunk["N_DELAYED"] = (eligible & delay.ge(15)).astype("int64")
        chunk["SUM_ARR_DELAY"] = delay.where(eligible, 0).astype("float64")
        grouped = chunk.groupby(GROUP, observed=True, dropna=False, as_index=False)[OUT_COLUMNS[4:]].sum()
        parts.append(grouped)
        print(f"Read {read_count:,} input rows", flush=True)
    if not parts:
        raise ValueError("No valid flight rows found; output not written")
    summary = pd.concat(parts, ignore_index=True).groupby(GROUP, observed=True, as_index=False)[OUT_COLUMNS[4:]].sum()
    summary = summary.sort_values(GROUP).reset_index(drop=True)
    if not (summary.N_DELAYED.le(summary.N_DELAY_ELIGIBLE) & summary.N_DELAY_ELIGIBLE.le(summary.N_FLIGHTS)).all():
        raise AssertionError("Invalid aggregated counts")
    output.parent.mkdir(parents=True, exist_ok=True)
    summary.to_csv(output, index=False, float_format="%.6f")
    print(f"Created {output} ({len(summary):,} aggregated rows; {summary.N_FLIGHTS.sum():,} flights)")
    print(f"Coverage: {summary.FL_DATE.min()} to {summary.FL_DATE.max()}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True, help="Cleaned BTS .csv or .csv.gz input")
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parent / "data" / "historical_delay_summary.csv")
    parser.add_argument("--chunksize", type=int, default=200_000)
    args = parser.parse_args()
    if args.chunksize < 1:
        parser.error("--chunksize must be positive")
    build(args.source, args.output, args.chunksize)


if __name__ == "__main__":
    main()

#%%
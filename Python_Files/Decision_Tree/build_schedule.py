"""
Builds the schedule lookup table the Streamlit app uses to find a flight's legs.

Run:  python build_schedule.py

Why: BTS data is historical, so the app INFERS a flight's schedule from how that carrier
and flight number operated on the same weekday in the most recent weeks of data. Airlines
repeat their schedules weekly, so this works well, but it is an inference, not a live
schedule. Use the FULL filtered files (not the 3% sample) or most lookups will find nothing.
"""

import json
from datetime import date

import pandas as pd

import flight_common as fc

LOOKBACK_DAYS = 56          # use the most recent 8 weeks of data
CHUNK_ROWS = 500_000
USECOLS = ["FL_DATE", "OP_UNIQUE_CARRIER", "OP_CARRIER_FL_NUM", "ORIGIN", "DEST",
           "DEP_MINUTES", "ARR_MINUTES", "CRS_ELAPSED_TIME", "DISTANCE"]
KEYS = ["OP_UNIQUE_CARRIER", "OP_CARRIER_FL_NUM", "ORIGIN", "DEST", "dow",
        "DEP_MINUTES", "ARR_MINUTES", "CRS_ELAPSED_TIME", "DISTANCE"]


def find_sources():
    full = [p for p in sorted(fc.DATA_DIR.glob("bts_weather_2024_2025_clean_exploratory_revised*.csv"))
            if "sample" not in p.name and "combined" not in p.name]
    if full:
        return full, False
    sample = sorted(fc.DATA_DIR.glob("*combined_sample*.csv"))
    if not sample:
        raise FileNotFoundError(f"No BTS files found in {fc.DATA_DIR}")
    print("WARNING: using the 3% sample. Most flights will be missing from the lookup.\n"
          "         Point DATA_DIR at the FULL filtered files for the real app.")
    return sample[:1], True


def main():
    sources, is_sample = find_sources()
    print("Reading:", ", ".join(p.name for p in sources))

    latest = max(pd.to_datetime(chunk["FL_DATE"]).max()
                 for p in sources for chunk in pd.read_csv(p, usecols=["FL_DATE"], chunksize=CHUNK_ROWS))
    cutoff = pd.Timestamp.min if is_sample else latest - pd.Timedelta(days=LOOKBACK_DAYS)

    parts = []
    for p in sources:
        for chunk in pd.read_csv(p, usecols=USECOLS, chunksize=CHUNK_ROWS, low_memory=False):
            chunk["FL_DATE"] = pd.to_datetime(chunk["FL_DATE"])
            chunk = chunk[chunk["FL_DATE"] >= cutoff]
            chunk["dow"] = chunk["FL_DATE"].dt.dayofweek
            parts.append(chunk)
    data = pd.concat(parts, ignore_index=True)
    sched = (data.groupby(KEYS, as_index=False)
                 .agg(times_seen=("FL_DATE", "size"), last_seen=("FL_DATE", "max")))
    sched["last_seen"] = sched["last_seen"].dt.date.astype(str)

    fc.ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    sched.to_csv(fc.SCHEDULE_FILE, index=False)
    meta = {"latest_data_date": str(latest.date()), "lookback_days": None if is_sample else LOOKBACK_DAYS,
            "source_files": [p.name for p in sources], "is_sample": is_sample,
            "built_on": str(date.today()), "rows": int(len(sched))}
    (fc.ARTIFACT_DIR / "schedule_meta.json").write_text(json.dumps(meta, indent=2))
    print(f"Wrote {len(sched):,} schedule rows to {fc.SCHEDULE_FILE}")
    print(f"Latest flight date in the data: {latest.date()}")


if __name__ == "__main__":
    main()

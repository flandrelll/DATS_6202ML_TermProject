# Filter the big BTS + weather CSV down to selected ORIGIN airports.
# Reads in chunks so it never loads all 3 million rows into memory at once.

from pathlib import Path
import pandas as pd

# ----- settings you may want to change -----
DATA_DIR = Path(
    r"C:\Users\gator\OneDrive\Documents\My Classes\FY27\Fall 2026"
    r"\DATS 6202_Machine Learning I Algorithm Analysis\Final Project\Data"
)
INPUT_FILE = DATA_DIR / "bts_weather_2024_2025_clean_exploratory.tmp.csv"
OUTPUT_FILE = DATA_DIR / "bts_weather_2024_2025_clean_exploratory_revised_2.csv"
SAMPLE_FILE = DATA_DIR / "bts_weather_2024_2025_clean_exploratory_revised_sample_2.csv"

AIRPORTS = ["AUS", "BNA", "BOS", "BWI", "JFK", "MIA",
            "MSP", "PHL", "PIT", "SAT", "SEA", "SFO", "STL"]

CHUNK_ROWS = 500_000   # rows read per chunk
SAMPLE_FRAC = 0.03     # ~3% random sample of the kept rows, small enough to attach
# -------------------------------------------

# Start clean so re-running the script never appends to an old file
for f in (OUTPUT_FILE, SAMPLE_FILE):
    if f.exists():
        f.unlink()

total_rows = 0
kept_rows = 0
origin_counts = pd.Series(dtype="int64")   # every ORIGIN in the file, for the check at the end
first_chunk = True

for chunk in pd.read_csv(INPUT_FILE, chunksize=CHUNK_ROWS, low_memory=False):
    total_rows += len(chunk)
    origin_counts = origin_counts.add(chunk["ORIGIN"].value_counts(), fill_value=0)

    kept = chunk[chunk["ORIGIN"].isin(AIRPORTS)]
    kept_rows += len(kept)

    # Append the filtered rows (write the header only once)
    kept.to_csv(OUTPUT_FILE, mode="a", header=first_chunk, index=False)

    # Small random sample for attaching to Claude
    kept.sample(frac=SAMPLE_FRAC, random_state=42).to_csv(
        SAMPLE_FILE, mode="a", header=first_chunk, index=False
    )
    first_chunk = False

# ----- checks -----
print(f"Rows read:  {total_rows:,}")
print(f"Rows kept:  {kept_rows:,}")
print(f"Filtered file: {OUTPUT_FILE.name}  ({OUTPUT_FILE.stat().st_size / 1e6:,.0f} MB)")
print(f"Sample file:   {SAMPLE_FILE.name}  ({SAMPLE_FILE.stat().st_size / 1e6:,.0f} MB)")

out = pd.read_csv(OUTPUT_FILE, usecols=["ORIGIN"])
print("\nRows per ORIGIN in the filtered file:")
print(out["ORIGIN"].value_counts())

# The airports still left over, handy for the next batch
remaining = sorted(set(origin_counts.index) - set(AIRPORTS))
print(f"\nORIGIN airports not in this batch ({len(remaining)}): {remaining}")

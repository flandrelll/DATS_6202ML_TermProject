#%%

from pathlib import Path

import pandas as pd


# ============================================================
# 1. Set project paths
# ============================================================

PROJECT_ROOT = Path(
    r"C:\Users\sakuy\Documents\GitHub\DATS_6202ML_TermProject"
)

SAMPLE_DIR = (
    PROJECT_ROOT
    / "data"
    / "processed_data"
    / "samples"
)

OUTPUT_FILE = (
    PROJECT_ROOT
    / "data"
    / "processed_data"
    / "bts_weather_Maurice_combined_sample.csv.gz"
)

print("Project root:", PROJECT_ROOT)
print("Sample folder:", SAMPLE_DIR)
print("Output file:", OUTPUT_FILE)


# ============================================================
# 2. Find the two sample files
# ============================================================

if not SAMPLE_DIR.exists():
    raise FileNotFoundError(
        f"Sample folder not found:\n{SAMPLE_DIR}"
    )

sample_files = sorted(
    SAMPLE_DIR.glob("*.csv")
)

if len(sample_files) != 2:
    raise ValueError(
        f"Expected exactly 2 CSV files in:\n"
        f"{SAMPLE_DIR}\n\n"
        f"Found {len(sample_files)} files:\n"
        f"{[file.name for file in sample_files]}"
    )

if OUTPUT_FILE.exists():
    raise FileExistsError(
        f"Output already exists:\n{OUTPUT_FILE}\n\n"
        "The existing file was not overwritten."
    )

print("\n========== FILES FOUND ==========")

for file in sample_files:
    print(file.name)


# ============================================================
# 3. Read and combine
# ============================================================

frames = []

for file in sample_files:

    df = pd.read_csv(
        file,
        low_memory=False,
    )

    print(f"{file.name}: {len(df):,} rows")

    frames.append(df)


# Confirm that the two files contain the same columns.
columns_1 = set(frames[0].columns)
columns_2 = set(frames[1].columns)

if columns_1 != columns_2:

    print("\nOnly in the first file:")
    print(sorted(columns_1 - columns_2))

    print("\nOnly in the second file:")
    print(sorted(columns_2 - columns_1))

    raise ValueError(
        "The two sample files have different columns. "
        "The output file was not saved."
    )


combined = pd.concat(
    frames,
    ignore_index=True,
)

print(f"\nCombined rows: {len(combined):,}")
print(f"Number of columns: {len(combined.columns)}")


# ============================================================
# 4. Check possible duplicate flights
# ============================================================

flight_key = [
    "FL_DATE",
    "OP_UNIQUE_CARRIER",
    "OP_CARRIER_FL_NUM",
    "ORIGIN",
    "DEST",
    "CRS_DEP_TIME",
]

missing_key_columns = [
    column
    for column in flight_key
    if column not in combined.columns
]

if missing_key_columns:
    raise ValueError(
        f"Missing flight key columns: {missing_key_columns}"
    )

duplicate_rows = combined.duplicated(
    subset=flight_key,
    keep=False,
)

duplicate_count = int(
    duplicate_rows.sum()
)

print("\n========== DUPLICATE CHECK ==========")
print(
    f"Rows with a repeated flight key: "
    f"{duplicate_count:,}"
)

if duplicate_count > 0:

    print("\nExample repeated keys:")
    print(
        combined.loc[
            duplicate_rows,
            flight_key,
        ]
        .head(10)
        .to_string(index=False)
    )

    raise ValueError(
        "Possible duplicate flights found. "
        "The output file was not saved."
    )


# ============================================================
# 5. Save the combined sample
# ============================================================

combined.to_csv(
    OUTPUT_FILE,
    index=False,
    compression="gzip",
)

print("\n========== MERGE COMPLETE ==========")
print(f"Combined flights: {len(combined):,}")
print(f"Saved to: {OUTPUT_FILE}")
# %%

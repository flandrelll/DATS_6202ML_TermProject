#%%
from pathlib import Path
import gzip

import pandas as pd


# ============================================================
# 1. File paths
# ============================================================

# Save this Python file in the project folder.
project_folder = Path(__file__).resolve().parent

data_folder = project_folder / "data"
output_folder = project_folder / "processed_data"

output_folder.mkdir(exist_ok=True)

output_file = (
    output_folder / "bts_2024_2025_25_airports.csv.gz"
)

temp_file = (
    output_folder / "bts_processing_tmp.csv.gz"
)


#%%
# ============================================================
# 2. Selected airports
# ============================================================

selected_airports = [
    # West
    "DEN", "PHX", "LAX", "SFO", "SEA",

    # Southwest
    "DFW", "IAH", "AUS", "SAT", "ABQ",

    # Midwest
    "ORD", "DTW", "MSP", "STL", "MCI",

    # Southeast
    "ATL", "CLT", "MIA", "MCO", "BNA",

    # Northeast
    "JFK", "BOS", "PHL", "BWI", "PIT",
]


#%%
# ============================================================
# 3. Columns to keep
# ============================================================

required_columns = [
    "FL_DATE",
    "OP_UNIQUE_CARRIER",
    "OP_CARRIER_FL_NUM",
    "ORIGIN",
    "DEST",
    "CRS_DEP_TIME",
    "CRS_ARR_TIME",
    "CRS_ELAPSED_TIME",
    "DISTANCE",
    "CANCELLED",
    "DIVERTED",
    "ARR_DELAY",
    "ARR_DEL15",
]


#%%
# ============================================================
# 4. Check expected monthly files
# ============================================================

months = pd.period_range(
    start="2024-01",
    end="2025-12",
    freq="M"
)

files = [
    data_folder / f"{month.year}{month.month:02d}.csv"
    for month in months
]

missing_files = [
    file.name
    for file in files
    if not file.exists()
]

if missing_files:
    raise FileNotFoundError(
        "These files were not found in the data folder:\n"
        + "\n".join(missing_files)
    )

# Protect an existing output from being overwritten.
if output_file.exists():
    raise FileExistsError(
        f"Output already exists:\n{output_file}\n\n"
        "Rename or move it before running the script again."
    )

if temp_file.exists():
    raise FileExistsError(
        f"Temporary file already exists:\n{temp_file}\n\n"
        "Please check the previous run before removing it."
    )

print(f"Found {len(files)} monthly files.")
print(f"Selected airports: {len(selected_airports)}")
print(f"Output file: {output_file}")


#%%
# ============================================================
# 5. Read, filter, preprocess, and combine
# ============================================================

chunk_size = 100_000

total_raw_rows = 0
total_selected_rows = 0
total_invalid_dates = 0
total_target_disagreements = 0

total_cancel_candidates = 0
total_delay_class_candidates = 0
total_delay_reg_candidates = 0

header_written = False

try:
    # Open a temporary compressed file.
    # The final filename will be created only if processing succeeds.
    with gzip.open(
        temp_file,
        mode="wt",
        encoding="utf-8",
        newline=""
    ) as output:

        for file in files:
            print(f"\nProcessing {file.name} ...")

            # Check required columns in this month.
            available_columns = pd.read_csv(
                file,
                nrows=0
            ).columns.tolist()

            missing_columns = [
                col for col in required_columns
                if col not in available_columns
            ]

            if missing_columns:
                raise ValueError(
                    f"{file.name} is missing columns: "
                    f"{missing_columns}"
                )

            file_raw_rows = 0
            file_selected_rows = 0

            chunks = pd.read_csv(
                file,
                usecols=required_columns,
                dtype={
                    "OP_UNIQUE_CARRIER": "string",
                    "OP_CARRIER_FL_NUM": "string",
                    "ORIGIN": "string",
                    "DEST": "string",
                },
                chunksize=chunk_size,
                low_memory=False
            )

            for chunk in chunks:

                file_raw_rows += len(chunk)

                # Keep flights where BOTH airports are selected.
                origin_selected = chunk["ORIGIN"].isin(
                    selected_airports
                )

                destination_selected = chunk["DEST"].isin(
                    selected_airports
                )

                chunk = chunk[
                    origin_selected & destination_selected
                ].copy()

                if chunk.empty:
                    continue

                file_selected_rows += len(chunk)

                # Convert flight dates.
                chunk["FL_DATE"] = pd.to_datetime(
                    chunk["FL_DATE"],
                    errors="coerce"
                )

                invalid_dates = chunk["FL_DATE"].isna().sum()
                total_invalid_dates += invalid_dates

                # Check whether valid dates match the filename.
                expected_month = pd.Period(
                    f"{file.stem[:4]}-{file.stem[4:]}",
                    freq="M"
                )

                valid_dates = chunk["FL_DATE"].dropna()

                wrong_month_count = (
                    valid_dates.dt.to_period("M")
                    != expected_month
                ).sum()

                if wrong_month_count > 0:
                    raise ValueError(
                        f"{file.name} has {wrong_month_count} "
                        "selected rows from a different month."
                    )

                # Calendar features
                chunk["YEAR"] = chunk["FL_DATE"].dt.year
                chunk["MONTH"] = chunk["FL_DATE"].dt.month

                # Monday = 0, Sunday = 6
                chunk["WEEKDAY"] = (
                    chunk["FL_DATE"].dt.dayofweek
                )

                # Check that the two arrival delay targets agree.
                both_targets_known = (
                    chunk["ARR_DELAY"].notna()
                    & chunk["ARR_DEL15"].isin([0, 1])
                )

                expected_label = (
                    chunk.loc[
                        both_targets_known,
                        "ARR_DELAY"
                    ] >= 15
                ).astype(int)

                actual_label = chunk.loc[
                    both_targets_known,
                    "ARR_DEL15"
                ]

                target_disagreements = (
                    expected_label != actual_label
                ).sum()

                total_target_disagreements += (
                    target_disagreements
                )

                # Cancellation model candidates:
                # Keep canceled AND non-canceled flights.
                eligible_cancel = (
                    chunk["FL_DATE"].notna()
                    & chunk["CANCELLED"].isin([0, 1])
                )

                # Arrival delay models:
                # Exclude canceled/diverted flights and rows
                # without valid arrival outcomes.
                eligible_delay_class = (
                    chunk["FL_DATE"].notna()
                    & (chunk["CANCELLED"] == 0)
                    & (chunk["DIVERTED"] == 0)
                    & chunk["ARR_DELAY"].notna()
                    & chunk["ARR_DEL15"].isin([0, 1])
                )

                # Conditional regression:
                # Predict minutes IF arrival delay is >= 15.
                eligible_delay_reg = (
                    eligible_delay_class
                    & (chunk["ARR_DELAY"] >= 15)
                )

                chunk["ELIGIBLE_CANCEL"] = (
                    eligible_cancel.astype(int)
                )

                chunk["ELIGIBLE_DELAY_CLASS"] = (
                    eligible_delay_class.astype(int)
                )

                chunk["ELIGIBLE_DELAY_REG"] = (
                    eligible_delay_reg.astype(int)
                )

                total_cancel_candidates += (
                    chunk["ELIGIBLE_CANCEL"].sum()
                )

                total_delay_class_candidates += (
                    chunk["ELIGIBLE_DELAY_CLASS"].sum()
                )

                total_delay_reg_candidates += (
                    chunk["ELIGIBLE_DELAY_REG"].sum()
                )

                # Write this filtered chunk to the same output file.
                chunk.to_csv(
                    output,
                    index=False,
                    header=not header_written
                )

                header_written = True

            total_raw_rows += file_raw_rows
            total_selected_rows += file_selected_rows

            print(f"  Raw rows:      {file_raw_rows:,}")
            print(f"  Selected rows: {file_selected_rows:,}")

    if not header_written:
        raise ValueError(
            "No flights matched both selected airport lists."
        )

    # Rename the completed temporary file.
    temp_file.rename(output_file)

except Exception:
    # If processing fails, remove the incomplete temporary file.
    if temp_file.exists():
        temp_file.unlink()

    raise


#%%
# ============================================================
# 6. Processing summary
# ============================================================

print("\n========== PROCESSING COMPLETE ==========")

print(f"Raw records read:                 {total_raw_rows:,}")
print(f"Selected records saved:            {total_selected_rows:,}")
print(f"Selected rows with invalid dates:  {total_invalid_dates:,}")

print(
    "ARR_DELAY / ARR_DEL15 disagreements: "
    f"{total_target_disagreements:,}"
)

print("\nCandidate records by task:")

print(
    f"Cancellation classification: "
    f"{total_cancel_candidates:,}"
)

print(
    f"Delay classification:        "
    f"{total_delay_class_candidates:,}"
)

print(
    f"Conditional regression:      "
    f"{total_delay_reg_candidates:,}"
)

print("\nSaved file:")
print(output_file)

#%%
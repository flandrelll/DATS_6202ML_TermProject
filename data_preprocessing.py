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
from pathlib import Path
from collections import Counter

import pandas as pd


# ============================================================
# 1. File location
# ============================================================

file_path = Path(
    "processed_data/bts_2024_2025_preprocessed.csv.gz"
)

if not file_path.exists():
    raise FileNotFoundError(
        f"Cannot find the file: {file_path.resolve()}\n"
        "Please check your current working directory and file name."
    )

print(f"Reading: {file_path.resolve()}")


# ============================================================
# 2. Check available columns
# ============================================================

columns = pd.read_csv(file_path, nrows=0).columns.tolist()

print("\n========== AVAILABLE COLUMNS ==========")
for col in columns:
    print(col)


# Column names used by the previous preprocessing summary
required_columns = [
    "FL_DATE",
    "ORIGIN",
    "DEST",
    "CANCELLED",
    "DIVERTED",
    "ARR_DELAY",
    "ARR_DEL15",
]

optional_columns = [
    "OP_UNIQUE_CARRIER",
    "FL_NUMBER",
    "FL_NUM",
    "CRS_DEP_TIME",
    "CRS_ARR_TIME",
    "CRS_ELAPSED_TIME",
    "DISTANCE",
]

missing_required = [
    col for col in required_columns if col not in columns
]

if missing_required:
    print("\n========== COLUMNS NOT FOUND ==========")
    print(missing_required)
    print(
        "\nThe file may use different column names. "
        "Please share the available column list so we can adjust the code."
    )
else:

    # ========================================================
    # 3. Selected airports
    # ========================================================

    selected_airports = {
        "DEN", "PHX", "LAX", "SFO", "SEA",
        "DFW", "IAH", "AUS", "SAT", "ABQ",
        "ORD", "DTW", "MSP", "STL", "MCI",
        "ATL", "CLT", "MIA", "MCO", "BNA",
        "JFK", "BOS", "PHL", "BWI", "PIT",
    }

    columns_to_check = [
        col for col in required_columns + optional_columns
        if col in columns
    ]

    counts = Counter()
    missing_counts = Counter()
    origin_counts = Counter()
    destination_counts = Counter()
    status_counts = Counter()

    min_date = None
    max_date = None
    chunk_size = 100_000

    # ========================================================
    # 4. Scan the dataset in chunks
    # ========================================================

    for chunk_number, chunk in enumerate(
        pd.read_csv(
            file_path,
            usecols=columns_to_check,
            chunksize=chunk_size,
            low_memory=False,
        ),
        start=1,
    ):
        print(f"Checking chunk {chunk_number}...")

        counts["total_rows"] += len(chunk)

        # Missing values before conversion
        for col in columns_to_check:
            missing_counts[col] += int(chunk[col].isna().sum())

        # Dates
        flight_dates = pd.to_datetime(
            chunk["FL_DATE"],
            errors="coerce",
        )

        counts["invalid_dates"] += int(flight_dates.isna().sum())

        if flight_dates.notna().any():
            chunk_min = flight_dates.min()
            chunk_max = flight_dates.max()

            min_date = (
                chunk_min if min_date is None
                else min(min_date, chunk_min)
            )
            max_date = (
                chunk_max if max_date is None
                else max(max_date, chunk_max)
            )

        # Airport codes
        origin = chunk["ORIGIN"].astype("string").str.strip().str.upper()
        dest = chunk["DEST"].astype("string").str.strip().str.upper()

        origin_counts.update(origin.dropna().tolist())
        destination_counts.update(dest.dropna().tolist())

        counts["origin_outside_selected"] += int(
            (origin.notna() & ~origin.isin(selected_airports)).sum()
        )
        counts["dest_outside_selected"] += int(
            (dest.notna() & ~dest.isin(selected_airports)).sum()
        )

        # Convert outcome columns to numeric
        cancelled = pd.to_numeric(
            chunk["CANCELLED"], errors="coerce"
        )
        diverted = pd.to_numeric(
            chunk["DIVERTED"], errors="coerce"
        )
        arr_delay = pd.to_numeric(
            chunk["ARR_DELAY"], errors="coerce"
        )
        arr_del15 = pd.to_numeric(
            chunk["ARR_DEL15"], errors="coerce"
        )

        # Check status values, including missing values
        status_pairs = pd.DataFrame({
            "cancelled": cancelled,
            "diverted": diverted,
        }).value_counts(dropna=False)

        for status, number in status_pairs.items():
            status_counts[status] += int(number)

        counts["invalid_cancelled"] += int(
            (~cancelled.isin([0, 1])).sum()
        )
        counts["invalid_diverted"] += int(
            (~diverted.isin([0, 1])).sum()
        )

        # Task A: cancellation classification
        cancel_eligible = cancelled.isin([0, 1])

        # Task B: completed flight with valid arrival delay
        delay_eligible = (
            cancelled.eq(0)
            & diverted.eq(0)
            & arr_delay.notna()
        )

        # Task C: conditional regression
        regression_eligible = (
            delay_eligible
            & arr_delay.ge(15)
        )

        counts["cancel_eligible"] += int(cancel_eligible.sum())
        counts["cancelled_flights"] += int(cancelled.eq(1).sum())
        counts["diverted_flights"] += int(diverted.eq(1).sum())
        counts["delay_eligible"] += int(delay_eligible.sum())
        counts["regression_eligible"] += int(regression_eligible.sum())

        # Check if BTS's delay indicator agrees with ARR_DELAY
        comparable = (
            delay_eligible
            & arr_del15.isin([0, 1])
        )

        disagreements = (
            (arr_delay.loc[comparable] >= 15).astype(int)
            != arr_del15.loc[comparable].astype(int)
        )

        counts["target_comparable"] += int(comparable.sum())
        counts["target_disagreements"] += int(disagreements.sum())

    # ========================================================
    # 5. Print summary
    # ========================================================

    print("\n========== FLIGHT DATA SUMMARY ==========")
    print(f"Total rows:                 {counts['total_rows']:,}")
    print(f"Earliest flight date:       {min_date}")
    print(f"Latest flight date:         {max_date}")
    print(f"Invalid dates:              {counts['invalid_dates']:,}")

    print("\n========== AIRPORT CHECK ==========")
    print(f"Unique origin airports:     {len(origin_counts)}")
    print(f"Unique destination airports:{len(destination_counts):,}")
    print(f"Origins outside selection:  {counts['origin_outside_selected']:,}")
    print(f"Destinations outside selection: {counts['dest_outside_selected']:,}")

    print("\n========== FLIGHT STATUS ==========")
    print(f"Cancelled flights:          {counts['cancelled_flights']:,}")
    print(f"Diverted flights:           {counts['diverted_flights']:,}")
    print(f"Invalid cancellation flags: {counts['invalid_cancelled']:,}")
    print(f"Invalid diversion flags:    {counts['invalid_diverted']:,}")

    print("\nCancellation / diversion combinations:")
    for status, number in status_counts.items():
        print(f"  CANCELLED={status[0]}, DIVERTED={status[1]}: {number:,}")

    print("\n========== TASK ELIGIBILITY ==========")
    print(
        f"Cancellation classification: "
        f"{counts['cancel_eligible']:,}"
    )
    print(
        f"Delay classification:        "
        f"{counts['delay_eligible']:,}"
    )
    print(
        f"Conditional regression:      "
        f"{counts['regression_eligible']:,}"
    )

    print("\n========== TARGET CHECK ==========")
    print(f"Comparable rows:             {counts['target_comparable']:,}")
    print(f"ARR_DELAY / ARR_DEL15 disagreements: "
          f"{counts['target_disagreements']:,}")

    print("\n========== MISSING VALUES ==========")
    for col in columns_to_check:
        print(f"{col}: {missing_counts[col]:,}")

    print("\n========== AVAILABLE FLIGHT NUMBER FIELDS ==========")
    flight_number_fields = [
        col for col in columns
        if "FL_NUM" in col.upper() or "FLIGHT_NUMBER" in col.upper()
    ]

    if flight_number_fields:
        print(flight_number_fields)
    else:
        print("No obvious flight-number column found. Please check the column list.")
# %%
from pathlib import Path

import pandas as pd


# ============================================================
# 1. Airport reference information
# ============================================================
# Coordinates are approximate airport coordinates.
# Time zones use IANA names to account for daylight saving time.

airport_data = [
    # West
    ["DEN", "West", 39.8561, -104.6737, "America/Denver"],
    ["PHX", "West", 33.4342, -112.0116, "America/Phoenix"],
    ["LAX", "West", 33.9416, -118.4085, "America/Los_Angeles"],
    ["SFO", "West", 37.6213, -122.3790, "America/Los_Angeles"],
    ["SEA", "West", 47.4502, -122.3088, "America/Los_Angeles"],

    # Southwest
    ["DFW", "Southwest", 32.8998, -97.0403, "America/Chicago"],
    ["IAH", "Southwest", 29.9902, -95.3368, "America/Chicago"],
    ["AUS", "Southwest", 30.1975, -97.6664, "America/Chicago"],
    ["SAT", "Southwest", 29.5337, -98.4698, "America/Chicago"],
    ["ABQ", "Southwest", 35.0402, -106.6092, "America/Denver"],

    # Midwest
    ["ORD", "Midwest", 41.9742, -87.9073, "America/Chicago"],
    ["DTW", "Midwest", 42.2162, -83.3554, "America/Detroit"],
    ["MSP", "Midwest", 44.8848, -93.2223, "America/Chicago"],
    ["STL", "Midwest", 38.7487, -90.3700, "America/Chicago"],
    ["MCI", "Midwest", 39.2976, -94.7139, "America/Chicago"],

    # Southeast
    ["ATL", "Southeast", 33.6407, -84.4277, "America/New_York"],
    ["CLT", "Southeast", 35.2140, -80.9431, "America/New_York"],
    ["MIA", "Southeast", 25.7959, -80.2870, "America/New_York"],
    ["MCO", "Southeast", 28.4312, -81.3081, "America/New_York"],
    ["BNA", "Southeast", 36.1263, -86.6774, "America/Chicago"],

    # Northeast
    ["JFK", "Northeast", 40.6413, -73.7781, "America/New_York"],
    ["BOS", "Northeast", 42.3656, -71.0096, "America/New_York"],
    ["PHL", "Northeast", 39.8744, -75.2424, "America/New_York"],
    ["BWI", "Northeast", 39.1754, -76.6683, "America/New_York"],
    ["PIT", "Northeast", 40.4915, -80.2329, "America/New_York"],
]

airports = pd.DataFrame(
    airport_data,
    columns=[
        "airport",
        "region",
        "latitude",
        "longitude",
        "timezone",
    ],
)


# ============================================================
# 2. Basic checks
# ============================================================

assert len(airports) == 25, "Expected 25 airports."
assert airports["airport"].is_unique, "Duplicate airport codes found."
assert airports.notna().all().all(), "Missing airport information found."

print("========== AIRPORT REFERENCE TABLE ==========")
print(airports.to_string(index=False))

print("\n========== AIRPORTS PER REGION ==========")
print(airports.groupby("region")["airport"].count())


# ============================================================
# 3. Save the reference table
# ============================================================

output_dir = Path("processed_data")
output_dir.mkdir(parents=True, exist_ok=True)

airport_file = output_dir / "airport_reference.csv"

if airport_file.exists():
    print(f"\nFile already exists: {airport_file.resolve()}")
    print("It was not overwritten. Check the existing file before replacing it.")
else:
    airports.to_csv(airport_file, index=False)
    print(f"\nSaved: {airport_file.resolve()}")
# %%
#%%

from pathlib import Path

import pandas as pd


# ============================================================
# 1. Set project paths
# ============================================================

# Find the project root from this script's location:
# src/data/combine_samples.py -> project root
PROJECT_ROOT = Path(__file__).resolve().parents[2]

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
    / "bts_weather_combined_sample.csv.gz"
)

print("Project root:", PROJECT_ROOT)
print("Sample folder:", SAMPLE_DIR)
print("Output file:", OUTPUT_FILE)


# ============================================================
# 2. Find the two sample files
# ============================================================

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

# Confirm both files contain the same columns.
columns_1 = set(frames[0].columns)
columns_2 = set(frames[1].columns)

if columns_1 != columns_2:

    print("\nOnly in the first file:")
    print(sorted(columns_1 - columns_2))

    print("\nOnly in the second file:")
    print(sorted(columns_2 - columns_1))

    raise ValueError(
        "The two sample files have different columns."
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
    column for column in flight_key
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

#%%

from collections import Counter
from pathlib import Path

import pandas as pd


# ============================================================
# 1. Project paths
# ============================================================

PROJECT_ROOT = Path(
    r"C:\Users\sakuy\Documents\GitHub\DATS_6202ML_TermProject"
)

FLIGHT_FILE = (
    PROJECT_ROOT
    / "data"
    / "processed_data"
    / "bts_2024_2025_preprocessed.csv.gz"
)

AIRPORT_FILE = (
    PROJECT_ROOT
    / "data"
    / "external"
    / "airport_reference.csv"
)

WEATHER_DIR = (
    PROJECT_ROOT
    / "data"
    / "raw"
    / "weather"
    / "previous_day2_default"
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "data"
    / "processed_data"
)

OUTPUT_FILE = (
    OUTPUT_DIR
    / "bts_weather_2024_2025_exploratory.csv.gz"
)

# A temporary file prevents an interrupted run from looking
# like a successfully completed output file.
TEMP_FILE = (
    OUTPUT_DIR
    / "bts_weather_2024_2025_exploratory.tmp.csv.gz"
)

CHUNK_SIZE = 100_000

for path in [FLIGHT_FILE, AIRPORT_FILE, WEATHER_DIR]:
    if not path.exists():
        raise FileNotFoundError(f"Path not found: {path}")

if OUTPUT_FILE.exists():
    raise FileExistsError(
        f"Output already exists:\n{OUTPUT_FILE}\n\n"
        "It was not overwritten. Rename or move it before rerunning."
    )

if TEMP_FILE.exists():
    raise FileExistsError(
        f"A temporary output already exists:\n{TEMP_FILE}\n\n"
        "Check whether an earlier run is active. If it was interrupted, "
        "move or remove the temporary file before rerunning."
    )

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# 2. Load airport information
# ============================================================

airports = pd.read_csv(AIRPORT_FILE)

required_airport_columns = {
    "airport",
    "timezone",
}

missing_airport_columns = (
    required_airport_columns - set(airports.columns)
)

if missing_airport_columns:
    raise ValueError(
        f"Missing airport columns: {missing_airport_columns}"
    )

if airports["airport"].duplicated().any():
    raise ValueError("Duplicate airport codes found.")

timezone_map = (
    airports
    .set_index("airport")["timezone"]
    .to_dict()
)

if airports["timezone"].isna().any():
    raise ValueError("Missing airport time zones found.")

print(
    f"Loaded airport information for "
    f"{len(timezone_map)} airports."
)


# ============================================================
# 3. Load and validate weather data
# ============================================================

WEATHER_COLUMNS = [
    "temperature_2m_previous_day2",
    "precipitation_previous_day2",
    "snowfall_previous_day2",
    "wind_speed_10m_previous_day2",
    "cloud_cover_previous_day2",
]

weather_parts = []

for airport_code in airports["airport"]:

    weather_file = (
        WEATHER_DIR
        / f"{airport_code}_2024_2025_previous_day2.csv.gz"
    )

    if not weather_file.exists():
        raise FileNotFoundError(
            f"Weather file not found:\n{weather_file}"
        )

    airport_weather = pd.read_csv(weather_file)

    required_weather_columns = [
        "airport",
        "time",
        *WEATHER_COLUMNS,
    ]

    missing_columns = [
        col for col in required_weather_columns
        if col not in airport_weather.columns
    ]

    if missing_columns:
        raise ValueError(
            f"{airport_code}: missing columns {missing_columns}"
        )

    airport_weather = airport_weather[
        required_weather_columns
    ].copy()

    airport_weather["time"] = pd.to_datetime(
        airport_weather["time"],
        utc=True,
        errors="coerce",
    )

    if airport_weather["time"].isna().any():
        raise ValueError(
            f"{airport_code}: invalid weather timestamps found."
        )

    if not airport_weather["airport"].eq(airport_code).all():
        raise ValueError(
            f"{airport_code}: unexpected airport code in weather file."
        )

    weather_parts.append(airport_weather)


weather_all = pd.concat(
    weather_parts,
    ignore_index=True,
)

if weather_all.duplicated(["airport", "time"]).any():
    raise ValueError(
        "Duplicate airport/time combinations found in weather data."
    )

print(f"Loaded weather rows: {len(weather_all):,}")


# Prepare weather lookup tables once, outside the flight loop.

origin_weather = weather_all.rename(
    columns={
        "airport": "origin_weather_airport",
        "time": "origin_weather_time_utc",
        **{
            col: "origin_" + col
            for col in WEATHER_COLUMNS
        },
    }
)

destination_weather = weather_all.rename(
    columns={
        "airport": "dest_weather_airport",
        "time": "dest_weather_time_utc",
        **{
            col: "dest_" + col
            for col in WEATHER_COLUMNS
        },
    }
)


# ============================================================
# 4. Helper functions
# ============================================================

def valid_hhmm(values):
    """
    Return a Boolean Series for valid BTS HHMM times.

    2400 is accepted and treated as midnight the next day
    when constructing a timestamp.
    """

    values = pd.to_numeric(values, errors="coerce")

    return (
        values.notna()
        & values.eq(values // 1)
        & (
            (
                values.ge(0)
                & values.lt(2400)
                & values.mod(100).lt(60)
            )
            | values.eq(2400)
        )
    )


def normalize_hhmm(values):
    """
    Convert BTS 2400 to 0000 for clock-time comparisons.
    """

    values = pd.to_numeric(values, errors="coerce")
    return values.replace(2400, 0)


def convert_departures_to_utc(chunk):
    """
    Convert scheduled departure times to UTC.

    For ambiguous fall-back times, try both interpretations.
    If exactly one candidate matches the scheduled destination
    clock time after adding scheduled elapsed time, use it.

    Return:
        departure_utc: timezone-aware UTC Series
        time_status: explanation for each row
    """

    dates = pd.to_datetime(
        chunk["FL_DATE"],
        errors="coerce",
    ).dt.normalize()

    departure_hhmm = pd.to_numeric(
        chunk["CRS_DEP_TIME"],
        errors="coerce",
    )

    elapsed = pd.to_numeric(
        chunk["CRS_ELAPSED_TIME"],
        errors="coerce",
    )

    arrival_hhmm = pd.to_numeric(
        chunk["CRS_ARR_TIME"],
        errors="coerce",
    )

    valid_departure = (
        dates.notna()
        & valid_hhmm(departure_hhmm)
    )

    departure_naive = (
        dates
        + pd.to_timedelta(
            departure_hhmm // 100,
            unit="h",
        )
        + pd.to_timedelta(
            departure_hhmm % 100,
            unit="m",
        )
    )

    departure_utc = pd.Series(
        pd.NaT,
        index=chunk.index,
        dtype="datetime64[ns, UTC]",
    )

    time_status = pd.Series(
        "invalid_departure",
        index=chunk.index,
        dtype="string",
    )

    unknown_origin = ~chunk["ORIGIN"].isin(timezone_map)

    time_status.loc[
        valid_departure & unknown_origin
    ] = "unknown_origin_timezone"

    known_origin_rows = chunk.loc[
        valid_departure & ~unknown_origin
    ]

    # First, handle ordinary timestamps.
    # Ambiguous and nonexistent local times become NaT.
    for origin, indices in known_origin_rows.groupby(
        "ORIGIN"
    ).groups.items():

        localized = departure_naive.loc[indices].dt.tz_localize(
            timezone_map[origin],
            ambiguous="NaT",
            nonexistent="NaT",
        )

        departure_utc.loc[indices] = (
            localized.dt.tz_convert("UTC")
        )

        resolved_indices = localized.index[
            localized.notna()
        ]

        time_status.loc[resolved_indices] = "normal"


    # Next, investigate timestamps that could not be localized.
    unresolved_indices = time_status.index[
        valid_departure
        & ~unknown_origin
        & departure_utc.isna()
    ]

    for index in unresolved_indices:

        origin = chunk.at[index, "ORIGIN"]
        destination = chunk.at[index, "DEST"]

        if destination not in timezone_map:
            time_status.at[index] = (
                "unresolved_unknown_destination_timezone"
            )
            continue

        if (
            pd.isna(elapsed.at[index])
            or elapsed.at[index] <= 0
            or not valid_hhmm(
                pd.Series([arrival_hhmm.at[index]])
            ).iloc[0]
        ):
            time_status.at[index] = (
                "unresolved_invalid_arrival_or_elapsed"
            )
            continue

        naive_time = departure_naive.at[index]

        candidates = []

        for is_dst in [True, False]:

            candidate_local = naive_time.tz_localize(
                timezone_map[origin],
                ambiguous=is_dst,
                nonexistent="NaT",
            )

            if pd.isna(candidate_local):
                continue

            candidate_utc = candidate_local.tz_convert("UTC")

            candidate_arrival_utc = (
                candidate_utc
                + pd.Timedelta(
                    minutes=float(elapsed.at[index])
                )
            )

            candidate_arrival_local = (
                candidate_arrival_utc.tz_convert(
                    timezone_map[destination]
                )
            )

            candidate_arrival_hhmm = (
                candidate_arrival_local.hour * 100
                + candidate_arrival_local.minute
            )

            expected_arrival = int(
                arrival_hhmm.at[index]
            )

            if expected_arrival == 2400:
                expected_arrival = 0

            if candidate_arrival_hhmm == expected_arrival:
                candidates.append(candidate_utc)

        # Deduplicate candidates as a safeguard.
        candidates = list(dict.fromkeys(candidates))

        if len(candidates) == 1:
            departure_utc.at[index] = candidates[0]
            time_status.at[index] = "dst_inferred"

        elif len(candidates) == 0:
            time_status.at[index] = (
                "unresolved_no_matching_candidate"
            )

        else:
            time_status.at[index] = (
                "unresolved_multiple_matching_candidates"
            )

    return departure_utc, time_status


def check_arrival_clock(chunk):
    """
    Compare calculated arrival local clock time with BTS CRS_ARR_TIME.

    This checks the local HHMM, not an independently supplied
    arrival date.
    """

    matches = pd.Series(
        pd.NA,
        index=chunk.index,
        dtype="boolean",
    )

    arrival_hhmm = pd.to_numeric(
        chunk["CRS_ARR_TIME"],
        errors="coerce",
    )

    comparable = (
        chunk["scheduled_arrival_utc"].notna()
        & valid_hhmm(arrival_hhmm)
        & chunk["DEST"].isin(timezone_map)
    )

    comparable_rows = chunk.loc[comparable]

    for destination, indices in comparable_rows.groupby(
        "DEST"
    ).groups.items():

        local_arrival = (
            chunk.loc[indices, "scheduled_arrival_utc"]
            .dt.tz_convert(timezone_map[destination])
        )

        calculated_hhmm = (
            local_arrival.dt.hour * 100
            + local_arrival.dt.minute
        )

        expected_hhmm = normalize_hhmm(
            arrival_hhmm.loc[indices]
        )

        matches.loc[indices] = (
            calculated_hhmm.eq(expected_hhmm)
        )

    return matches


# ============================================================
# 5. Process the flight data in chunks
# ============================================================

required_flight_columns = [
    "FL_DATE",
    "ORIGIN",
    "DEST",
    "CRS_DEP_TIME",
    "CRS_ARR_TIME",
    "CRS_ELAPSED_TIME",
]

available_flight_columns = pd.read_csv(
    FLIGHT_FILE,
    nrows=0,
).columns.tolist()

missing_flight_columns = [
    col for col in required_flight_columns
    if col not in available_flight_columns
]

if missing_flight_columns:
    raise ValueError(
        f"Missing flight columns: {missing_flight_columns}"
    )

summary = Counter()
time_status_counts = Counter()

first_chunk = True

for chunk_number, chunk in enumerate(
    pd.read_csv(
        FLIGHT_FILE,
        chunksize=CHUNK_SIZE,
        low_memory=False,
    ),
    start=1,
):

    print(f"Processing chunk {chunk_number}...")

    # Ensure a unique, consecutive index within each chunk.
    chunk = chunk.reset_index(drop=True)

    rows_before = len(chunk)
    summary["flight_rows_read"] += rows_before

    departure_utc, departure_status = (
        convert_departures_to_utc(chunk)
    )

    chunk["departure_utc"] = departure_utc
    chunk["departure_time_status"] = departure_status

    time_status_counts.update(
        departure_status.value_counts(dropna=False).to_dict()
    )

    elapsed = pd.to_numeric(
        chunk["CRS_ELAPSED_TIME"],
        errors="coerce",
    )

    valid_elapsed = elapsed.notna() & elapsed.gt(0)

    chunk["prediction_cutoff_utc"] = (
        chunk["departure_utc"]
        - pd.Timedelta(hours=24)
    )

    chunk["scheduled_arrival_utc"] = (
        chunk["departure_utc"]
        + pd.to_timedelta(
            elapsed.where(valid_elapsed),
            unit="m",
        )
    )

    chunk["arrival_clock_matches_bts"] = (
        check_arrival_clock(chunk)
    )

    summary["arrival_clock_matches"] += int(
        chunk["arrival_clock_matches_bts"].fillna(False).sum()
    )

    summary["arrival_clock_mismatches"] += int(
        chunk["arrival_clock_matches_bts"]
        .eq(False)
        .fillna(False)
        .sum()
    )

    summary["arrival_clock_not_comparable"] += int(
        chunk["arrival_clock_matches_bts"].isna().sum()
    )

    chunk["origin_weather_hour_utc"] = (
        chunk["departure_utc"].dt.floor("h")
    )

    chunk["dest_weather_hour_utc"] = (
        chunk["scheduled_arrival_utc"].dt.floor("h")
    )

    # These checks compare nominal day-2 reference times only.
    # They are NOT actual forecast publication timestamps.
    chunk["origin_nominal_before_cutoff"] = pd.Series(
        pd.NA,
        index=chunk.index,
        dtype="boolean",
    )

    origin_comparable = (
        chunk["origin_weather_hour_utc"].notna()
        & chunk["prediction_cutoff_utc"].notna()
    )

    chunk.loc[
        origin_comparable,
        "origin_nominal_before_cutoff",
    ] = (
        chunk.loc[
            origin_comparable,
            "origin_weather_hour_utc",
        ]
        - pd.Timedelta(hours=48)
        <= chunk.loc[
            origin_comparable,
            "prediction_cutoff_utc",
        ]
    )

    chunk["dest_nominal_before_cutoff"] = pd.Series(
        pd.NA,
        index=chunk.index,
        dtype="boolean",
    )

    dest_comparable = (
        chunk["dest_weather_hour_utc"].notna()
        & chunk["prediction_cutoff_utc"].notna()
    )

    chunk.loc[
        dest_comparable,
        "dest_nominal_before_cutoff",
    ] = (
        chunk.loc[
            dest_comparable,
            "dest_weather_hour_utc",
        ]
        - pd.Timedelta(hours=48)
        <= chunk.loc[
            dest_comparable,
            "prediction_cutoff_utc",
        ]
    )

    summary["origin_nominal_not_before_cutoff"] += int(
        chunk["origin_nominal_before_cutoff"]
        .eq(False)
        .fillna(False)
        .sum()
    )

    summary["dest_nominal_not_before_cutoff"] += int(
        chunk["dest_nominal_before_cutoff"]
        .eq(False)
        .fillna(False)
        .sum()
    )

    # Merge origin weather.
    chunk = chunk.merge(
        origin_weather,
        how="left",
        left_on=[
            "ORIGIN",
            "origin_weather_hour_utc",
        ],
        right_on=[
            "origin_weather_airport",
            "origin_weather_time_utc",
        ],
        validate="many_to_one",
        indicator="origin_weather_match",
    )

    # Merge destination weather.
    chunk = chunk.merge(
        destination_weather,
        how="left",
        left_on=[
            "DEST",
            "dest_weather_hour_utc",
        ],
        right_on=[
            "dest_weather_airport",
            "dest_weather_time_utc",
        ],
        validate="many_to_one",
        indicator="dest_weather_match",
    )

    if len(chunk) != rows_before:
        raise RuntimeError(
            f"Row count changed during chunk {chunk_number}: "
            f"{rows_before} -> {len(chunk)}"
        )

    origin_value_columns = [
        "origin_" + col
        for col in WEATHER_COLUMNS
    ]

    dest_value_columns = [
        "dest_" + col
        for col in WEATHER_COLUMNS
    ]

    chunk["origin_weather_values_complete"] = (
        chunk[origin_value_columns]
        .notna()
        .all(axis=1)
    )

    chunk["dest_weather_values_complete"] = (
        chunk[dest_value_columns]
        .notna()
        .all(axis=1)
    )

    summary["origin_weather_rows_matched"] += int(
        chunk["origin_weather_match"].eq("both").sum()
    )

    summary["dest_weather_rows_matched"] += int(
        chunk["dest_weather_match"].eq("both").sum()
    )

    summary["origin_weather_values_incomplete"] += int(
        (~chunk["origin_weather_values_complete"]).sum()
    )

    summary["dest_weather_values_incomplete"] += int(
        (~chunk["dest_weather_values_complete"]).sum()
    )

    summary["flight_rows_written"] += len(chunk)

    # Append to a temporary gzip file.
    # Pandas creates concatenated gzip members when appending;
    # pandas can read the completed file normally.
    chunk.to_csv(
        TEMP_FILE,
        mode="wt" if first_chunk else "at",
        header=first_chunk,
        index=False,
        compression="gzip",
    )

    first_chunk = False


if first_chunk:
    raise ValueError("The flight file contained no rows.")

if (
    summary["flight_rows_read"]
    != summary["flight_rows_written"]
):
    raise RuntimeError(
        "Read/write row counts do not match."
    )

# Finalize only after all chunks complete successfully.
TEMP_FILE.rename(OUTPUT_FILE)


# ============================================================
# 6. Print final quality report
# ============================================================

print("\n========== EXPLORATORY MERGE COMPLETE ==========")

for key, value in summary.items():
    print(f"{key}: {value:,}")

print("\n========== DEPARTURE TIME STATUS ==========")

for status, count in time_status_counts.items():
    print(f"{status}: {count:,}")

print("\nSaved file:")
print(OUTPUT_FILE)

print(
    "\nReminder: nominal day-2 timing does not verify actual "
    "forecast publication time."
)

#%%

# ============================================================
# Step 7: Investigate arrival mismatches and weather missingness
# ============================================================

from collections import Counter

import pandas as pd


audit_counts = Counter()
mismatch_by_date = Counter()
mismatch_by_route = Counter()
weather_missing_by_month = Counter()

mismatch_examples = []

audit_columns = [
    "FL_DATE",
    "OP_UNIQUE_CARRIER",
    "OP_CARRIER_FL_NUM",
    "ORIGIN",
    "DEST",
    "CRS_DEP_TIME",
    "CRS_ARR_TIME",
    "CRS_ELAPSED_TIME",
    "departure_utc",
    "scheduled_arrival_utc",
    "departure_time_status",
    "arrival_clock_matches_bts",
    "origin_weather_values_complete",
    "dest_weather_values_complete",
]


def read_bool_column(series):
    """
    Read True/False values safely from a CSV column.
    Unexpected or missing values become <NA>.
    """
    return (
        series.astype("string")
        .str.strip()
        .str.lower()
        .map({"true": True, "false": False})
        .astype("boolean")
    )


for chunk in pd.read_csv(
    OUTPUT_FILE,
    usecols=audit_columns,
    chunksize=100_000,
    low_memory=False,
):

    arrival_match = read_bool_column(
        chunk["arrival_clock_matches_bts"]
    )

    origin_complete = read_bool_column(
        chunk["origin_weather_values_complete"]
    )

    dest_complete = read_bool_column(
        chunk["dest_weather_values_complete"]
    )

    # Report unknown values separately rather than silently
    # treating them as complete or incomplete.
    audit_counts["unknown_arrival_match"] += int(
        arrival_match.isna().sum()
    )

    audit_counts["unknown_origin_complete"] += int(
        origin_complete.isna().sum()
    )

    audit_counts["unknown_dest_complete"] += int(
        dest_complete.isna().sum()
    )

    mismatched = arrival_match.eq(False).fillna(False)

    origin_missing = origin_complete.eq(False).fillna(False)
    dest_missing = dest_complete.eq(False).fillna(False)

    any_weather_missing = origin_missing | dest_missing
    both_weather_missing = origin_missing & dest_missing

    audit_counts["arrival_mismatches"] += int(
        mismatched.sum()
    )

    audit_counts["origin_weather_incomplete"] += int(
        origin_missing.sum()
    )

    audit_counts["dest_weather_incomplete"] += int(
        dest_missing.sum()
    )

    audit_counts["both_weather_incomplete"] += int(
        both_weather_missing.sum()
    )

    audit_counts["either_weather_incomplete"] += int(
        any_weather_missing.sum()
    )

    # Count mismatches by flight date and route.
    mismatch_rows = chunk.loc[mismatched].copy()

    mismatch_by_date.update(
        mismatch_rows["FL_DATE"].astype(str).str[:10]
    )

    routes = (
        mismatch_rows["ORIGIN"].astype(str)
        + " → "
        + mismatch_rows["DEST"].astype(str)
    )

    mismatch_by_route.update(routes)

    # Count flights with at least one incomplete weather side
    # by the flight's local date month.
    missing_months = (
        chunk.loc[any_weather_missing, "FL_DATE"]
        .astype(str)
        .str[:7]
    )

    weather_missing_by_month.update(missing_months)

    if mismatched.any() and len(mismatch_examples) < 20:
        remaining = 20 - len(mismatch_examples)

        mismatch_examples.extend(
            mismatch_rows.head(remaining)
            .to_dict(orient="records")
        )


print("========== ARRIVAL MISMATCH AUDIT ==========")
print(
    "Arrival clock mismatches:",
    f"{audit_counts['arrival_mismatches']:,}",
)

print("\nTop dates:")
for date, count in mismatch_by_date.most_common(10):
    print(f"  {date}: {count:,}")

print("\nTop routes:")
for route, count in mismatch_by_route.most_common(10):
    print(f"  {route}: {count:,}")

print("\nExample mismatches:")
if mismatch_examples:
    print(
        pd.DataFrame(mismatch_examples)
        .to_string(index=False)
    )
else:
    print("None found.")


print("\n========== WEATHER MISSINGNESS ==========")
print(
    "Origin incomplete:",
    f"{audit_counts['origin_weather_incomplete']:,}",
)
print(
    "Destination incomplete:",
    f"{audit_counts['dest_weather_incomplete']:,}",
)
print(
    "Both incomplete:",
    f"{audit_counts['both_weather_incomplete']:,}",
)
print(
    "Either origin or destination incomplete:",
    f"{audit_counts['either_weather_incomplete']:,}",
)

print("\nFlights with incomplete weather by flight month:")
for month, count in sorted(weather_missing_by_month.items()):
    print(f"  {month}: {count:,}")


print("\n========== UNKNOWN AUDIT VALUES ==========")
print(
    "Unknown arrival match:",
    audit_counts["unknown_arrival_match"],
)
print(
    "Unknown origin completeness:",
    audit_counts["unknown_origin_complete"],
)
print(
    "Unknown destination completeness:",
    audit_counts["unknown_dest_complete"],
)

#%%

from pathlib import Path
from collections import Counter

import pandas as pd


# ============================================================
# Step 8: Create a cleaned exploratory dataset
# ============================================================

PROJECT_ROOT = Path(
    r"C:\Users\sakuy\Documents\GitHub\DATS_6202ML_TermProject"
)

DATA_DIR = (
    PROJECT_ROOT
    / "data"
    / "processed_data"
)

# Input: the complete flight + weather dataset
INPUT_FILE = (
    DATA_DIR
    / "bts_weather_2024_2025_exploratory.csv.gz"
)

# Output: rows that pass our weather and arrival-time checks
OUTPUT_CLEAN = (
    DATA_DIR
    / "bts_weather_2024_2025_clean_exploratory.csv.gz"
)

TEMP_CLEAN = (
    DATA_DIR
    / "bts_weather_2024_2025_clean_exploratory.tmp.csv.gz"
)

if not INPUT_FILE.exists():
    raise FileNotFoundError(
        f"Input file not found:\n{INPUT_FILE}"
    )

if OUTPUT_CLEAN.exists():
    raise FileExistsError(
        f"Output already exists:\n{OUTPUT_CLEAN}\n\n"
        "It was not overwritten. Rename or move it before rerunning."
    )

if TEMP_CLEAN.exists():
    raise FileExistsError(
        f"Temporary file already exists:\n{TEMP_CLEAN}\n\n"
        "Check whether an earlier run is active. If it was "
        "interrupted, move or remove the temporary file before rerunning."
    )


# ============================================================
# Helper: read Boolean values from CSV
# ============================================================

def as_nullable_bool(series):
    """
    Convert CSV values such as True/False into pandas Boolean values.
    Unexpected or missing values become <NA>.
    """
    return (
        series.astype("string")
        .str.strip()
        .str.lower()
        .map({"true": True, "false": False})
        .astype("boolean")
    )


# ============================================================
# Process in chunks
# ============================================================

summary = Counter()
first_output_chunk = True

required_columns = [
    "origin_weather_values_complete",
    "dest_weather_values_complete",
    "arrival_clock_matches_bts",
    "CANCELLED",
    "DIVERTED",
    "ARR_DELAY",
]

available_columns = pd.read_csv(
    INPUT_FILE,
    nrows=0,
).columns.tolist()

missing_columns = [
    col for col in required_columns
    if col not in available_columns
]

if missing_columns:
    raise ValueError(
        f"Required columns not found: {missing_columns}"
    )


for chunk_number, chunk in enumerate(
    pd.read_csv(
        INPUT_FILE,
        chunksize=100_000,
        low_memory=False,
    ),
    start=1,
):

    print(f"Processing chunk {chunk_number}...")

    summary["rows_read"] += len(chunk)

    # Read quality flags.
    origin_complete = as_nullable_bool(
        chunk["origin_weather_values_complete"]
    )

    dest_complete = as_nullable_bool(
        chunk["dest_weather_values_complete"]
    )

    arrival_matches = as_nullable_bool(
        chunk["arrival_clock_matches_bts"]
    )

    # Missing or unknown flags do not pass this filter.
    keep = (
        origin_complete.fillna(False)
        & dest_complete.fillna(False)
        & arrival_matches.fillna(False)
    )

    summary["rows_excluded"] += int((~keep).sum())

    clean_chunk = chunk.loc[keep].copy()

    summary["rows_kept"] += len(clean_chunk)

    if clean_chunk.empty:
        continue

    # Recalculate candidate samples for the three tasks.
    # These counts are based on the agreed target definitions.
    cancelled = pd.to_numeric(
        clean_chunk["CANCELLED"],
        errors="coerce",
    )

    diverted = pd.to_numeric(
        clean_chunk["DIVERTED"],
        errors="coerce",
    )

    arrival_delay = pd.to_numeric(
        clean_chunk["ARR_DELAY"],
        errors="coerce",
    )

    cancel_eligible = cancelled.isin([0, 1])

    delay_eligible = (
        cancelled.eq(0)
        & diverted.eq(0)
        & arrival_delay.notna()
    )

    regression_eligible = (
        delay_eligible
        & arrival_delay.ge(15)
    )

    summary["cancel_candidates"] += int(
        cancel_eligible.sum()
    )

    summary["delay_class_candidates"] += int(
        delay_eligible.sum()
    )

    summary["delay_reg_candidates"] += int(
        regression_eligible.sum()
    )

    # Save to a temporary gzip file first.
    clean_chunk.to_csv(
        TEMP_CLEAN,
        mode="wt" if first_output_chunk else "at",
        header=first_output_chunk,
        index=False,
        compression="gzip",
    )

    first_output_chunk = False


# ============================================================
# Final checks and output
# ============================================================

if first_output_chunk:
    raise ValueError(
        "No rows passed the filtering rules. "
        "No completed output was created."
    )

if (
    summary["rows_read"]
    != summary["rows_kept"] + summary["rows_excluded"]
):
    raise RuntimeError(
        "Row counts do not add up. "
        "Please inspect the filtering results."
    )

# Rename only after successful completion.
TEMP_CLEAN.rename(OUTPUT_CLEAN)

print("\n========== CLEAN DATA SUMMARY ==========")

print(f"Rows read:                 {summary['rows_read']:,}")
print(f"Rows kept:                 {summary['rows_kept']:,}")
print(f"Rows excluded:             {summary['rows_excluded']:,}")

print("\nCandidate records by task:")

print(
    "Cancellation classification: "
    f"{summary['cancel_candidates']:,}"
)

print(
    "Delay classification:        "
    f"{summary['delay_class_candidates']:,}"
)

print(
    "Conditional regression:      "
    f"{summary['delay_reg_candidates']:,}"
)

print("\nSaved clean exploratory file:")
print(OUTPUT_CLEAN)
# %%

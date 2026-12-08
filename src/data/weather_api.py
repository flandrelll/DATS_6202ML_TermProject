#%%

from pathlib import Path
import pandas as pd


# ============================================================
# Project paths
# ============================================================

PROJECT_ROOT = Path(
    r"C:\Users\sakuy\Documents\GitHub\DATS_6202ML_TermProject"
)

# ============================================================
airport_file = (
    PROJECT_ROOT
    / "data"
    / "external"
    / "airport_reference.csv"
)

print(f"Current working directory: {Path.cwd()}")
print(f"Project root: {PROJECT_ROOT}")
print(f"Looking for airport file: {airport_file}")


# ============================================================
# Load and check airport data
# ============================================================

if not airport_file.exists():
    raise FileNotFoundError(
        f"Cannot find the airport file:\n{airport_file}\n\n"
        "Please check the exact filename inside data/external/."
    )

airports = pd.read_csv(airport_file)

print("\n========== AIRPORT REFERENCE ==========")
print(airports.to_string(index=False))

print("\n========== AIRPORTS PER REGION ==========")
print(airports.groupby("region")["airport"].count())

print(f"\nTotal airports: {len(airports)}")
print(f"Duplicate airport codes: {airports['airport'].duplicated().sum()}")
print(f"Missing values: {airports.isna().sum().sum()}")

#%%

import requests


# ============================================================
# Step 3: Test Open-Meteo historical weather forecasts
# ============================================================

# Select one airport
test_airport = "JFK"

airport_row = airports.loc[
    airports["airport"] == test_airport
]

if len(airport_row) != 1:
    raise ValueError(
        f"Expected one row for {test_airport}; "
        f"found {len(airport_row)}."
    )

airport_row = airport_row.iloc[0]

latitude = float(airport_row["latitude"])
longitude = float(airport_row["longitude"])

print("========== TEST AIRPORT ==========")
print(f"Airport: {test_airport}")
print(f"Latitude: {latitude}")
print(f"Longitude: {longitude}")
print(f"Local timezone: {airport_row['timezone']}")


# ============================================================
# Request hourly forecast data
# ============================================================

url = "https://previous-runs-api.open-meteo.com/v1/forecast"

variables = [
    "temperature_2m_previous_day2",
    "precipitation_previous_day2",
    "snowfall_previous_day2",
    "wind_speed_10m_previous_day2",
    "cloud_cover_previous_day2",
]

params = {
    "latitude": latitude,
    "longitude": longitude,
    "start_date": "2024-06-01",
    "end_date": "2024-06-30",
    "hourly": ",".join(variables),
    "timezone": "UTC",
}

print("\nRequesting weather data...")

response = requests.get(
    url,
    params=params,
    timeout=60,
)

print(f"HTTP status: {response.status_code}")

if not response.ok:
    raise RuntimeError(
        f"Open-Meteo request failed.\n"
        f"Status code: {response.status_code}\n"
        f"Response: {response.text[:1000]}"
    )

data = response.json()

if "hourly" not in data:
    raise ValueError(
        f"The API did not return hourly data:\n{data}"
    )


# ============================================================
# Convert response to a DataFrame
# ============================================================

weather = pd.DataFrame(data["hourly"])

weather["time"] = pd.to_datetime(
    weather["time"],
    utc=True,
    errors="coerce",
)

weather.insert(0, "airport", test_airport)

print("\n========== WEATHER PREVIEW ==========")
print(weather.head(10).to_string(index=False))


# ============================================================
# Check the returned data
# ============================================================

print("\n========== DATA COVERAGE ==========")
print(f"Rows returned: {len(weather):,}")
print(f"First timestamp: {weather['time'].min()}")
print(f"Last timestamp: {weather['time'].max()}")
print(f"Invalid timestamps: {weather['time'].isna().sum():,}")
print(f"Duplicate timestamps: {weather['time'].duplicated().sum():,}")

print("\n========== MISSING VALUES ==========")

for column in variables:
    if column in weather.columns:
        missing = weather[column].isna().sum()
        percentage = weather[column].isna().mean() * 100

        print(f"{column}: {missing:,} ({percentage:.1f}%)")
    else:
        print(f"{column}: NOT RETURNED")

print("\n========== UNITS ==========")
for column, unit in data.get("hourly_units", {}).items():
    print(f"{column}: {unit}")

print("\n========== RETURNED LOCATION ==========")
print(f"Latitude: {data.get('latitude')}")
print(f"Longitude: {data.get('longitude')}")
print(f"Timezone: {data.get('timezone')}")


# ============================================================
# Save the test result
# ============================================================

weather_dir = PROJECT_ROOT / "data" / "raw" / "weather"
weather_dir.mkdir(parents=True, exist_ok=True)

pilot_file = (
    weather_dir
    / "JFK_202406_previous_day2_pilot.csv"
)

if pilot_file.exists():
    print(f"\nPilot file already exists:\n{pilot_file}")
    print("The existing file was not overwritten.")
else:
    weather.to_csv(pilot_file, index=False)
    print(f"\nPilot file saved:\n{pilot_file}")
#%%
# test

# ============================================================
# Step 4: Inspect forecast timing for real JFK flights
# ============================================================

flight_file = (
    PROJECT_ROOT
    / "data"
    / "processed_data"
    / "bts_2024_2025_preprocessed.csv.gz"
)

if not flight_file.exists():
    raise FileNotFoundError(
        f"Cannot find flight data:\n{flight_file}"
    )

needed_columns = [
    "FL_DATE",
    "OP_UNIQUE_CARRIER",
    "OP_CARRIER_FL_NUM",
    "ORIGIN",
    "DEST",
    "CRS_DEP_TIME",
    "CRS_ELAPSED_TIME",
]

sample_parts = []

# Read in chunks so we do not load the entire file into memory
for chunk in pd.read_csv(
    flight_file,
    usecols=needed_columns,
    chunksize=100_000,
):
    dates = pd.to_datetime(
        chunk["FL_DATE"],
        errors="coerce",
    )

    mask = (
        chunk["ORIGIN"].eq("JFK")
        & dates.ge("2024-06-01")
        & dates.lt("2024-07-01")
    )

    selected = chunk.loc[mask].copy()

    if not selected.empty:
        sample_parts.append(selected.head(5))

    if sum(len(part) for part in sample_parts) >= 5:
        break


if not sample_parts:
    raise ValueError(
        "No JFK departures were found for June 2024."
    )

sample = pd.concat(sample_parts, ignore_index=True).head(5)


# ============================================================
# Convert scheduled departure to a JFK local timestamp
# ============================================================

flight_date = pd.to_datetime(
    sample["FL_DATE"],
    errors="coerce",
).dt.normalize()

dep_time = pd.to_numeric(
    sample["CRS_DEP_TIME"],
    errors="coerce",
)

elapsed = pd.to_numeric(
    sample["CRS_ELAPSED_TIME"],
    errors="coerce",
)

# BTS time is stored as HHMM:
# 930 = 09:30, 1435 = 14:35, and 2400 = next day at 00:00.
valid_time = (
    dep_time.notna()
    & dep_time.eq(dep_time // 1)
    & (
        (
            dep_time.ge(0)
            & dep_time.lt(2400)
            & (dep_time % 100).lt(60)
        )
        | dep_time.eq(2400)
    )
)

if not valid_time.all():
    raise ValueError(
        "The sample contains an invalid CRS_DEP_TIME. "
        "Please inspect the selected rows."
    )

if elapsed.isna().any() or elapsed.le(0).any():
    raise ValueError(
        "The sample contains an invalid CRS_ELAPSED_TIME."
    )

hours = dep_time // 100
minutes = dep_time % 100

departure_naive = (
    flight_date
    + pd.to_timedelta(hours, unit="h")
    + pd.to_timedelta(minutes, unit="m")
)

# The test is for JFK in June, when local times are unambiguous.
sample["departure_jfk_local"] = (
    departure_naive.dt.tz_localize(
        "America/New_York",
        ambiguous="raise",
        nonexistent="raise",
    )
)

sample["departure_utc"] = (
    sample["departure_jfk_local"].dt.tz_convert("UTC")
)


# ============================================================
# Construct the prediction cutoff and scheduled arrival
# ============================================================

sample["prediction_cutoff_utc"] = (
    sample["departure_utc"] - pd.Timedelta(hours=24)
)

# Add scheduled elapsed time to departure UTC.
# We will later validate this against CRS_ARR_TIME.
sample["scheduled_arrival_utc"] = (
    sample["departure_utc"]
    + pd.to_timedelta(elapsed, unit="m")
)


# ============================================================
# Compare with the nominal previous_day2 forecast reference
# ============================================================
# The weather pilot is hourly. For this preliminary check,
# use the hour at or before the scheduled event.
#
# "Nominal reference" means weather valid hour minus 48 hours.
# It is NOT proof of the forecast's actual publication time.

sample["origin_weather_hour_utc"] = (
    sample["departure_utc"].dt.floor("h")
)

sample["dest_weather_hour_utc"] = (
    sample["scheduled_arrival_utc"].dt.floor("h")
)

sample["origin_nominal_reference_utc"] = (
    sample["origin_weather_hour_utc"]
    - pd.Timedelta(hours=48)
)

sample["dest_nominal_reference_utc"] = (
    sample["dest_weather_hour_utc"]
    - pd.Timedelta(hours=48)
)

sample["origin_nominal_before_cutoff"] = (
    sample["origin_nominal_reference_utc"]
    <= sample["prediction_cutoff_utc"]
)

sample["dest_nominal_before_cutoff"] = (
    sample["dest_nominal_reference_utc"]
    <= sample["prediction_cutoff_utc"]
)


# ============================================================
# Display examples
# ============================================================

display_columns = [
    "FL_DATE",
    "OP_UNIQUE_CARRIER",
    "OP_CARRIER_FL_NUM",
    "ORIGIN",
    "DEST",
    "departure_jfk_local",
    "departure_utc",
    "prediction_cutoff_utc",
    "scheduled_arrival_utc",
    "origin_weather_hour_utc",
    "origin_nominal_reference_utc",
    "origin_nominal_before_cutoff",
    "dest_weather_hour_utc",
    "dest_nominal_reference_utc",
    "dest_nominal_before_cutoff",
]

print("========== JFK FLIGHT TIMING EXAMPLES ==========")

for i, row in sample[display_columns].iterrows():
    print(f"\n--- Flight {i + 1} ---")
    for column in display_columns:
        print(f"{column}: {row[column]}")

print("\n========== IMPORTANT ==========")
print(
    "The nominal forecast reference is not an actual issue or "
    "publication timestamp. Availability still needs verification."
)

#%%

# ============================================================
# Step 5: Pilot merge — JFK origin weather
# ============================================================

# Copy the relevant columns from the JFK weather pilot
origin_weather = weather.copy()

# Rename the join keys and weather columns
origin_weather = origin_weather.rename(
    columns={
        "airport": "weather_airport",
        "time": "weather_time_utc",
        "temperature_2m_previous_day2": "origin_temperature_c",
        "precipitation_previous_day2": "origin_precipitation_mm",
        "snowfall_previous_day2": "origin_snowfall_cm",
        "wind_speed_10m_previous_day2": "origin_wind_speed_kmh",
        "cloud_cover_previous_day2": "origin_cloud_cover_pct",
    }
)

rows_before = len(sample)

# Match origin airport + scheduled departure weather hour
pilot_merged = sample.merge(
    origin_weather,
    how="left",
    left_on=["ORIGIN", "origin_weather_hour_utc"],
    right_on=["weather_airport", "weather_time_utc"],
    validate="many_to_one",
    indicator=True,
)

rows_after = len(pilot_merged)

print("========== PILOT MERGE CHECK ==========")
print(f"Flight rows before merge: {rows_before}")
print(f"Flight rows after merge:  {rows_after}")
print(f"Matched rows:             {(pilot_merged['_merge'] == 'both').sum()}")
print(f"Unmatched rows:           {(pilot_merged['_merge'] == 'left_only').sum()}")

print("\n========== MATCHED FLIGHT EXAMPLES ==========")

preview_columns = [
    "FL_DATE",
    "OP_UNIQUE_CARRIER",
    "OP_CARRIER_FL_NUM",
    "ORIGIN",
    "DEST",
    "departure_utc",
    "origin_weather_hour_utc",
    "origin_temperature_c",
    "origin_precipitation_mm",
    "origin_snowfall_cm",
    "origin_wind_speed_kmh",
    "origin_cloud_cover_pct",
    "_merge",
]

print(pilot_merged[preview_columns].to_string(index=False))

#%%

# ============================================================
# Step 6: Check weather coverage at multiple airports and dates
# ============================================================

test_airports = ["JFK", "LAX"]

test_periods = [
    ("2024-01-01", "2024-01-31"),
    ("2025-12-01", "2025-12-31"),
]

coverage_results = []

for airport_code in test_airports:

    airport_info = airports.loc[
        airports["airport"] == airport_code
    ].iloc[0]

    for start_date, end_date in test_periods:

        print(
            f"\nChecking {airport_code}: "
            f"{start_date} to {end_date}"
        )

        test_params = {
            "latitude": float(airport_info["latitude"]),
            "longitude": float(airport_info["longitude"]),
            "start_date": start_date,
            "end_date": end_date,
            "hourly": ",".join(variables),
            "timezone": "UTC",
        }

        try:
            test_response = requests.get(
                url,
                params=test_params,
                timeout=60,
            )

            if not test_response.ok:
                print(
                    f"Request failed: "
                    f"HTTP {test_response.status_code}"
                )
                print(test_response.text[:500])

                coverage_results.append({
                    "airport": airport_code,
                    "start_date": start_date,
                    "end_date": end_date,
                    "status": f"HTTP {test_response.status_code}",
                })
                continue

            test_data = test_response.json()

            if "hourly" not in test_data:
                raise ValueError("No hourly data returned.")

            test_weather = pd.DataFrame(test_data["hourly"])

            test_weather["time"] = pd.to_datetime(
                test_weather["time"],
                utc=True,
                errors="coerce",
            )

            expected_hours = (
                pd.Timestamp(end_date)
                - pd.Timestamp(start_date)
            ).days * 24 + 24

            result = {
                "airport": airport_code,
                "start_date": start_date,
                "end_date": end_date,
                "status": "OK",
                "expected_hours": expected_hours,
                "rows_returned": len(test_weather),
                "invalid_times": test_weather["time"].isna().sum(),
                "duplicate_times": test_weather["time"].duplicated().sum(),
            }

            for variable in variables:
                if variable in test_weather.columns:
                    result[f"{variable}_missing"] = (
                        test_weather[variable].isna().sum()
                    )
                else:
                    result[f"{variable}_missing"] = "NOT RETURNED"

            coverage_results.append(result)

            print(f"Expected hours: {expected_hours}")
            print(f"Rows returned:  {len(test_weather)}")

        except (requests.RequestException, ValueError) as error:
            print(f"Error: {error}")

            coverage_results.append({
                "airport": airport_code,
                "start_date": start_date,
                "end_date": end_date,
                "status": f"Error: {error}",
            })


coverage_summary = pd.DataFrame(coverage_results)

print("\n========== WEATHER COVERAGE SUMMARY ==========")
print(coverage_summary.to_string(index=False))

#%%

# ============================================================
# Step 7: Investigate early 2024 weather coverage
# ============================================================

airport_code = "JFK"

airport_info = airports.loc[
    airports["airport"] == airport_code
].iloc[0]

diagnostic_params = {
    "latitude": float(airport_info["latitude"]),
    "longitude": float(airport_info["longitude"]),
    "start_date": "2024-01-01",
    "end_date": "2024-02-29",
    "hourly": ",".join(variables),
    "timezone": "UTC",
}

print("Requesting JFK weather for January–February 2024...")

diagnostic_response = requests.get(
    url,
    params=diagnostic_params,
    timeout=60,
)

print(f"HTTP status: {diagnostic_response.status_code}")

if not diagnostic_response.ok:
    raise RuntimeError(
        f"Request failed:\n{diagnostic_response.text[:1000]}"
    )

diagnostic_data = diagnostic_response.json()

if "hourly" not in diagnostic_data:
    raise ValueError(
        f"No hourly data returned:\n{diagnostic_data}"
    )

diagnostic_weather = pd.DataFrame(
    diagnostic_data["hourly"]
)

diagnostic_weather["time"] = pd.to_datetime(
    diagnostic_weather["time"],
    utc=True,
    errors="coerce",
)

# Use temperature as the first example for finding
# the earliest and latest non-missing values.
test_variable = "temperature_2m_previous_day2"

if test_variable not in diagnostic_weather.columns:
    raise KeyError(
        f"Variable not returned: {test_variable}"
    )

available = diagnostic_weather.loc[
    diagnostic_weather[test_variable].notna(),
    "time",
]

print("\n========== FIRST AND LAST AVAILABLE VALUES ==========")

if available.empty:
    print("No non-missing temperature forecasts were found.")
else:
    print(f"First available: {available.min()}")
    print(f"Last available:  {available.max()}")

# Summarize missing values by UTC day for all five variables.
diagnostic_weather["date_utc"] = (
    diagnostic_weather["time"].dt.date
)

daily_missing = (
    diagnostic_weather
    .groupby("date_utc")[variables]
    .agg(lambda column: column.isna().sum())
)

print("\n========== MISSING HOURS BY UTC DAY ==========")
print("A complete day should have 0 missing hours.")
print(daily_missing.to_string())

print("\n========== TOTAL MISSING VALUES ==========")
print(diagnostic_weather[variables].isna().sum())

#%%

# ============================================================
# Step 8: Compare weather model coverage
# ============================================================

# These variables should already be defined in previous cells:
# airports, url, variables
#
# Run the earlier cells first if you restarted the kernel.

test_airports = ["JFK", "LAX"]

# None means the API's default model selection.
model_options = {
    "default": None,
    "gfs_global": "gfs_global",
}

start_date = "2024-01-01"
end_date = "2024-01-31"

model_results = []

for airport_code in test_airports:

    airport_info = airports.loc[
        airports["airport"] == airport_code
    ].iloc[0]

    for model_name, model_value in model_options.items():

        print(
            f"\nChecking airport={airport_code}, "
            f"model={model_name}"
        )

        model_params = {
            "latitude": float(airport_info["latitude"]),
            "longitude": float(airport_info["longitude"]),
            "start_date": start_date,
            "end_date": end_date,
            "hourly": ",".join(variables),
            "timezone": "UTC",
        }

        if model_value is not None:
            model_params["models"] = model_value

        result = {
            "airport": airport_code,
            "model_requested": model_name,
            "status": None,
        }

        try:
            model_response = requests.get(
                url,
                params=model_params,
                timeout=60,
            )

            if not model_response.ok:
                result["status"] = (
                    f"HTTP {model_response.status_code}"
                )
                print(
                    f"Request failed: "
                    f"{model_response.text[:500]}"
                )
                model_results.append(result)
                continue

            model_data = model_response.json()

            if "hourly" not in model_data:
                raise ValueError("No hourly data returned.")

            model_weather = pd.DataFrame(
                model_data["hourly"]
            )

            model_weather["time"] = pd.to_datetime(
                model_weather["time"],
                utc=True,
                errors="coerce",
            )

            result["status"] = "OK"
            result["rows"] = len(model_weather)
            result["invalid_times"] = (
                model_weather["time"].isna().sum()
            )
            result["duplicate_times"] = (
                model_weather["time"].duplicated().sum()
            )

            print(f"Rows returned: {len(model_weather)}")

            # Some model selections may append a model suffix
            # to returned column names, so show actual keys.
            print(
                "Returned weather columns:",
                [
                    col for col in model_weather.columns
                    if col != "time"
                ],
            )

            for variable in variables:

                matching_columns = [
                    col for col in model_weather.columns
                    if col == variable
                    or col.startswith(variable + "_")
                ]

                if len(matching_columns) != 1:
                    result[f"{variable}_missing"] = "NOT FOUND / AMBIGUOUS"
                    result[f"{variable}_first"] = None
                    continue

                actual_column = matching_columns[0]

                result[f"{variable}_missing"] = (
                    model_weather[actual_column].isna().sum()
                )

                available_times = model_weather.loc[
                    model_weather[actual_column].notna(),
                    "time",
                ]

                result[f"{variable}_first"] = (
                    available_times.min()
                    if not available_times.empty
                    else None
                )

            model_results.append(result)

        except (
            requests.RequestException,
            ValueError,
        ) as error:

            result["status"] = f"Error: {error}"
            model_results.append(result)
            print(f"Error: {error}")


model_comparison = pd.DataFrame(model_results)

print("\n========== MODEL COVERAGE COMPARISON ==========")
print(model_comparison.to_string(index=False))

#%%

# ============================================================
# Step 9: Check monthly weather coverage for two airports
# ============================================================

coverage_airports = ["JFK", "LAX"]

coverage_start = "2024-01-01"
coverage_end = "2025-12-31"

monthly_results = []

for airport_code in coverage_airports:

    airport_rows = airports.loc[
        airports["airport"] == airport_code
    ]

    if len(airport_rows) != 1:
        raise ValueError(
            f"Expected one row for {airport_code}; "
            f"found {len(airport_rows)}."
        )

    airport_info = airport_rows.iloc[0]

    coverage_params = {
        "latitude": float(airport_info["latitude"]),
        "longitude": float(airport_info["longitude"]),
        "start_date": coverage_start,
        "end_date": coverage_end,
        "hourly": ",".join(variables),
        "timezone": "UTC",
    }

    print(f"\nChecking two-year coverage for {airport_code}...")

    try:
        coverage_response = requests.get(
            url,
            params=coverage_params,
            timeout=120,
        )

        if not coverage_response.ok:
            print(
                f"Request failed: HTTP "
                f"{coverage_response.status_code}"
            )
            print(coverage_response.text[:500])
            continue

        coverage_data = coverage_response.json()

        if "hourly" not in coverage_data:
            print("No hourly data returned.")
            continue

        coverage_weather = pd.DataFrame(
            coverage_data["hourly"]
        )

        missing_columns = [
            col for col in variables
            if col not in coverage_weather.columns
        ]

        if missing_columns:
            print(
                f"Weather columns not returned: "
                f"{missing_columns}"
            )
            continue

        coverage_weather["time"] = pd.to_datetime(
            coverage_weather["time"],
            utc=True,
            errors="coerce",
        )

        print(f"Rows returned: {len(coverage_weather):,}")
        print(
            "Invalid timestamps:",
            coverage_weather["time"].isna().sum(),
        )
        print(
            "Duplicate timestamps:",
            coverage_weather["time"].duplicated().sum(),
        )

        # Create a year-month label in UTC
        coverage_weather["month"] = (
            coverage_weather["time"].dt.strftime("%Y-%m")
        )

        # Count missing values for each variable in each month
        monthly_missing = (
            coverage_weather
            .groupby("month")[variables]
            .agg(lambda column: column.isna().sum())
            .reset_index()
        )

        monthly_missing.insert(0, "airport", airport_code)

        # Add the number of hourly rows returned each month
        rows_per_month = (
            coverage_weather
            .groupby("month")
            .size()
            .rename("rows_returned")
            .reset_index()
        )

        monthly_missing = monthly_missing.merge(
            rows_per_month,
            on="month",
            how="left",
            validate="one_to_one",
        )

        monthly_results.append(monthly_missing)

    except requests.RequestException as error:
        print(f"Request error: {error}")


if monthly_results:

    monthly_coverage = pd.concat(
        monthly_results,
        ignore_index=True,
    )

    print("\n========== MONTHLY WEATHER COVERAGE ==========")
    print(monthly_coverage.to_string(index=False))

else:
    print("\nNo coverage results were returned.")

#%%

# ============================================================
# Step 10: Download exploratory weather data for 25 airports
# ============================================================

import json
import time


# Where the exploratory weather files will be stored
weather_output_dir = (
    PROJECT_ROOT / "data" / "raw" / "weather" / "previous_day2_default"
)

weather_output_dir.mkdir(parents=True, exist_ok=True)

download_start = "2024-01-01"
download_end = "2026-01-02"

download_results = []

for _, airport_info in airports.iterrows():

    airport_code = airport_info["airport"]

    csv_file = (
        weather_output_dir
        / f"{airport_code}_2024_2025_previous_day2.csv.gz"
    )

    metadata_file = (
        weather_output_dir
        / f"{airport_code}_2024_2025_previous_day2_metadata.json"
    )

    print(f"\n========== {airport_code} ==========")

    # Avoid overwriting existing results
    if csv_file.exists() or metadata_file.exists():
        print("Output already exists; skipped to avoid overwriting.")

        download_results.append({
            "airport": airport_code,
            "status": "skipped_existing",
        })
        continue

    request_params = {
        "latitude": float(airport_info["latitude"]),
        "longitude": float(airport_info["longitude"]),
        "start_date": download_start,
        "end_date": download_end,
        "hourly": ",".join(variables),
        "timezone": "UTC",
    }

    try:
        weather_response = requests.get(
            url,
            params=request_params,
            timeout=120,
        )

        if not weather_response.ok:
            print(
                f"Request failed: HTTP "
                f"{weather_response.status_code}"
            )
            print(weather_response.text[:500])

            download_results.append({
                "airport": airport_code,
                "status": f"HTTP {weather_response.status_code}",
            })
            continue

        weather_data = weather_response.json()

        if "hourly" not in weather_data:
            raise ValueError(
                "The response did not contain hourly data."
            )

        airport_weather = pd.DataFrame(
            weather_data["hourly"]
        )

        missing_columns = [
            col for col in variables
            if col not in airport_weather.columns
        ]

        if missing_columns:
            raise ValueError(
                f"Missing weather columns: {missing_columns}"
            )

        airport_weather["time"] = pd.to_datetime(
            airport_weather["time"],
            utc=True,
            errors="coerce",
        )

        if airport_weather["time"].isna().any():
            raise ValueError("Invalid timestamps found.")

        if airport_weather["time"].duplicated().any():
            raise ValueError("Duplicate timestamps found.")

        airport_weather.insert(
            0,
            "airport",
            airport_code,
        )

        # Save the hourly weather data
        airport_weather.to_csv(
            csv_file,
            index=False,
            compression="gzip",
        )

        # Save request details for reproducibility.
        # "default" means no explicit model was requested;
        # it does not identify the underlying model for each value.
        metadata = {
            "airport": airport_code,
            "endpoint": url,
            "request_parameters": request_params,
            "model_requested": "API default / best match",
            "returned_latitude": weather_data.get("latitude"),
            "returned_longitude": weather_data.get("longitude"),
            "returned_timezone": weather_data.get("timezone"),
            "hourly_units": weather_data.get("hourly_units"),
            "purpose": (
                "Exploratory coverage data; forecast availability "
                "at the prediction cutoff has not been verified."
            ),
        }

        with metadata_file.open(
            "w",
            encoding="utf-8",
        ) as file:
            json.dump(
                metadata,
                file,
                indent=2,
                ensure_ascii=False,
            )

        result = {
            "airport": airport_code,
            "status": "downloaded",
            "rows": len(airport_weather),
            "first_time": airport_weather["time"].min(),
            "last_time": airport_weather["time"].max(),
        }

        for variable in variables:
            result[f"{variable}_missing"] = (
                airport_weather[variable].isna().sum()
            )

        download_results.append(result)

        print(f"Rows saved: {len(airport_weather):,}")
        print(f"First time: {airport_weather['time'].min()}")
        print(f"Last time:  {airport_weather['time'].max()}")
        print("Missing values:")
        print(airport_weather[variables].isna().sum())

        # Short pause between requests
        time.sleep(1)

    except (
        requests.RequestException,
        ValueError,
        OSError,
    ) as error:

        print(f"Error for {airport_code}: {error}")

        download_results.append({
            "airport": airport_code,
            "status": f"error: {error}",
        })


# ============================================================
# Download summary
# ============================================================

download_summary = pd.DataFrame(download_results)

print("\n========== DOWNLOAD SUMMARY ==========")
print(download_summary.to_string(index=False))

print("\nFiles saved under:")
print(weather_output_dir)

#%%

# ============================================================
# Step 11: Validate all downloaded weather files
# ============================================================

import pandas as pd

weather_dir = (
    PROJECT_ROOT
    / "data"
    / "raw"
    / "weather"
    / "previous_day2_default"
)

expected_times = pd.date_range(
    start="2024-01-01 00:00",
    end="2026-01-02 23:00",
    freq="h",
    tz="UTC",
)

expected_missing_times = pd.date_range(
    start="2024-01-01 00:00",
    end="2024-01-20 11:00",
    freq="h",
    tz="UTC",
)

weather_variables = [
    "temperature_2m_previous_day2",
    "precipitation_previous_day2",
    "snowfall_previous_day2",
    "wind_speed_10m_previous_day2",
    "cloud_cover_previous_day2",
]

validation_results = []

for airport_code in airports["airport"]:

    file_path = (
        weather_dir
        / f"{airport_code}_2024_2025_previous_day2.csv.gz"
    )

    result = {"airport": airport_code}

    if not file_path.exists():
        result["status"] = "FILE NOT FOUND"
        validation_results.append(result)
        continue

    airport_weather = pd.read_csv(file_path)

    required_columns = [
        "airport",
        "time",
        *weather_variables,
    ]

    missing_columns = [
        col for col in required_columns
        if col not in airport_weather.columns
    ]

    if missing_columns:
        result["status"] = f"Missing columns: {missing_columns}"
        validation_results.append(result)
        continue

    airport_weather["time"] = pd.to_datetime(
        airport_weather["time"],
        utc=True,
        errors="coerce",
    )

    actual_times = pd.DatetimeIndex(
        airport_weather["time"].dropna()
    )

    result["status"] = "checked"
    result["rows"] = len(airport_weather)
    result["invalid_times"] = airport_weather["time"].isna().sum()
    result["duplicate_times"] = airport_weather["time"].duplicated().sum()
    result["missing_hours"] = len(expected_times.difference(actual_times))
    result["unexpected_hours"] = len(actual_times.difference(expected_times))
    result["wrong_airport_codes"] = (
        airport_weather["airport"].isna()
        | airport_weather["airport"].ne(airport_code)
    ).sum()

    # Check each variable's missing timestamps against the
    # early-January period already observed for JFK.
    for variable in weather_variables:

        missing_times = pd.DatetimeIndex(
            airport_weather.loc[
                airport_weather[variable].isna(),
                "time",
            ].dropna()
        )

        same_period = (
            len(missing_times) == len(expected_missing_times)
            and missing_times.difference(expected_missing_times).empty
            and expected_missing_times.difference(missing_times).empty
        )

        short_name = variable.replace("_previous_day2", "")

        result[f"{short_name}_missing"] = (
            airport_weather[variable].isna().sum()
        )
        result[f"{short_name}_same_early_gap"] = same_period

    validation_results.append(result)


weather_validation = pd.DataFrame(validation_results)

print("========== WEATHER FILE VALIDATION ==========")
print(weather_validation.to_string(index=False))

print("\n========== OVERALL CHECK ==========")

if (
    len(weather_validation) == len(airports)
    and weather_validation["status"].eq("checked").all()
):
    issue_columns = [
        "invalid_times",
        "duplicate_times",
        "missing_hours",
        "unexpected_hours",
        "wrong_airport_codes",
    ]

    print(
        "Total time / airport issues:",
        int(weather_validation[issue_columns].sum().sum()),
    )

    gap_columns = [
        col for col in weather_validation.columns
        if col.endswith("_same_early_gap")
    ]

    print(
        "All variables share JFK's early missing period:",
        bool(weather_validation[gap_columns].all().all()),
    )
else:
    print("Some files could not be fully checked.")
# %%

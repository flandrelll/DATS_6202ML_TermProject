#%%

from pathlib import Path

import pandas as pd


# ============================================================
# 1. Project paths
# ============================================================

PROJECT_ROOT = Path(
    r"C:\Users\sakuy\Documents\GitHub\DATS_6202ML_TermProject"
)

flight_file = (
    PROJECT_ROOT
    / "data"
    / "processed_data"
    / "bts_2024_2025_preprocessed.csv.gz"
)

airport_file = (
    PROJECT_ROOT
    / "data"
    / "external"
    / "airport_reference.csv"
)

weather_dir = (
    PROJECT_ROOT
    / "data"
    / "raw"
    / "weather"
    / "previous_day2_default"
)

for path in [flight_file, airport_file, weather_dir]:
    if not path.exists():
        raise FileNotFoundError(f"Path not found: {path}")


# ============================================================
# 2. Load airport reference table
# ============================================================

airports = pd.read_csv(airport_file)

timezone_map = (
    airports
    .set_index("airport")["timezone"]
    .to_dict()
)

print("Airport reference loaded:", len(airports), "airports")


# ============================================================
# 3. Select 10 flight records for the pilot
# ============================================================

flight_columns = [
    "FL_DATE",
    "OP_UNIQUE_CARRIER",
    "OP_CARRIER_FL_NUM",
    "ORIGIN",
    "DEST",
    "CRS_DEP_TIME",
    "CRS_ARR_TIME",
    "CRS_ELAPSED_TIME",
    "CANCELLED",
    "DIVERTED",
    "ARR_DELAY",
]

sample_parts = []

for chunk in pd.read_csv(
    flight_file,
    usecols=flight_columns,
    chunksize=100_000,
    low_memory=False,
):
    dates = pd.to_datetime(
        chunk["FL_DATE"],
        errors="coerce",
    )

    selected = chunk.loc[
        dates.eq(pd.Timestamp("2024-06-10"))
    ].copy()

    if not selected.empty:
        sample_parts.append(selected.head(10))

    if sum(len(part) for part in sample_parts) >= 10:
        break

if not sample_parts:
    raise ValueError("No flights found for 2024-06-10.")

flights = (
    pd.concat(sample_parts, ignore_index=True)
    .head(10)
    .copy()
)

print("\nPilot flight rows:", len(flights))


# ============================================================
# 4. Convert scheduled departure to UTC
# ============================================================

flight_date = pd.to_datetime(
    flights["FL_DATE"],
    errors="coerce",
).dt.normalize()

dep_time = pd.to_numeric(
    flights["CRS_DEP_TIME"],
    errors="coerce",
)

elapsed = pd.to_numeric(
    flights["CRS_ELAPSED_TIME"],
    errors="coerce",
)

# Validate HHMM format. 2400 means midnight on the next day.
valid_dep_time = (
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

if not valid_dep_time.all():
    raise ValueError("Invalid scheduled departure time in sample.")

if elapsed.isna().any() or elapsed.le(0).any():
    raise ValueError("Invalid scheduled elapsed time in sample.")

departure_naive = (
    flight_date
    + pd.to_timedelta(dep_time // 100, unit="h")
    + pd.to_timedelta(dep_time % 100, unit="m")
)

flights["departure_utc"] = pd.NaT
flights["departure_utc"] = pd.to_datetime(
    flights["departure_utc"],
    utc=True,
)

# Convert using the time zone of each origin airport.
for origin, indices in flights.groupby("ORIGIN").groups.items():

    if origin not in timezone_map:
        raise ValueError(f"No time zone found for {origin}")

    local_times = departure_naive.loc[indices].dt.tz_localize(
        timezone_map[origin],
        ambiguous="raise",
        nonexistent="raise",
    )

    flights.loc[indices, "departure_utc"] = (
        local_times.dt.tz_convert("UTC")
    )


# ============================================================
# 5. Compute arrival and weather matching times
# ============================================================

flights["prediction_cutoff_utc"] = (
    flights["departure_utc"] - pd.Timedelta(hours=24)
)

# Estimate scheduled arrival UTC from scheduled elapsed time.
flights["scheduled_arrival_utc"] = (
    flights["departure_utc"]
    + pd.to_timedelta(elapsed, unit="m")
)

flights["origin_weather_hour_utc"] = (
    flights["departure_utc"].dt.floor("h")
)

flights["dest_weather_hour_utc"] = (
    flights["scheduled_arrival_utc"].dt.floor("h")
)

# Compare nominal day-2 reference with the prediction cutoff.
# This is NOT the actual forecast publication timestamp.
flights["origin_nominal_reference_utc"] = (
    flights["origin_weather_hour_utc"]
    - pd.Timedelta(hours=48)
)

flights["dest_nominal_reference_utc"] = (
    flights["dest_weather_hour_utc"]
    - pd.Timedelta(hours=48)
)

flights["origin_nominal_before_cutoff"] = (
    flights["origin_nominal_reference_utc"]
    <= flights["prediction_cutoff_utc"]
)

flights["dest_nominal_before_cutoff"] = (
    flights["dest_nominal_reference_utc"]
    <= flights["prediction_cutoff_utc"]
)


# ============================================================
# 6. Load weather for airports in the sample
# ============================================================

weather_columns = [
    "temperature_2m_previous_day2",
    "precipitation_previous_day2",
    "snowfall_previous_day2",
    "wind_speed_10m_previous_day2",
    "cloud_cover_previous_day2",
]

airports_needed = sorted(
    set(flights["ORIGIN"]) | set(flights["DEST"])
)

weather_parts = []

for airport_code in airports_needed:

    file_path = (
        weather_dir
        / f"{airport_code}_2024_2025_previous_day2.csv.gz"
    )

    if not file_path.exists():
        raise FileNotFoundError(
            f"Weather file not found: {file_path}"
        )

    airport_weather = pd.read_csv(file_path)

    airport_weather["time"] = pd.to_datetime(
        airport_weather["time"],
        utc=True,
        errors="coerce",
    )

    weather_parts.append(airport_weather)

weather_all = pd.concat(
    weather_parts,
    ignore_index=True,
)

if weather_all.duplicated(["airport", "time"]).any():
    raise ValueError(
        "Duplicate airport/time combinations found."
    )

print("Weather airports loaded:", airports_needed)


# ============================================================
# 7. Merge origin weather
# ============================================================

origin_weather = weather_all[
    ["airport", "time"] + weather_columns
].copy()

origin_weather = origin_weather.rename(
    columns={
        "airport": "origin_weather_airport",
        "time": "origin_weather_time",
        **{
            col: "origin_" + col
            for col in weather_columns
        },
    }
)

pilot = flights.merge(
    origin_weather,
    how="left",
    left_on=["ORIGIN", "origin_weather_hour_utc"],
    right_on=["origin_weather_airport", "origin_weather_time"],
    validate="many_to_one",
    indicator="origin_merge",
)


# ============================================================
# 8. Merge destination weather
# ============================================================

dest_weather = weather_all[
    ["airport", "time"] + weather_columns
].copy()

dest_weather = dest_weather.rename(
    columns={
        "airport": "dest_weather_airport",
        "time": "dest_weather_time",
        **{
            col: "dest_" + col
            for col in weather_columns
        },
    }
)

pilot = pilot.merge(
    dest_weather,
    how="left",
    left_on=["DEST", "dest_weather_hour_utc"],
    right_on=["dest_weather_airport", "dest_weather_time"],
    validate="many_to_one",
    indicator="dest_merge",
)


# ============================================================
# 9. Check results
# ============================================================

print("\n========== PILOT MERGE SUMMARY ==========")
print("Rows before merge:", len(flights))
print("Rows after merge: ", len(pilot))

print(
    "\nOrigin merge:",
    pilot["origin_merge"].value_counts().to_dict(),
)

print(
    "Destination merge:",
    pilot["dest_merge"].value_counts().to_dict(),
)

print(
    "\nOrigin nominal reference before cutoff:",
    pilot["origin_nominal_before_cutoff"].value_counts().to_dict(),
)

print(
    "Destination nominal reference before cutoff:",
    pilot["dest_nominal_before_cutoff"].value_counts().to_dict(),
)

print("\n========== SAMPLE RESULTS ==========")

preview_columns = [
    "FL_DATE",
    "OP_UNIQUE_CARRIER",
    "OP_CARRIER_FL_NUM",
    "ORIGIN",
    "DEST",
    "departure_utc",
    "scheduled_arrival_utc",
    "origin_temperature_2m_previous_day2",
    "dest_temperature_2m_previous_day2",
    "origin_precipitation_previous_day2",
    "dest_precipitation_previous_day2",
    "origin_merge",
    "dest_merge",
]

print(pilot[preview_columns].to_string(index=False))

#%%

# ============================================================
# Step 10: Check scheduled arrival time against BTS
# ============================================================

# Convert our calculated UTC arrival into destination local time.
# Use strings so different time zones can be displayed together.
pilot["calculated_arrival_local"] = None
pilot["calculated_arrival_hhmm"] = pd.NA

for destination, indices in pilot.groupby("DEST").groups.items():

    if destination not in timezone_map:
        raise ValueError(
            f"No time zone found for {destination}"
        )

    local_arrival = (
        pilot.loc[indices, "scheduled_arrival_utc"]
        .dt.tz_convert(timezone_map[destination])
    )

    pilot.loc[indices, "calculated_arrival_local"] = (
        local_arrival.astype(str)
    )

    pilot.loc[indices, "calculated_arrival_hhmm"] = (
        local_arrival.dt.hour * 100
        + local_arrival.dt.minute
    ).astype(int)


# BTS may represent midnight as 2400; compare it as 0000.
scheduled_arrival = pd.to_numeric(
    pilot["CRS_ARR_TIME"],
    errors="coerce",
)

valid_arrival = (
    scheduled_arrival.notna()
    & scheduled_arrival.eq(scheduled_arrival // 1)
    & (
        (
            scheduled_arrival.ge(0)
            & scheduled_arrival.lt(2400)
            & (scheduled_arrival % 100).lt(60)
        )
        | scheduled_arrival.eq(2400)
    )
)

pilot["arrival_time_comparable"] = valid_arrival

pilot["arrival_time_matches"] = (
    valid_arrival
    & pilot["calculated_arrival_hhmm"].eq(
        scheduled_arrival.replace(2400, 0)
    )
)

print("========== ARRIVAL TIME CHECK ==========")

print(
    "Comparable rows:",
    pilot["arrival_time_comparable"].sum(),
)

print(
    "Matching rows:",
    pilot["arrival_time_matches"].sum(),
)

print(
    "Mismatching rows:",
    (
        pilot["arrival_time_comparable"]
        & ~pilot["arrival_time_matches"]
    ).sum(),
)

print(
    "Invalid or missing BTS arrival times:",
    (~pilot["arrival_time_comparable"]).sum(),
)

print("\n========== ARRIVAL TIME EXAMPLES ==========")

arrival_check_columns = [
    "ORIGIN",
    "DEST",
    "departure_utc",
    "scheduled_arrival_utc",
    "calculated_arrival_local",
    "CRS_ARR_TIME",
    "calculated_arrival_hhmm",
    "arrival_time_matches",
]

print(
    pilot[arrival_check_columns]
    .to_string(index=False)
)

#%%

# ============================================================
# Step 11: Inspect cross-time-zone and DST examples
# ============================================================

# US daylight-saving transition dates during our study period.
# We include both the spring-forward and fall-back dates.
dst_dates = {
    "2024-03-10",
    "2024-11-03",
    "2025-03-09",
    "2025-11-02",
}

case_samples = {
    "JFK_to_LAX": [],
    "LAX_to_JFK": [],
    "DST_transition": [],
}

target_per_case = 3

sample_columns = [
    "FL_DATE",
    "OP_UNIQUE_CARRIER",
    "OP_CARRIER_FL_NUM",
    "ORIGIN",
    "DEST",
    "CRS_DEP_TIME",
    "CRS_ARR_TIME",
    "CRS_ELAPSED_TIME",
]

for chunk in pd.read_csv(
    flight_file,
    usecols=sample_columns,
    chunksize=100_000,
    low_memory=False,
):
    # Only add as many records as we still need.
    case_masks = {
        "JFK_to_LAX": (
            chunk["ORIGIN"].eq("JFK")
            & chunk["DEST"].eq("LAX")
        ),
        "LAX_to_JFK": (
            chunk["ORIGIN"].eq("LAX")
            & chunk["DEST"].eq("JFK")
        ),
        "DST_transition": (
            chunk["FL_DATE"].astype(str).str[:10].isin(dst_dates)
        ),
    }

    for case_name, mask in case_masks.items():

        current_count = sum(
            len(part) for part in case_samples[case_name]
        )

        remaining = target_per_case - current_count

        if remaining > 0:
            selected = chunk.loc[mask].head(remaining).copy()

            if not selected.empty:
                case_samples[case_name].append(selected)

    if all(
        sum(len(part) for part in parts) >= target_per_case
        for parts in case_samples.values()
    ):
        break


# ============================================================
# Convert and inspect individual examples
# ============================================================

print("========== CROSS-TIME-ZONE AND DST EXAMPLES ==========")

for case_name, parts in case_samples.items():

    print(f"\n--- {case_name} ---")

    if not parts:
        print("No examples found.")
        continue

    examples = pd.concat(parts, ignore_index=True)

    for _, row in examples.iterrows():

        origin = row["ORIGIN"]
        destination = row["DEST"]

        departure_time = pd.to_numeric(
            row["CRS_DEP_TIME"],
            errors="coerce",
        )

        elapsed_minutes = pd.to_numeric(
            row["CRS_ELAPSED_TIME"],
            errors="coerce",
        )

        date = pd.to_datetime(
            row["FL_DATE"],
            errors="coerce",
        )

        valid_time = (
            pd.notna(departure_time)
            and departure_time == int(departure_time)
            and (
                (
                    0 <= departure_time < 2400
                    and departure_time % 100 < 60
                )
                or departure_time == 2400
            )
        )

        if (
            pd.isna(date)
            or not valid_time
            or pd.isna(elapsed_minutes)
            or elapsed_minutes <= 0
            or origin not in timezone_map
            or destination not in timezone_map
        ):
            print(
                f"{origin} → {destination}: "
                "invalid or missing input"
            )
            continue

        departure_time = int(departure_time)

        # 2400 is handled as 24 hours after the flight date.
        departure_naive = (
            date.normalize()
            + pd.Timedelta(hours=departure_time // 100)
            + pd.Timedelta(minutes=departure_time % 100)
        )

        # Do not guess when local clock time is ambiguous or
        # nonexistent during a daylight-saving transition.
        departure_local = departure_naive.tz_localize(
            timezone_map[origin],
            ambiguous="NaT",
            nonexistent="NaT",
        )

        print(
            f"\nFlight: {row['OP_UNIQUE_CARRIER']} "
            f"{row['OP_CARRIER_FL_NUM']} "
            f"| {origin} → {destination}"
        )

        if pd.isna(departure_local):
            print(
                "Departure time is ambiguous or nonexistent "
                "in the origin time zone."
            )
            continue

        departure_utc = departure_local.tz_convert("UTC")

        arrival_utc = (
            departure_utc
            + pd.Timedelta(minutes=float(elapsed_minutes))
        )

        arrival_local = arrival_utc.tz_convert(
            timezone_map[destination]
        )

        calculated_hhmm = (
            arrival_local.hour * 100
            + arrival_local.minute
        )

        bts_arrival = pd.to_numeric(
            row["CRS_ARR_TIME"],
            errors="coerce",
        )

        valid_bts_arrival = (
            pd.notna(bts_arrival)
            and bts_arrival == int(bts_arrival)
            and (
                (
                    0 <= bts_arrival < 2400
                    and bts_arrival % 100 < 60
                )
                or bts_arrival == 2400
            )
        )

        if valid_bts_arrival:
            bts_arrival = int(bts_arrival)
            normalized_bts_arrival = (
                0 if bts_arrival == 2400 else bts_arrival
            )
            matches = (
                calculated_hhmm == normalized_bts_arrival
            )
        else:
            matches = "Invalid or missing BTS arrival time"

        print(f"Scheduled departure local: {departure_local}")
        print(f"Scheduled departure UTC:   {departure_utc}")
        print(f"Calculated arrival UTC:    {arrival_utc}")
        print(f"Calculated arrival local:  {arrival_local}")
        print(f"BTS arrival HHMM:          {row['CRS_ARR_TIME']}")
        print(f"Calculated arrival HHMM:   {calculated_hhmm}")
        print(f"Arrival time matches:      {matches}")
#%%
# ============================================================
# Step 12: Audit all flights on DST transition dates
# ============================================================

dst_dates = {
    "2024-03-10",
    "2024-11-03",
    "2025-03-09",
    "2025-11-02",
}

dst_columns = [
    "FL_DATE",
    "OP_UNIQUE_CARRIER",
    "OP_CARRIER_FL_NUM",
    "ORIGIN",
    "DEST",
    "CRS_DEP_TIME",
    "CRS_ARR_TIME",
    "CRS_ELAPSED_TIME",
]

dst_parts = []

for chunk in pd.read_csv(
    flight_file,
    usecols=dst_columns,
    chunksize=100_000,
    low_memory=False,
):
    date_strings = chunk["FL_DATE"].astype(str).str[:10]

    selected = chunk.loc[
        date_strings.isin(dst_dates)
    ].copy()

    if not selected.empty:
        dst_parts.append(selected)

if not dst_parts:
    raise ValueError(
        "No flights found for the four DST transition dates."
    )

dst_flights = pd.concat(
    dst_parts,
    ignore_index=True,
)

print("========== DST AUDIT ==========")
print(f"Flights on transition dates: {len(dst_flights):,}")


# ============================================================
# Validate and construct local departure timestamps
# ============================================================

flight_dates = pd.to_datetime(
    dst_flights["FL_DATE"],
    errors="coerce",
).dt.normalize()

dep_times = pd.to_numeric(
    dst_flights["CRS_DEP_TIME"],
    errors="coerce",
)

valid_dep_times = (
    dep_times.notna()
    & dep_times.eq(dep_times // 1)
    & (
        (
            dep_times.ge(0)
            & dep_times.lt(2400)
            & dep_times.mod(100).lt(60)
        )
        | dep_times.eq(2400)
    )
)

departure_naive = (
    flight_dates
    + pd.to_timedelta(dep_times // 100, unit="h")
    + pd.to_timedelta(dep_times % 100, unit="m")
)

# Initialize an empty timezone-aware UTC column.
dst_flights["departure_utc"] = pd.to_datetime(
    pd.Series(pd.NaT, index=dst_flights.index),
    utc=True,
)

unknown_origins = set(dst_flights["ORIGIN"]) - set(timezone_map)

if unknown_origins:
    raise ValueError(
        f"Missing origin time zones: {sorted(unknown_origins)}"
    )

for origin, indices in dst_flights.groupby("ORIGIN").groups.items():

    # Both ambiguous and nonexistent local times become NaT.
    local_times = departure_naive.loc[indices].dt.tz_localize(
        timezone_map[origin],
        ambiguous="NaT",
        nonexistent="NaT",
    )

    dst_flights.loc[indices, "departure_utc"] = (
        local_times.dt.tz_convert("UTC")
    )


# ============================================================
# Report issues
# ============================================================

invalid_input = (
    flight_dates.isna()
    | ~valid_dep_times
)

# These rows had a valid date and HHMM but could not be
# uniquely localized in the origin airport's time zone.
dst_unresolved = (
    ~invalid_input
    & dst_flights["departure_utc"].isna()
)

print(f"Invalid date or departure time: {invalid_input.sum():,}")
print(
    "Ambiguous or nonexistent local departure time:",
    f"{dst_unresolved.sum():,}",
)

if dst_unresolved.any():

    print("\n========== UNRESOLVED EXAMPLES ==========")

    print(
        dst_flights.loc[
            dst_unresolved,
            [
                "FL_DATE",
                "OP_UNIQUE_CARRIER",
                "OP_CARRIER_FL_NUM",
                "ORIGIN",
                "DEST",
                "CRS_DEP_TIME",
                "CRS_ARR_TIME",
                "CRS_ELAPSED_TIME",
            ],
        ]
        .head(20)
        .to_string(index=False)
    )

print("\n========== FLIGHTS BY TRANSITION DATE ==========")
print(
    dst_flights["FL_DATE"]
    .astype(str)
    .str[:10]
    .value_counts()
    .sort_index()
)
# %%
#%%

# ============================================================
# Step 13: Investigate ambiguous departure times
# ============================================================

unresolved = dst_flights.loc[dst_unresolved].copy()

if unresolved.empty:

    print("No unresolved departure times to inspect.")

else:

    candidate_results = []

    for _, row in unresolved.iterrows():

        origin = row["ORIGIN"]
        destination = row["DEST"]

        flight_date = pd.to_datetime(
            row["FL_DATE"],
            errors="coerce",
        ).normalize()

        dep_hhmm = int(row["CRS_DEP_TIME"])

        departure_naive = (
            flight_date
            + pd.Timedelta(hours=dep_hhmm // 100)
            + pd.Timedelta(minutes=dep_hhmm % 100)
        )

        elapsed_minutes = float(
            row["CRS_ELAPSED_TIME"]
        )

        bts_arrival = pd.to_numeric(
            row["CRS_ARR_TIME"],
            errors="coerce",
        )

        # Normalize BTS 2400 to 0000 for clock-time comparison.
        if pd.notna(bts_arrival) and bts_arrival == 2400:
            bts_arrival = 0

        # Try both interpretations:
        # True  -> daylight-saving interpretation
        # False -> standard-time interpretation
        for is_dst in [True, False]:

            local_departure = departure_naive.tz_localize(
                timezone_map[origin],
                ambiguous=is_dst,
                nonexistent="NaT",
            )

            if pd.isna(local_departure):
                departure_utc = pd.NaT
                arrival_local = pd.NaT
                calculated_arrival = pd.NA
                matches_bts = False

            else:
                departure_utc = local_departure.tz_convert("UTC")

                arrival_utc = (
                    departure_utc
                    + pd.Timedelta(minutes=elapsed_minutes)
                )

                arrival_local = arrival_utc.tz_convert(
                    timezone_map[destination]
                )

                calculated_arrival = (
                    arrival_local.hour * 100
                    + arrival_local.minute
                )

                matches_bts = (
                    pd.notna(bts_arrival)
                    and calculated_arrival == bts_arrival
                )

            candidate_results.append({
                "FL_DATE": row["FL_DATE"],
                "AIRLINE": row["OP_UNIQUE_CARRIER"],
                "FLIGHT_NUMBER": row["OP_CARRIER_FL_NUM"],
                "ORIGIN": origin,
                "DEST": destination,
                "ASSUMPTION": (
                    "DST / first occurrence"
                    if is_dst
                    else "standard / second occurrence"
                ),
                "DEPARTURE_LOCAL": local_departure,
                "DEPARTURE_UTC": departure_utc,
                "CALCULATED_ARRIVAL_LOCAL": arrival_local,
                "BTS_ARRIVAL_HHMM": bts_arrival,
                "CALCULATED_ARRIVAL_HHMM": calculated_arrival,
                "MATCHES_BTS": bool(matches_bts),
            })

    candidates = pd.DataFrame(candidate_results)

    print("========== DST CANDIDATE RESULTS ==========")

    for _, candidate in candidates.iterrows():

        print(
            f"\n{candidate['FL_DATE']} | "
            f"{candidate['AIRLINE']} "
            f"{candidate['FLIGHT_NUMBER']} | "
            f"{candidate['ORIGIN']} → "
            f"{candidate['DEST']}"
        )

        print(
            f"Assumption: "
            f"{candidate['ASSUMPTION']}"
        )
        print(
            f"Departure local: "
            f"{candidate['DEPARTURE_LOCAL']}"
        )
        print(
            f"Departure UTC: "
            f"{candidate['DEPARTURE_UTC']}"
        )
        print(
            f"Calculated arrival local: "
            f"{candidate['CALCULATED_ARRIVAL_LOCAL']}"
        )
        print(
            f"BTS arrival HHMM: "
            f"{candidate['BTS_ARRIVAL_HHMM']}"
        )
        print(
            f"Calculated arrival HHMM: "
            f"{candidate['CALCULATED_ARRIVAL_HHMM']}"
        )
        print(
            f"Matches BTS: "
            f"{candidate['MATCHES_BTS']}"
        )
# %%

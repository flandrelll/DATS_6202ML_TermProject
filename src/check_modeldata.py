#%%

from pathlib import Path
from collections import Counter

import pandas as pd


# ============================================================
# 1. File location
# ============================================================

PROJECT_ROOT = Path(
    r"C:\Users\sakuy\Documents\GitHub\DATS_6202ML_TermProject"
)

DATA_FILE = (
    PROJECT_ROOT
    / "data"
    / "processed_data"
    / "bts_weather_2024_2025_clean_exploratory.csv.gz"
)

if not DATA_FILE.exists():
    raise FileNotFoundError(
        f"Data file not found:\n{DATA_FILE}"
    )


# ============================================================
# 2. Candidate flight features
# ============================================================

# These are scheduled flight details that could be available
# before departure. Flight number is retained for identification
# but is not included as a baseline predictor for now.

baseline_features = [
    "OP_UNIQUE_CARRIER",
    "ORIGIN",
    "DEST",
    "CRS_DEP_TIME",
    "CRS_ARR_TIME",
    "CRS_ELAPSED_TIME",
    "DISTANCE",
]

# These columns are used for splitting and defining targets,
# NOT as baseline input features.
target_and_split_columns = [
    "FL_DATE",
    "CANCELLED",
    "DIVERTED",
    "ARR_DELAY",
]

required_columns = (
    baseline_features
    + target_and_split_columns
)

available_columns = pd.read_csv(
    DATA_FILE,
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

print("========== BASELINE FEATURES ==========")

for feature in baseline_features:
    print(feature)

print("\n========== TARGET / SPLIT COLUMNS ==========")

for column in target_and_split_columns:
    print(column)


# ============================================================
# 3. Count candidate rows by chronological split
# ============================================================

counts = Counter()

for chunk_number, chunk in enumerate(
    pd.read_csv(
        DATA_FILE,
        usecols=required_columns,
        chunksize=100_000,
        low_memory=False,
    ),
    start=1,
):

    print(f"Checking chunk {chunk_number}...")

    flight_date = pd.to_datetime(
        chunk["FL_DATE"],
        errors="coerce",
    )

    cancelled = pd.to_numeric(
        chunk["CANCELLED"],
        errors="coerce",
    )

    diverted = pd.to_numeric(
        chunk["DIVERTED"],
        errors="coerce",
    )

    arrival_delay = pd.to_numeric(
        chunk["ARR_DELAY"],
        errors="coerce",
    )

    # Define the three chronological splits.
    split_masks = {
        "train": (
            flight_date.ge("2024-01-01")
            & flight_date.lt("2025-07-01")
        ),
        "validation": (
            flight_date.ge("2025-07-01")
            & flight_date.lt("2025-10-01")
        ),
        "test": (
            flight_date.ge("2025-10-01")
            & flight_date.lt("2026-01-01")
        ),
    }

    # Task eligibility.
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

    counts["all_rows"] += len(chunk)
    counts["invalid_dates"] += int(flight_date.isna().sum())

    assigned_to_split = pd.Series(
        False,
        index=chunk.index,
    )

    for split_name, split_mask in split_masks.items():

        assigned_to_split |= split_mask

        counts[f"{split_name}_all"] += int(
            split_mask.sum()
        )

        counts[f"{split_name}_cancel"] += int(
            (split_mask & cancel_eligible).sum()
        )

        counts[f"{split_name}_cancelled"] += int(
            (split_mask & cancel_eligible & cancelled.eq(1)).sum()
        )

        counts[f"{split_name}_delay_class"] += int(
            (split_mask & delay_eligible).sum()
        )

        counts[f"{split_name}_delayed_15"] += int(
            (
                split_mask
                & delay_eligible
                & arrival_delay.ge(15)
            ).sum()
        )

        counts[f"{split_name}_delay_reg"] += int(
            (split_mask & regression_eligible).sum()
        )

    counts["outside_splits"] += int(
        (~assigned_to_split).sum()
    )


# ============================================================
# 4. Display results
# ============================================================

rows = []

for split_name in ["train", "validation", "test"]:

    cancel_count = counts[f"{split_name}_cancel"]
    delay_count = counts[f"{split_name}_delay_class"]

    rows.append({
        "split": split_name,
        "all_flights": counts[f"{split_name}_all"],
        "cancel_candidates": cancel_count,
        "cancelled": counts[f"{split_name}_cancelled"],
        "cancel_rate": (
            counts[f"{split_name}_cancelled"] / cancel_count
            if cancel_count
            else None
        ),
        "delay_class_candidates": delay_count,
        "delayed_15_or_more": counts[f"{split_name}_delayed_15"],
        "delay_rate": (
            counts[f"{split_name}_delayed_15"] / delay_count
            if delay_count
            else None
        ),
        "regression_candidates": counts[f"{split_name}_delay_reg"],
    })

split_summary = pd.DataFrame(rows)

print("\n========== TIME SPLIT SUMMARY ==========")
print(split_summary.to_string(index=False))

print("\n========== DATA CHECK ==========")
print(f"Total rows: {counts['all_rows']:,}")
print(f"Invalid dates: {counts['invalid_dates']:,}")
print(f"Rows outside the three splits: {counts['outside_splits']:,}")
# %%
#%%

import numpy as np
import pandas as pd


# ============================================================
# Step 2: Calculate simple training-set baselines
# ============================================================

# These counts were calculated in the previous cell.
# Run that cell first if the kernel was restarted.

train_cancel_probability = (
    counts["train_cancelled"]
    / counts["train_cancel"]
)

train_delay_probability = (
    counts["train_delayed_15"]
    / counts["train_delay_class"]
)

print("========== TRAINING CLASSIFICATION BASELINES ==========")
print(
    "Cancellation probability:",
    f"{train_cancel_probability:.4f}",
)
print(
    "Delay probability (>=15 min):",
    f"{train_delay_probability:.4f}",
)


# ============================================================
# Collect conditional regression targets by time split
# ============================================================

regression_delays = {
    "train": [],
    "validation": [],
    "test": [],
}

regression_columns = [
    "FL_DATE",
    "CANCELLED",
    "DIVERTED",
    "ARR_DELAY",
]

for chunk in pd.read_csv(
    DATA_FILE,
    usecols=regression_columns,
    chunksize=100_000,
    low_memory=False,
):

    dates = pd.to_datetime(
        chunk["FL_DATE"],
        errors="coerce",
    )

    cancelled = pd.to_numeric(
        chunk["CANCELLED"],
        errors="coerce",
    )

    diverted = pd.to_numeric(
        chunk["DIVERTED"],
        errors="coerce",
    )

    arrival_delay = pd.to_numeric(
        chunk["ARR_DELAY"],
        errors="coerce",
    )

    regression_eligible = (
        cancelled.eq(0)
        & diverted.eq(0)
        & arrival_delay.ge(15)
    )

    split_masks = {
        "train": (
            dates.ge("2024-01-01")
            & dates.lt("2025-07-01")
        ),
        "validation": (
            dates.ge("2025-07-01")
            & dates.lt("2025-10-01")
        ),
        "test": (
            dates.ge("2025-10-01")
            & dates.lt("2026-01-01")
        ),
    }

    for split_name, split_mask in split_masks.items():

        values = arrival_delay.loc[
            regression_eligible & split_mask
        ].to_numpy(dtype=float)

        if len(values) > 0:
            regression_delays[split_name].append(values)


# Combine the chunks for each split.
for split_name, parts in regression_delays.items():

    if not parts:
        raise ValueError(
            f"No regression records found for {split_name}."
        )

    regression_delays[split_name] = np.concatenate(parts)


# Calculate baseline predictions using TRAINING data only.
train_delays = regression_delays["train"]

baseline_mean = np.mean(train_delays)
baseline_median = np.median(train_delays)

print("\n========== TRAINING REGRESSION BASELINES ==========")
print(f"Training delay mean:   {baseline_mean:.2f} minutes")
print(f"Training delay median: {baseline_median:.2f} minutes")


# ============================================================
# Evaluate regression baselines
# ============================================================

results = []

for split_name in ["validation", "test"]:

    actual = regression_delays[split_name]

    for baseline_name, prediction in [
        ("training_mean", baseline_mean),
        ("training_median", baseline_median),
    ]:

        errors = actual - prediction

        mae = np.mean(np.abs(errors))
        rmse = np.sqrt(np.mean(errors ** 2))

        results.append({
            "split": split_name,
            "baseline": baseline_name,
            "records": len(actual),
            "prediction_minutes": prediction,
            "MAE_minutes": mae,
            "RMSE_minutes": rmse,
        })

baseline_results = pd.DataFrame(results)

print("\n========== REGRESSION BASELINE RESULTS ==========")
print(
    baseline_results.to_string(
        index=False,
        float_format=lambda value: f"{value:.2f}",
    )
)
# %%

#%%

from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


# ============================================================
# 1. File and feature settings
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
    raise FileNotFoundError(f"Data file not found: {DATA_FILE}")

columns_to_load = [
    "FL_DATE",
    "OP_UNIQUE_CARRIER",
    "ORIGIN",
    "DEST",
    "CRS_DEP_TIME",
    "CRS_ARR_TIME",
    "CRS_ELAPSED_TIME",
    "DISTANCE",
    "CANCELLED",
    "DIVERTED",
    "ARR_DELAY",
]

categorical_features = [
    "OP_UNIQUE_CARRIER",
    "ORIGIN",
    "DEST",
]

numeric_features = [
    "departure_minutes",
    "arrival_minutes",
    "CRS_ELAPSED_TIME",
    "DISTANCE",
    "month",
    "day_of_week",
]

feature_columns = categorical_features + numeric_features

# Reproducible random sample from the training period.
TRAIN_SAMPLE_FRACTION = 0.20
RANDOM_SEED = 42

rng = np.random.default_rng(RANDOM_SEED)

train_parts = []
validation_parts = []


# ============================================================
# 2. Read eligible records in chunks
# ============================================================

for chunk_number, chunk in enumerate(
    pd.read_csv(
        DATA_FILE,
        usecols=columns_to_load,
        chunksize=100_000,
        low_memory=False,
    ),
    start=1,
):

    print(f"Reading chunk {chunk_number}...")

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

    delay = pd.to_numeric(
        chunk["ARR_DELAY"],
        errors="coerce",
    )

    # Regression target:
    # completed flight with arrival delay >= 15 minutes.
    eligible = (
        cancelled.eq(0)
        & diverted.eq(0)
        & delay.ge(15)
        & dates.notna()
    )

    train_period = (
        dates.ge("2024-01-01")
        & dates.lt("2025-07-01")
    )

    validation_period = (
        dates.ge("2025-07-01")
        & dates.lt("2025-10-01")
    )

    # Independent random sampling of eligible training rows.
    random_keep = (
        rng.random(len(chunk))
        < TRAIN_SAMPLE_FRACTION
    )

    train_mask = eligible & train_period & random_keep
    validation_mask = eligible & validation_period

    if train_mask.any():
        train_parts.append(
            chunk.loc[train_mask].copy()
        )

    if validation_mask.any():
        validation_parts.append(
            chunk.loc[validation_mask].copy()
        )


if not train_parts:
    raise ValueError("No training records were selected.")

if not validation_parts:
    raise ValueError("No validation records were found.")

train_df = pd.concat(train_parts, ignore_index=True)
validation_df = pd.concat(
    validation_parts,
    ignore_index=True,
)

print("\n========== SELECTED RECORDS ==========")
print(f"Training sample: {len(train_df):,}")
print(f"Validation set:  {len(validation_df):,}")


# ============================================================
# 3. Build features
# ============================================================

def hhmm_to_minutes(series):
    """
    Convert BTS HHMM to minutes after midnight.

    Example:
        0930 -> 570
        1435 -> 875
        2400 -> 0
    """

    value = pd.to_numeric(series, errors="coerce")

    valid = (
        value.notna()
        & value.eq(value // 1)
        & (
            (
                value.ge(0)
                & value.lt(2400)
                & value.mod(100).lt(60)
            )
            | value.eq(2400)
        )
    )

    minutes = (
        (value // 100) * 60
        + (value % 100)
    )

    # Treat 2400 as midnight for the time-of-day feature.
    minutes = minutes.where(value.ne(2400), 0)

    return minutes.where(valid)


def build_baseline_features(df):
    """
    Construct model inputs from scheduled flight information.
    """

    result = df.copy()

    dates = pd.to_datetime(
        result["FL_DATE"],
        errors="coerce",
    )

    result["month"] = dates.dt.month
    result["day_of_week"] = dates.dt.day_of_week

    result["departure_minutes"] = hhmm_to_minutes(
        result["CRS_DEP_TIME"]
    )

    result["arrival_minutes"] = hhmm_to_minutes(
        result["CRS_ARR_TIME"]
    )

    for column in ["CRS_ELAPSED_TIME", "DISTANCE"]:
        result[column] = pd.to_numeric(
            result[column],
            errors="coerce",
        )

    return result[feature_columns]


X_train = build_baseline_features(train_df)
y_train = pd.to_numeric(
    train_df["ARR_DELAY"],
    errors="coerce",
)

X_validation = build_baseline_features(validation_df)
y_validation = pd.to_numeric(
    validation_df["ARR_DELAY"],
    errors="coerce",
)

print("\n========== FEATURES ==========")
print("Categorical:", categorical_features)
print("Numeric:", numeric_features)


# ============================================================
# 4. Create preprocessing + regression pipeline
# ============================================================

categorical_pipeline = Pipeline([
    (
        "imputer",
        SimpleImputer(strategy="most_frequent"),
    ),
    (
        "onehot",
        OneHotEncoder(handle_unknown="ignore"),
    ),
])

numeric_pipeline = Pipeline([
    (
        "imputer",
        SimpleImputer(strategy="median"),
    ),
    (
        "scaler",
        StandardScaler(),
    ),
])

preprocessor = ColumnTransformer([
    (
        "categorical",
        categorical_pipeline,
        categorical_features,
    ),
    (
        "numeric",
        numeric_pipeline,
        numeric_features,
    ),
])

model = Pipeline([
    ("preprocess", preprocessor),
    ("regressor", Ridge(alpha=1.0, solver="lsqr")),
])


# ============================================================
# 5. Train
# ============================================================

print("\nTraining Ridge regression...")

model.fit(X_train, y_train)

print("Training complete.")


# ============================================================
# 6. Evaluate on validation data
# ============================================================

raw_predictions = model.predict(X_validation)

# Our regression task is conditional on delay >=15 minutes.
# Record predictions below 15 before applying the lower bound.
below_15 = (raw_predictions < 15).sum()

predictions = np.maximum(raw_predictions, 15)

actual = y_validation.to_numpy(dtype=float)


def calculate_metrics(actual_values, predicted_values):
    errors = actual_values - predicted_values

    mae = np.mean(np.abs(errors))
    rmse = np.sqrt(np.mean(errors ** 2))

    return mae, rmse


model_mae, model_rmse = calculate_metrics(
    actual,
    predictions,
)

# Compare on the SAME validation rows.
# These fixed predictions come only from the sampled training set.
sample_mean = y_train.mean()
sample_median = y_train.median()

mean_mae, mean_rmse = calculate_metrics(
    actual,
    np.full(len(actual), sample_mean),
)

median_mae, median_rmse = calculate_metrics(
    actual,
    np.full(len(actual), sample_median),
)

comparison = pd.DataFrame([
    {
        "model": "Training sample mean",
        "MAE_minutes": mean_mae,
        "RMSE_minutes": mean_rmse,
    },
    {
        "model": "Training sample median",
        "MAE_minutes": median_mae,
        "RMSE_minutes": median_rmse,
    },
    {
        "model": "Ridge regression",
        "MAE_minutes": model_mae,
        "RMSE_minutes": model_rmse,
    },
])

print("\n========== VALIDATION RESULTS ==========")

print(
    comparison.to_string(
        index=False,
        float_format=lambda value: f"{value:.2f}",
    )
)

print(
    "\nRidge predictions below 15 before adjustment:",
    f"{below_15:,} / {len(raw_predictions):,}",
)

print(
    "\nNote: Ridge predictions below 15 minutes "
    "were adjusted to 15 minutes."
)
# %%
#%%

from sklearn.base import clone


# ============================================================
# 7. Train Ridge regression on log-transformed delay
# ============================================================

# Create a separate copy of the previous pipeline.
# This keeps the original Ridge model unchanged.
log_model = clone(model)

print("Training log-transformed Ridge regression...")

# log1p(x) = log(1 + x)
y_train_log = np.log1p(
    y_train.to_numpy(dtype=float)
)

log_model.fit(
    X_train,
    y_train_log,
)

print("Training complete.")


# ============================================================
# 8. Convert predictions back to minutes
# ============================================================

predicted_log = log_model.predict(
    X_validation
)

# Reverse log1p transformation:
# expm1(x) = exp(x) - 1
log_predictions_raw = np.expm1(predicted_log)

below_15_log = (
    log_predictions_raw < 15
).sum()

log_predictions = np.maximum(
    log_predictions_raw,
    15,
)

log_mae, log_rmse = calculate_metrics(
    actual,
    log_predictions,
)


# ============================================================
# 9. Compare all models on the same validation records
# ============================================================

updated_comparison = pd.concat(
    [
        comparison,
        pd.DataFrame([
            {
                "model": "Ridge regression + log target",
                "MAE_minutes": log_mae,
                "RMSE_minutes": log_rmse,
            }
        ]),
    ],
    ignore_index=True,
)

print("\n========== UPDATED VALIDATION RESULTS ==========")

print(
    updated_comparison.to_string(
        index=False,
        float_format=lambda value: f"{value:.2f}",
    )
)

print(
    "\nLog-model predictions below 15 before adjustment:",
    f"{below_15_log:,} / {len(log_predictions_raw):,}",
)

#%%

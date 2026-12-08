#%%

from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.compose import (
    ColumnTransformer,
    TransformedTargetRegressor,
)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    OneHotEncoder,
    StandardScaler,
)
from sklearn.tree import DecisionTreeRegressor


# ============================================================
# 1. Load the combined sample
# ============================================================

PROJECT_ROOT = Path(
    r"C:\Users\sakuy\Documents\GitHub\DATS_6202ML_TermProject"
)

DATA_FILE = (
    PROJECT_ROOT
    / "data"
    / "processed_data"
    / "bts_weather_Maurice_combined_sample.csv.gz"
)

if not DATA_FILE.exists():
    raise FileNotFoundError(
        f"Cannot find the combined sample:\n{DATA_FILE}"
    )

df = pd.read_csv(
    DATA_FILE,
    low_memory=False,
)

print("========== DATA LOADED ==========")
print(f"All flights: {len(df):,}")


# ============================================================
# 2. Set the chronological split using ALL flights
# ============================================================

df["FL_DATE"] = pd.to_datetime(
    df["FL_DATE"],
    errors="coerce",
)

invalid_dates = df["FL_DATE"].isna().sum()

if invalid_dates > 0:
    raise ValueError(
        f"Found {invalid_dates} flights with invalid dates."
    )

# The cutoff is based on all flights, before selecting the
# regression-eligible records. Flights on the same date stay
# in the same split.
sorted_dates = df["FL_DATE"].sort_values().reset_index(drop=True)

cutoff_date = sorted_dates.iloc[
    int(len(sorted_dates) * 0.80)
]

print("\n========== CHRONOLOGICAL SPLIT ==========")
print(f"Cutoff date: {cutoff_date.date()}")
print("Training:   before cutoff")
print("Validation: cutoff date and later")


# ============================================================
# 3. Select regression-eligible flights
# ============================================================

for column in [
    "CANCELLED",
    "DIVERTED",
    "ARR_DELAY",
    "CRS_DEP_TIME",
    "CRS_ARR_TIME",
    "CRS_ELAPSED_TIME",
    "DISTANCE",
]:
    df[column] = pd.to_numeric(
        df[column],
        errors="coerce",
    )

eligible = (
    df["CANCELLED"].eq(0)
    & df["DIVERTED"].eq(0)
    & df["ARR_DELAY"].ge(15)
)

regression_df = df.loc[eligible].copy()

train_df = regression_df.loc[
    regression_df["FL_DATE"] < cutoff_date
].copy()

validation_df = regression_df.loc[
    regression_df["FL_DATE"] >= cutoff_date
].copy()

if train_df.empty or validation_df.empty:
    raise ValueError(
        "The training or validation regression set is empty."
    )

print("\n========== REGRESSION SAMPLE ==========")
print(f"Eligible flights: {len(regression_df):,}")
print(f"Training flights: {len(train_df):,}")
print(f"Validation flights: {len(validation_df):,}")

print(
    f"Training dates: "
    f"{train_df['FL_DATE'].min().date()} to "
    f"{train_df['FL_DATE'].max().date()}"
)

print(
    f"Validation dates: "
    f"{validation_df['FL_DATE'].min().date()} to "
    f"{validation_df['FL_DATE'].max().date()}"
)


# ============================================================
# 4. Build features from scheduled flight information
# ============================================================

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


def hhmm_to_minutes(series):
    """
    Convert BTS HHMM time into minutes after midnight.

    Examples:
        930  -> 570
        1435 -> 875
        2400 -> 0
    """

    values = pd.to_numeric(
        series,
        errors="coerce",
    )

    valid = (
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

    minutes = (
        (values // 100) * 60
        + values.mod(100)
    )

    minutes = minutes.where(
        values.ne(2400),
        0,
    )

    return minutes.where(valid)


def build_features(data):

    result = data.copy()

    result["departure_minutes"] = hhmm_to_minutes(
        result["CRS_DEP_TIME"]
    )

    result["arrival_minutes"] = hhmm_to_minutes(
        result["CRS_ARR_TIME"]
    )

    result["month"] = result["FL_DATE"].dt.month
    result["day_of_week"] = (
        result["FL_DATE"].dt.day_of_week
    )

    return result[feature_columns]


X_train = build_features(train_df)
y_train = train_df["ARR_DELAY"]

X_validation = build_features(validation_df)
y_validation = validation_df["ARR_DELAY"]


# ============================================================
# 5. Preprocessing and models
# ============================================================

def make_preprocessor():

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

    return ColumnTransformer([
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


ridge_log_model = Pipeline([
    ("preprocess", make_preprocessor()),
    (
        "regression",
        TransformedTargetRegressor(
            regressor=Ridge(
                alpha=1.0,
                solver="lsqr",
            ),
            func=np.log1p,
            inverse_func=np.expm1,
        ),
    ),
])

tree_model = Pipeline([
    ("preprocess", make_preprocessor()),
    (
        "regression",
        DecisionTreeRegressor(
            max_depth=8,
            min_samples_leaf=50,
            random_state=42,
        ),
    ),
])


# ============================================================
# 6. Train and compare on validation data
# ============================================================

def evaluate_predictions(actual, predicted):

    return {
        "MAE_minutes": mean_absolute_error(
            actual,
            predicted,
        ),
        "RMSE_minutes": np.sqrt(
            mean_squared_error(actual, predicted)
        ),
    }


results = []

# Median baseline: uses the training-set median.
median_prediction = float(y_train.median())

baseline_predictions = np.full(
    len(y_validation),
    median_prediction,
)

results.append({
    "model": "Training median baseline",
    **evaluate_predictions(
        y_validation,
        baseline_predictions,
    ),
})

print("\nTraining log-target Ridge...")
ridge_log_model.fit(X_train, y_train)

ridge_raw = ridge_log_model.predict(X_validation)
ridge_predictions = np.maximum(ridge_raw, 15)

results.append({
    "model": "Ridge + log target",
    **evaluate_predictions(
        y_validation,
        ridge_predictions,
    ),
})

print("Training decision tree...")
tree_model.fit(X_train, y_train)

tree_raw = tree_model.predict(X_validation)
tree_predictions = np.maximum(tree_raw, 15)

results.append({
    "model": "Decision tree",
    **evaluate_predictions(
        y_validation,
        tree_predictions,
    ),
})

results_df = pd.DataFrame(results)

print("\n========== VALIDATION RESULTS ==========")
print(f"Training median: {median_prediction:.2f} minutes")

print(
    results_df.to_string(
        index=False,
        float_format=lambda value: f"{value:.2f}",
    )
)

print(
    "\nRidge predictions below 15 before adjustment:",
    int((ridge_raw < 15).sum()),
)

print(
    "Tree predictions below 15 before adjustment:",
    int((tree_raw < 15).sum()),
)

print(
    "\nThis is an exploratory comparison. "
    "The validation split is not yet aligned "
    "with Maurice's classification split."
)

#%%
#%%

from sklearn.base import clone


# ============================================================
# 7. Create an inner chronological split
# ============================================================

# Keep flights on the same date in the same partition.
sorted_train_dates = (
    train_df["FL_DATE"]
    .sort_values()
    .reset_index(drop=True)
)

inner_cutoff = sorted_train_dates.iloc[
    int(len(sorted_train_dates) * 0.80)
]

inner_train_mask = (
    train_df["FL_DATE"] < inner_cutoff
)

inner_validation_mask = (
    train_df["FL_DATE"] >= inner_cutoff
)

X_inner_train = X_train.loc[inner_train_mask]
y_inner_train = y_train.loc[inner_train_mask]

X_inner_validation = X_train.loc[inner_validation_mask]
y_inner_validation = y_train.loc[inner_validation_mask]

if X_inner_train.empty or X_inner_validation.empty:
    raise ValueError(
        "The inner training or validation set is empty."
    )

print("========== INNER TIME SPLIT ==========")
print(f"Inner cutoff: {inner_cutoff.date()}")
print(f"Inner training rows: {len(X_inner_train):,}")
print(
    f"Inner validation rows: "
    f"{len(X_inner_validation):,}"
)


# ============================================================
# 8. Try different tree settings
# ============================================================

depth_options = [4, 8, 12]
leaf_options = [25, 50, 100]

tuning_results = []

for depth in depth_options:

    for min_leaf in leaf_options:

        print(
            f"Training tree: "
            f"max_depth={depth}, "
            f"min_samples_leaf={min_leaf}"
        )

        candidate = Pipeline([
            ("preprocess", make_preprocessor()),
            (
                "regression",
                DecisionTreeRegressor(
                    max_depth=depth,
                    min_samples_leaf=min_leaf,
                    random_state=42,
                ),
            ),
        ])

        candidate.fit(
            X_inner_train,
            y_inner_train,
        )

        inner_predictions = candidate.predict(
            X_inner_validation
        )

        # Keep predictions consistent with our conditional target.
        inner_predictions = np.maximum(
            inner_predictions,
            15,
        )

        metrics = evaluate_predictions(
            y_inner_validation,
            inner_predictions,
        )

        tuning_results.append({
            "max_depth": depth,
            "min_samples_leaf": min_leaf,
            **metrics,
        })


tuning_df = (
    pd.DataFrame(tuning_results)
    .sort_values("MAE_minutes")
    .reset_index(drop=True)
)

print("\n========== INNER VALIDATION RESULTS ==========")

print(
    tuning_df.to_string(
        index=False,
        float_format=lambda value: f"{value:.2f}",
    )
)


# ============================================================
# 9. Retrain the best setting on the full original training set
# ============================================================

best_depth = int(
    tuning_df.loc[0, "max_depth"]
)

best_min_leaf = int(
    tuning_df.loc[0, "min_samples_leaf"]
)

print(
    "\nBest settings by inner validation MAE:"
)
print(f"max_depth: {best_depth}")
print(f"min_samples_leaf: {best_min_leaf}")

best_tree = Pipeline([
    ("preprocess", make_preprocessor()),
    (
        "regression",
        DecisionTreeRegressor(
            max_depth=best_depth,
            min_samples_leaf=best_min_leaf,
            random_state=42,
        ),
    ),
])

best_tree.fit(
    X_train,
    y_train,
)


# ============================================================
# 10. Evaluate once on the original validation set
# ============================================================

best_tree_raw = best_tree.predict(
    X_validation
)

best_tree_predictions = np.maximum(
    best_tree_raw,
    15,
)

best_tree_metrics = evaluate_predictions(
    y_validation,
    best_tree_predictions,
)

comparison_after_tuning = pd.DataFrame([
    {
        "model": "Training median baseline",
        **evaluate_predictions(
            y_validation,
            baseline_predictions,
        ),
    },
    {
        "model": "Original decision tree",
        **evaluate_predictions(
            y_validation,
            tree_predictions,
        ),
    },
    {
        "model": "Tuned decision tree",
        **best_tree_metrics,
    },
])

print("\n========== ORIGINAL VALIDATION SET ==========")

print(
    comparison_after_tuning.to_string(
        index=False,
        float_format=lambda value: f"{value:.2f}",
    )
)

print(
    "\nTuned predictions below 15 before adjustment:",
    int((best_tree_raw < 15).sum()),
)
# %%

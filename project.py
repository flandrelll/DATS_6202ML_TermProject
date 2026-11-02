#%%
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor


#%%
# 1. Read data
df = pd.read_csv(
    "T_ONTIME_REPORTING(1).csv",
    low_memory=False
)

# Convert flight date to datetime
df["FL_DATE"] = pd.to_datetime(
    df["FL_DATE"],
    errors="coerce"
)

# Create departure-hour feature from BTS HHMM format
df["DEP_HOUR"] = df["CRS_DEP_TIME"] // 100


#%%
# 2. Filter flights

# Keep flights departing from DCA or IAD
df = df[df["ORIGIN"].isin(["DCA", "IAD"])].copy()

# Keep flights with an observed arrival outcome
df = df[
    (df["CANCELLED"] == 0)
    & (df["DIVERTED"] == 0)
    & df["FL_DATE"].notna()
    & df["ARR_DELAY"].notna()
    & df["ARR_DEL15"].isin([0, 1])
].copy()


#%%
# 3. Select features

categorical_features = [
    "OP_UNIQUE_CARRIER",
    "ORIGIN",
    "DEST",
]

numeric_features = [
    "DAY_OF_WEEK",
    "DEP_HOUR",
    "CRS_ELAPSED_TIME",
    "DISTANCE",
]

features = categorical_features + numeric_features

# Remove rows with missing model inputs for this first experiment
df = df.dropna(subset=features).copy()


#%%
# 4. Split by date

# Train: January 1–24, 2024
# Test: January 25–31, 2024
train_df = df[df["FL_DATE"] < "2024-01-25"].copy()
test_df = df[df["FL_DATE"] >= "2024-01-25"].copy()

print("Train flights:", len(train_df))
print("Test flights:", len(test_df))


#%%
# 5. Classification: probability of delay >= 15 minutes

classification_preprocessor = ColumnTransformer(
    transformers=[
        (
            "categorical",
            OneHotEncoder(handle_unknown="ignore"),
            categorical_features
        ),
        (
            "numeric",
            "passthrough",
            numeric_features
        )
    ]
)

classification_model = Pipeline(
    steps=[
        ("preprocessor", classification_preprocessor),
        (
            "tree",
            DecisionTreeClassifier(
                max_depth=5,
                min_samples_leaf=100,
                random_state=42
            )
        )
    ]
)

classification_model.fit(
    train_df[features],
    train_df["ARR_DEL15"].astype(int)
)

delay_probability = classification_model.predict_proba(
    test_df[features]
)[:, 1]


#%%
# 6. Conditional regression: minutes IF delay >= 15 minutes

regression_train = train_df[
    train_df["ARR_DELAY"] >= 15
].copy()

regression_preprocessor = ColumnTransformer(
    transformers=[
        (
            "categorical",
            OneHotEncoder(handle_unknown="ignore"),
            categorical_features
        ),
        (
            "numeric",
            "passthrough",
            numeric_features
        )
    ]
)

regression_model = Pipeline(
    steps=[
        ("preprocessor", regression_preprocessor),
        (
            "tree",
            DecisionTreeRegressor(
                max_depth=5,
                min_samples_leaf=100,
                random_state=42
            )
        )
    ]
)

regression_model.fit(
    regression_train[features],
    regression_train["ARR_DELAY"]
)

predicted_minutes = regression_model.predict(
    test_df[features]
)


#%%
# 7. Combine predictions with actual outcomes

results = test_df[
    [
        "FL_DATE",
        "OP_UNIQUE_CARRIER",
        "OP_CARRIER_FL_NUM",
        "ORIGIN",
        "DEST",
        "ARR_DELAY"
    ]
].copy()

results["PRED_DELAY_PROB_PCT"] = (
    delay_probability * 100
).round(1)

results["PRED_MIN_IF_DELAYED"] = predicted_minutes.round(1)


def actual_result(minutes):
    if minutes < 0:
        return f"{abs(minutes):.0f} min early"
    elif minutes == 0:
        return "On time"
    else:
        return f"{minutes:.0f} min late"


results["ACTUAL_RESULT"] = results["ARR_DELAY"].apply(
    actual_result
)


#%%
# 8. Display five example flights

# Sort by predicted probability
results_sorted = results.sort_values(
    "PRED_DELAY_PROB_PCT"
)

n = len(results_sorted)

# Select examples across the range of predicted probabilities
positions = [
    0,
    n // 4,
    n // 2,
    3 * n // 4,
    n - 1
]

cases = results_sorted.iloc[positions].copy()

cases.insert(
    0,
    "CASE",
    [
        "Lowest probability",
        "Lower probability",
        "Middle probability",
        "Higher probability",
        "Highest probability"
    ]
)

display_columns = [
    "CASE",
    "FL_DATE",
    "OP_UNIQUE_CARRIER",
    "OP_CARRIER_FL_NUM",
    "ORIGIN",
    "DEST",
    "PRED_DELAY_PROB_PCT",
    "PRED_MIN_IF_DELAYED",
    "ACTUAL_RESULT"
]

print("\n===== FIVE EXAMPLE FLIGHTS =====")
print(cases[display_columns].to_string(index=False))


#%%
# 9. Display examples that were actually delayed >= 15 minutes

actually_delayed = results[
    results["ARR_DELAY"] >= 15
].copy()

examples = actually_delayed.sample(
    n=min(10, len(actually_delayed)),
    random_state=42
)

print("\n===== TEN ACTUALLY DELAYED FLIGHTS =====")
print(
    examples[
        [
            "FL_DATE",
            "OP_UNIQUE_CARRIER",
            "OP_CARRIER_FL_NUM",
            "ORIGIN",
            "DEST",
            "PRED_DELAY_PROB_PCT",
            "PRED_MIN_IF_DELAYED",
            "ARR_DELAY"
        ]
    ].to_string(index=False)
)
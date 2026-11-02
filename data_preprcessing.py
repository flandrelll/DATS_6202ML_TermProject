#%%
import pandas as pd

# ============================================================
# 1. Load raw data
# ============================================================

# Change this path to the location of your downloaded BTS file
file_path = "T_ONTIME_REPORTING(1).csv"

raw_df = pd.read_csv(file_path, low_memory=False)

print("\n========== RAW DATA ==========")
print("Shape:", raw_df.shape)
print("\nColumn names:")
print(raw_df.columns.tolist())

print("\nFirst five rows:")
print(raw_df.head())

print("\nData types:")
print(raw_df.dtypes)


#%%
# ============================================================
# 2. Check required columns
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
    "ARR_DELAY",
    "ARR_DEL15",
    "CANCELLED",
    "DIVERTED",
]

missing_columns = [
    col for col in required_columns
    if col not in raw_df.columns
]

if missing_columns:
    raise ValueError(
        f"The following required columns are missing: {missing_columns}"
    )

print("\nAll required columns are available.")


#%%
# ============================================================
# 3. Check missing values and duplicates
# ============================================================

print("\n========== MISSING VALUES ==========")
print(
    raw_df.isna()
    .sum()
    .sort_values(ascending=False)
)

print("\n========== DUPLICATES ==========")

# This checks whether all columns in two rows are identical.
# It does not necessarily identify every duplicate flight.
exact_duplicates = raw_df.duplicated().sum()

print("Exact duplicate rows:", exact_duplicates)


#%%
# ============================================================
# 4. Create a working copy and format the date
# ============================================================

# Keep the original data unchanged
df = raw_df.copy()

# Convert the flight date into datetime format.
# Invalid dates will become NaT so we can inspect them.
df["FL_DATE"] = pd.to_datetime(
    df["FL_DATE"],
    errors="coerce"
)

print("\n========== DATE CHECK ==========")
print("Invalid or missing flight dates:", df["FL_DATE"].isna().sum())
print("First date:", df["FL_DATE"].min())
print("Last date:", df["FL_DATE"].max())

# Extract date features from FL_DATE
df["YEAR"] = df["FL_DATE"].dt.year
df["MONTH"] = df["FL_DATE"].dt.month

# Monday = 0, Sunday = 6
df["WEEKDAY"] = df["FL_DATE"].dt.dayofweek


#%%
# ============================================================
# 5. Filter departure airports
# ============================================================

# Preliminary list only.
# Update this list after the team confirms the final airports.

selected_airports = [
    # West Coast
    "SEA", "SFO", "LAX", "SAN", "PDX",

    # Mountain / Southwest
    "DEN", "PHX", "LAS", "SLC", "ABQ",

    # Midwest
    "ORD", "MSP", "DTW", "STL", "MCI",

    # South
    "DFW", "IAH", "ATL", "MIA", "MCO",

    # East / Northeast
    "DCA", "IAD", "JFK", "BOS", "PHL",
]

# Set to False to keep all departure airports
filter_airports = True

if filter_airports:
    df = df[df["ORIGIN"].isin(selected_airports)].copy()

print("\n========== AIRPORT FILTER ==========")
print("Airport filter applied:", filter_airports)
print("Remaining flight records:", len(df))
print("Number of departure airports:", df["ORIGIN"].nunique())
print("Number of arrival airports:", df["DEST"].nunique())

print("\nFlights by departure airport:")
print(df["ORIGIN"].value_counts())


#%%
# ============================================================
# 6. Inspect flight outcomes
# ============================================================

print("\n========== FLIGHT OUTCOMES ==========")

print("\nCancellation:")
print(df["CANCELLED"].value_counts(dropna=False))

print("\nDiversion:")
print(df["DIVERTED"].value_counts(dropna=False))

print("\nArrival delay classification:")
print(df["ARR_DEL15"].value_counts(dropna=False))

print("\nMissing arrival delay values:", df["ARR_DELAY"].isna().sum())


#%%
# ============================================================
# 7. Check that ARR_DELAY and ARR_DEL15 agree
# ============================================================

# Only compare records where both outcomes are available
check_df = df[
    df["ARR_DELAY"].notna()
    & df["ARR_DEL15"].notna()
].copy()

expected_delay_label = (check_df["ARR_DELAY"] >= 15).astype(int)

mismatch_count = (
    expected_delay_label != check_df["ARR_DEL15"]
).sum()

print("\n========== TARGET CONSISTENCY ==========")
print(
    "Number of disagreements between ARR_DELAY and ARR_DEL15:",
    mismatch_count
)


#%%
# ============================================================
# 8. Define features for the first models
# ============================================================

# These variables describe the scheduled flight.
# Weather features can be added after the team selects a source.
feature_columns = [
    "OP_UNIQUE_CARRIER",
    "ORIGIN",
    "DEST",
    "MONTH",
    "WEEKDAY",
    "CRS_DEP_TIME",
    "CRS_ARR_TIME",
    "CRS_ELAPSED_TIME",
    "DISTANCE",
]

# FL_DATE is kept separately for chronological splitting.
# OP_CARRIER_FL_NUM is kept for reference, but is not included
# as a predictor in the first version.


#%%
# ============================================================
# 9. Prepare cancellation classification data
# ============================================================

# Keep both canceled and non-canceled flights.
# Do not remove rows just because ARR_DELAY is missing.

cancel_df = df[
    df["FL_DATE"].notna()
    & df["CANCELLED"].isin([0, 1])
].copy()

X_cancel = cancel_df[feature_columns].copy()
y_cancel = cancel_df["CANCELLED"].astype(int)

print("\n========== CANCELLATION DATA ==========")
print("Number of records:", len(cancel_df))

print("\nCancellation counts:")
print(y_cancel.value_counts())

print("\nCancellation percentages:")
print((y_cancel.value_counts(normalize=True) * 100).round(2))


#%%
# ============================================================
# 10. Prepare arrival delay classification data
# ============================================================

# For the first version, use flights that:
# - were not canceled;
# - were not diverted;
# - have a known arrival delay outcome.

delay_df = df[
    df["FL_DATE"].notna()
    & (df["CANCELLED"] == 0)
    & (df["DIVERTED"] == 0)
    & df["ARR_DELAY"].notna()
    & df["ARR_DEL15"].isin([0, 1])
].copy()

X_delay = delay_df[feature_columns].copy()
y_delay = delay_df["ARR_DEL15"].astype(int)

print("\n========== DELAY CLASSIFICATION DATA ==========")
print("Number of records:", len(delay_df))

print("\nDelay counts:")
print(y_delay.value_counts())

print("\nDelay percentages:")
print((y_delay.value_counts(normalize=True) * 100).round(2))


#%%
# ============================================================
# 11. Prepare conditional delay regression data
# ============================================================

# Predict delay duration conditional on a delay of at least 15 minutes.

regression_df = delay_df[
    delay_df["ARR_DELAY"] >= 15
].copy()

X_regression = regression_df[feature_columns].copy()
y_regression = regression_df["ARR_DELAY"].copy()

print("\n========== DELAY REGRESSION DATA ==========")
print("Number of records:", len(regression_df))

print("\nArrival delay summary, in minutes:")
print(y_regression.describe().round(2))


#%%
# ============================================================
# 12. Check missing values in the chosen predictors
# ============================================================

print("\n========== MISSING PREDICTORS ==========")

print("\nCancellation model:")
print(X_cancel.isna().sum())

print("\nDelay classification model:")
print(X_delay.isna().sum())

print("\nDelay regression model:")
print(X_regression.isna().sum())


#%%
# ============================================================
# 13. Save the filtered working data
# ============================================================

# This file includes canceled flights and all target columns.
# It can be used later to create the three model-specific datasets.

output_path = "bts_filtered_working_data.csv"

df.to_csv(output_path, index=False)

print("\n========== SAVED ==========")
print("Working data saved to:", output_path)


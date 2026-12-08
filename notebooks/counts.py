#%%
from pathlib import Path

import pandas as pd
from sympy import root


# ============================================================
# 1. Paths
# ============================================================

# Assumes this script is saved in the project folder.
project_folder = Path(__file__).resolve().parent
data_folder = project_folder / "data"


#%%
# ============================================================
# 2. Selected airports: 5 regions × 5 airports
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
# 3. Check the 24 expected files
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

print(f"Found {len(files)} monthly files.")


#%%
# ============================================================
# 4. Scan each file once
# ============================================================

monthly_results = []

for file in files:
    print(f"Scanning {file.name} ...")

    total_count = 0
    origin_only_count = 0
    both_count = 0

    # Read only the two columns needed for these counts.
    for chunk in pd.read_csv(
        file,
        usecols=["ORIGIN", "DEST"],
        dtype={
            "ORIGIN": "string",
            "DEST": "string"
        },
        chunksize=200_000
    ):
        origin_selected = chunk["ORIGIN"].isin(
            selected_airports
        )

        destination_selected = chunk["DEST"].isin(
            selected_airports
        )

        total_count += len(chunk)

        origin_only_count += origin_selected.sum()

        both_count += (
            origin_selected & destination_selected
        ).sum()

    monthly_results.append({
        "month": file.stem,
        "all_flights": total_count,
        "selected_origin": origin_only_count,
        "selected_origin_and_dest": both_count,
    })


#%%
# ============================================================
# 5. Show monthly and total counts
# ============================================================

summary = pd.DataFrame(monthly_results)

print("\n========== MONTHLY COUNTS ==========")

print(summary.to_string(index=False))

totals = summary[
    [
        "all_flights",
        "selected_origin",
        "selected_origin_and_dest"
    ]
].sum()

all_flights = int(totals["all_flights"])
origin_only = int(totals["selected_origin"])
both = int(totals["selected_origin_and_dest"])

print("\n========== TWO-YEAR TOTAL ==========")

print(f"All flights:                  {all_flights:,}")
print(f"Selected departure airport:   {origin_only:,}")
print(f"Both airports selected:       {both:,}")

if all_flights > 0:
    print(
        f"\nOrigin-only share of all flights: "
        f"{origin_only / all_flights:.1%}"
    )

    print(
        f"Both-airports share of all flights: "
        f"{both / all_flights:.1%}"
    )

if origin_only > 0:
    print(
        f"\nReduction when also restricting destination: "
        f"{(origin_only - both) / origin_only:.1%}"
    )


# Flight Disruption Prediction

This project explores flight disruption prediction for selected U.S. domestic
routes. It combines historical flight records from the U.S. Bureau of
Transportation Statistics (BTS) with origin and destination weather data
from Open-Meteo.

The project includes classification models for flight cancellation and
arrival delays, as well as regression models for arrival delay in minutes.
An interactive Streamlit application presents predictions alongside
available flight, weather, and operational information.

## Project Structure

- `App_files/` — Streamlit application, supporting code, and saved models.
- `data/` — airport reference data and available flight and weather data.
- `docs/` — project overview, pipeline notes, and data source references.
- `models/` — saved model artifacts and metadata.
- `notebooks/` — exploratory analysis scripts.
- `src/data/` — data collection and merging scripts.
- `src/models/` — regression training and model export scripts.
- `data_preprocessing.py` — flight data preprocessing and validation.

## Run the Application

From the project root, install the application dependencies:

```powershell
python -m pip install -r App_files/requirements.txt
```

Start the Streamlit app:

```powershell
python -m streamlit run App_files/app.py
```

The application uses saved model artifacts in `App_files/`; model training
is not required to start it when the required artifacts are available.

Some features depend on additional data files or external services. For
example, the historical analysis section looks for
`App_files/historical_delay_summary.csv`.

## Data and Models

The flight data cover selected routes between 25 U.S. airports from 2024
through 2025. Weather features include forecast information for both the
origin and destination airports.

The application includes:

- Cancellation and arrival-delay classification models.
- Conditional delay-duration estimates.
- An optional partner-model section with arrival-delay regression estimates.

## Limitations

The regression experiments and historical weather data are exploratory.
The exact publication time of the historical weather forecasts has not
been verified against the prediction cutoff. Model predictions are estimates
and may not capture unexpected operational disruptions.

## Data Sources

- [BTS On-Time Performance Data](https://transtats.bts.gov/)
- [Open-Meteo](https://open-meteo.com/)
- FAA and National Weather Service information for live operational checks.
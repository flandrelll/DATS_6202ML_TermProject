# Flight Delay Intelligence · Week 11 Part A

Streamlit client for two external public REST APIs:

- **Aviationstack** `GET https://api.aviationstack.com/v1/flights` with `access_key`, `limit=100`, and either `flight_iata` or (`dep_iata`, `arr_iata`). Live availability, plan-specific filtering and rate limits apply. No future schedules are fabricated.
- **Open-Meteo** `GET https://api.open-meteo.com/v1/forecast` with `latitude`, `longitude`, `timezone`, `hourly=temperature_2m,relative_humidity_2m,precipitation,wind_speed_10m`, and `forecast_days=16`.

## Setup

```bash
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

Obtain an Aviationstack API key at https://aviationstack.com/ . Copy `.streamlit/secrets.toml.example` to `.streamlit/secrets.toml` and replace its placeholder with your key. Or set `AVIATIONSTACK_API_KEY` as an environment variable. **Never commit the real key to Git.** Without a key, the weather dashboard still runs and the flights tab explains how to activate lookup.

```bash
streamlit run app.py
```

## App flow

1. Pick among the 25 model-supported airport codes, choose a forecast date, and optionally enter an IATA flight number.
2. Click **Search live information** to fetch flights (if configured) and hourly forecast information for origin and destination.
3. Inspect flight records, weather metrics, charts, or API parameters and parsed hourly data.
4. The `Delay prediction` tab is a clearly labeled placeholder for Week 12; no model is served yet.

## Caching / failure states

- Aviationstack is cached for 5 minutes; Open-Meteo is cached for 10 minutes via `st.cache_data`.
- HTTP errors, timeouts, invalid JSON, provider-declared errors and malformed fields are handled with visible Streamlit messages.
- Aviationstack plan restrictions (e.g., future flight access) may prevent querying specific dates. The app intentionally does **not** pass the selected date to Aviationstack. Date is used to select Open-Meteo forecast hours; flight rows show their *actual* returned dates.
- Only the first page (up to 100 provider results) is displayed. Date, time zone, and forecast availability vary by provider and subscription.
- Current weather forecasts are **not** a historical weather observation or automatically valid features at the ML model's 24-hour cutoff.

## Blackboard screenshots to capture

- Flight search tab, showing returned flights **if your Aviationstack plan provides results**.
- Airport weather tab, with hourly plots and live data.
- Failed-request example: run without an API key (informational guidance), or temporarily set an invalid key and capture the friendly error state; weather can also display an upstream API error.
- Part B will require separate screenshots of successful and invalid `/predict` requests, once the FastAPI server is implemented.

## Future model integration

The existing flight project has three predictive tasks: cancellation classification, arrival-delay classification and conditional delay-minute regression. Implement `/predict` with an explicitly validated Pydantic request schema, the original preprocessing pipeline, and data available as of 24 hours before scheduled departure. Keep prediction results separate from Aviationstack's observed flight status.

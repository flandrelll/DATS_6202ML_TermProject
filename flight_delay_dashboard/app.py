"""Flight Delay Intelligence dashboard: prediction, BTS history, and weather."""
from __future__ import annotations

import os
import math
import re
from pathlib import Path
from datetime import date, datetime, time, timedelta
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError
from typing import Any

import pandas as pd
import requests
import streamlit as st

AIRPORTS: dict[str, tuple[str, float, float, str]] = {
    "DEN": ("Denver", 39.8561, -104.6737, "America/Denver"),
    "PHX": ("Phoenix", 33.4342, -112.0116, "America/Phoenix"),
    "LAX": ("Los Angeles", 33.9416, -118.4085, "America/Los_Angeles"),
    "SFO": ("San Francisco", 37.6213, -122.3790, "America/Los_Angeles"),
    "SEA": ("Seattle", 47.4502, -122.3088, "America/Los_Angeles"),
    "DFW": ("Dallas/Fort Worth", 32.8998, -97.0403, "America/Chicago"),
    "IAH": ("Houston", 29.9902, -95.3368, "America/Chicago"),
    "AUS": ("Austin", 30.1975, -97.6664, "America/Chicago"),
    "SAT": ("San Antonio", 29.5337, -98.4698, "America/Chicago"),
    "ABQ": ("Albuquerque", 35.0402, -106.6090, "America/Denver"),
    "ORD": ("Chicago O'Hare", 41.9742, -87.9073, "America/Chicago"),
    "MSP": ("Minneapolis", 44.8848, -93.2223, "America/Chicago"),
    "DTW": ("Detroit", 42.2162, -83.3554, "America/Detroit"),
    "MCI": ("Kansas City", 39.2976, -94.7139, "America/Chicago"),
    "OMA": ("Omaha", 41.3032, -95.8941, "America/Chicago"),
    "BOS": ("Boston", 42.3656, -71.0096, "America/New_York"),
    "JFK": ("New York JFK", 40.6413, -73.7781, "America/New_York"),
    "PHL": ("Philadelphia", 39.8744, -75.2424, "America/New_York"),
    "BWI": ("Baltimore/Washington", 39.1754, -76.6684, "America/New_York"),
    "BUF": ("Buffalo", 42.9405, -78.7322, "America/New_York"),
    "ATL": ("Atlanta", 33.6407, -84.4277, "America/New_York"),
    "CLT": ("Charlotte", 35.2140, -80.9431, "America/New_York"),
    "MCO": ("Orlando", 28.4312, -81.3081, "America/New_York"),
    "TPA": ("Tampa", 27.9755, -82.5332, "America/New_York"),
    "RDU": ("Raleigh/Durham", 35.8801, -78.7880, "America/New_York"),
}

WEATHER_URL = "https://api.open-meteo.com/v1/forecast"
FLIGHTS_URL = "https://api.aviationstack.com/v1/flights"
ROOT = Path(__file__).resolve().parent
DISTANCE_LOOKUP_PATH = ROOT / "data" / "route_distances.csv"
DURATION_LOOKUP_PATH = ROOT / "data" / "route_scheduled_durations.csv"
HISTORICAL_SUMMARY_PATH = ROOT / "data" / "historical_delay_summary.csv"
HOURLY = ["temperature_2m", "relative_humidity_2m", "precipitation", "wind_speed_10m"]


class ApiError(Exception):
    """Safe, user-displayable explanation for an upstream API failure."""


def fetch_json(url: str, params: dict[str, Any]) -> dict[str, Any]:
    try:
        response = requests.get(url, params=params, timeout=15)
        response.raise_for_status()
        payload = response.json()
    except requests.Timeout as exc:
        raise ApiError("The API timed out. Please try again.") from exc
    except requests.RequestException as exc:
        raise ApiError(f"API request failed: {exc.__class__.__name__}.") from exc
    except ValueError as exc:
        raise ApiError("The API returned invalid JSON.") from exc
    if not isinstance(payload, dict):
        raise ApiError("Unexpected API response structure.")
    error = payload.get("error")
    if error:
        if isinstance(error, dict):
            raise ApiError(f"Provider error ({error.get('code', 'unknown')}): {error.get('message', 'request rejected')}")
        raise ApiError(f"Provider error: {error}")
    return payload


@st.cache_data(ttl=600, show_spinner=False)
def get_weather(code: str) -> tuple[pd.DataFrame, dict[str, Any]]:
    _, lat, lon, tz = AIRPORTS[code]
    data = fetch_json(WEATHER_URL, {
        "latitude": lat, "longitude": lon, "timezone": tz,
        "hourly": ",".join(HOURLY), "forecast_days": 16,
    })
    hourly = data.get("hourly")
    if not isinstance(hourly, dict) or "time" not in hourly:
        raise ApiError("Weather API returned no hourly forecast.")
    try:
        frame = pd.DataFrame({"time": pd.to_datetime(hourly["time"]), **{
            col: hourly[col] for col in HOURLY
        }})
    except (KeyError, ValueError, TypeError) as exc:
        raise ApiError("Weather API returned incomplete hourly fields.") from exc
    return frame, data.get("hourly_units", {})


@st.cache_data(ttl=300, show_spinner=False)
def get_flights(key: str, flight_iata: str, origin: str, destination: str,
                selected_date: date, paid_date_filter: bool) -> list[dict[str, Any]]:
    params: dict[str, Any] = {"access_key": key, "limit": 100}
    if flight_iata:
        params["flight_iata"] = flight_iata.strip().upper()
    else:
        params["dep_iata"] = origin
        params["arr_iata"] = destination
    if paid_date_filter:
        params["flight_date"] = selected_date.isoformat()
    payload = fetch_json(FLIGHTS_URL, params)
    results = payload.get("data")
    if not isinstance(results, list):
        raise ApiError("Aviationstack returned an unexpected flights payload.")
    return results


def safe_get(obj: dict[str, Any], *path: str) -> Any:
    current: Any = obj
    for key in path:
        if not isinstance(current, dict):
            return None
        current = current.get(key)
    return current


def pretty(value: Any) -> str:
    return str(value) if value not in (None, "") else "Not available"


def render_weather(code: str, selected_date: date) -> None:
    city, _, _, tz = AIRPORTS[code]
    st.subheader(f"{code} · {city}")
    st.caption(f"Open-Meteo forecast · Local time: {tz} · Cached for 10 minutes")
    try:
        frame, units = get_weather(code)
    except ApiError as exc:
        st.error(str(exc))
        return
    day = frame.loc[frame["time"].dt.date == selected_date].copy()
    if day.empty:
        if selected_date < date.today():
            st.info("Historical weather is not available from this forecast endpoint. "
                    "Select a current or future date; historical weather requires the Open-Meteo Archive API.")
        else:
            st.info("No forecast is available for this date. Select a date within the forecast window.")
        return
    c1, c2, c3 = st.columns(3)
    c1.metric("Avg. temperature", f"{day['temperature_2m'].mean():.1f} {units.get('temperature_2m', '°C')}")
    c2.metric("Max. wind speed", f"{day['wind_speed_10m'].max():.1f} {units.get('wind_speed_10m', 'km/h')}")
    c3.metric("Total precipitation", f"{day['precipitation'].sum():.1f} {units.get('precipitation', 'mm')}")
    st.line_chart(day.set_index("time")[["temperature_2m"]], y_label="Temperature (°C)")
    st.line_chart(day.set_index("time")[["wind_speed_10m"]], y_label="Wind speed (km/h)")
    precipitation = day["precipitation"]
    if precipitation.notna().any() and precipitation.fillna(0).eq(0).all():
        st.info("No precipitation forecast for the selected date (0.0 mm).")
    elif precipitation.notna().any():
        st.bar_chart(day.set_index("time")[["precipitation"]], y_label="Precipitation (mm)")
    else:
        st.info("Precipitation data is unavailable for the selected date.")
    with st.expander("Hourly weather data / API metadata"):
        st.dataframe(day, hide_index=True, width="stretch")
        st.code(f"GET {WEATHER_URL}\nlatitude={AIRPORTS[code][1]}&longitude={AIRPORTS[code][2]}&timezone={tz}\nhourly={','.join(HOURLY)}&forecast_days=16", language="text")


def format_airport_local_time(raw: Any, airport_code: str, api_timezone: str | None = None) -> str:
    """Render an ISO timestamp in the airport's local time, including DST."""
    if not raw:
        return "Not available"
    try:
        parsed = datetime.fromisoformat(str(raw).replace("Z", "+00:00"))
        tz_name = AIRPORTS.get(airport_code, (None, None, None, None))[3] or api_timezone
        if not tz_name:
            return str(raw)  # Never guess the timezone of an unknown airport.
        local_tz = ZoneInfo(tz_name)
        if parsed.tzinfo is None:
            # A timezone-naive provider timestamp cannot be safely converted.
            return f"{parsed:%b %d, %Y %I:%M %p} (timezone unspecified)"
        local = parsed.astimezone(local_tz)
        return f"{local:%b %d, %Y %I:%M %p} {local.tzname()}"
    except (TypeError, ValueError, KeyError, OverflowError, ZoneInfoNotFoundError):
        return str(raw)



@st.cache_data(ttl=60, show_spinner=False)
def read_route_distances() -> dict[tuple[str, str], float]:
    """Read an optional route-distance lookup exported from the BTS project."""
    if not DISTANCE_LOOKUP_PATH.exists():
        return {}
    try:
        frame = pd.read_csv(DISTANCE_LOOKUP_PATH)
        required = {"ORIGIN", "DEST", "DISTANCE"}
        if not required.issubset(frame.columns):
            return {}
        frame["DISTANCE"] = pd.to_numeric(frame["DISTANCE"], errors="coerce")
        frame = frame.loc[frame["DISTANCE"].between(1, 10000)]
        return {(str(r.ORIGIN).upper(), str(r.DEST).upper()): float(r.DISTANCE)
                for r in frame.itertuples(index=False)}
    except (OSError, ValueError, pd.errors.ParserError):
        return {}



@st.cache_data(ttl=60, show_spinner=False)
def read_route_durations() -> dict[tuple[str, str], dict[str, float]]:
    """Read historical directional BTS scheduled block times (reference only)."""
    if not DURATION_LOOKUP_PATH.exists():
        return {}
    try:
        frame = pd.read_csv(DURATION_LOOKUP_PATH)
        required = {"ORIGIN", "DEST", "MEDIAN_MINUTES", "N_FLIGHTS"}
        if not required.issubset(frame.columns):
            return {}
        frame["MEDIAN_MINUTES"] = pd.to_numeric(frame["MEDIAN_MINUTES"], errors="coerce")
        frame["N_FLIGHTS"] = pd.to_numeric(frame["N_FLIGHTS"], errors="coerce")
        frame = frame.loc[frame["MEDIAN_MINUTES"].between(30, 1440) & frame["N_FLIGHTS"].ge(10)]
        return {(str(r.ORIGIN).strip().upper(), str(r.DEST).strip().upper()):
                {"median": float(r.MEDIAN_MINUTES), "count": int(r.N_FLIGHTS)}
                for r in frame.itertuples(index=False)}
    except (OSError, ValueError, pd.errors.ParserError):
        return {}


def arrival_from_reference(departure: datetime, destination: str, minutes: int) -> datetime:
    """Construct a clearly labeled estimated arrival in destination local time."""
    return (departure + timedelta(minutes=minutes)).astimezone(ZoneInfo(AIRPORTS[destination][3]))


def flight_datetime(raw: Any, airport: str) -> datetime | None:
    """Return an aware datetime in the airport's local timezone, or None."""
    if not raw or airport not in AIRPORTS:
        return None
    try:
        dt = datetime.fromisoformat(str(raw).replace("Z", "+00:00"))
        if dt.tzinfo is None:
            return None  # An unspecified timezone must not be guessed.
        return dt.astimezone(ZoneInfo(AIRPORTS[airport][3]))
    except (ValueError, TypeError, ZoneInfoNotFoundError, OverflowError):
        return None


def minutes_between(start: datetime | None, end: datetime | None) -> int | None:
    """Compute elapsed minutes only for valid timezone-aware timestamps."""
    if start is None or end is None:
        return None
    duration = round((end - start).total_seconds() / 60)
    return duration if 0 < duration <= 1440 else None


def prepare_flight_candidate(flight: dict[str, Any], origin: str, destination: str) -> dict[str, Any]:
    scheduled_dep = flight_datetime(safe_get(flight, "departure", "scheduled"), origin)
    scheduled_arr = flight_datetime(safe_get(flight, "arrival", "scheduled"), destination)
    estimated_dep = flight_datetime(safe_get(flight, "departure", "estimated"), origin)
    actual_dep = flight_datetime(safe_get(flight, "departure", "actual"), origin)
    estimated_arr = flight_datetime(safe_get(flight, "arrival", "estimated"), destination)

    # These are separate quantities. NEVER replace the model's CRS_ELAPSED_TIME
    # (scheduled block time) with an estimated or actual flight duration.
    scheduled_minutes = minutes_between(scheduled_dep, scheduled_arr)
    reference_dep = actual_dep or estimated_dep
    reference_type = "actual departure" if actual_dep else ("estimated departure" if estimated_dep else None)
    estimated_minutes = minutes_between(reference_dep, estimated_arr)

    return {
        "flight": str(safe_get(flight, "flight", "iata") or "Unknown"),
        "airline_name": str(safe_get(flight, "airline", "name") or "Unknown"),
        "airline_iata": str(safe_get(flight, "airline", "iata") or "").upper(),
        "departure": scheduled_dep,
        "arrival": scheduled_arr,
        "elapsed": scheduled_minutes,
        "estimated_arrival": estimated_arr,
        "estimated_duration": estimated_minutes,
        "estimated_duration_basis": reference_type,
        "raw_scheduled_departure": safe_get(flight, "departure", "scheduled"),
        "raw_scheduled_arrival": safe_get(flight, "arrival", "scheduled"),
    }


def miles_as_crow_flies(origin: str, destination: str) -> float:
    """For plausibility warnings only: never use this as the trained BTS distance."""
    a_lat, a_lon = AIRPORTS[origin][1:3]
    b_lat, b_lon = AIRPORTS[destination][1:3]
    a1, a2 = math.radians(a_lat), math.radians(b_lat)
    lat_delta = a2 - a1
    lon_delta = math.radians(b_lon - a_lon)
    h = math.sin(lat_delta / 2) ** 2 + math.cos(a1) * math.cos(a2) * math.sin(lon_delta / 2) ** 2
    return 3958.7613 * 2 * math.asin(min(1, math.sqrt(h)))

def render_flights(key: str, flight_iata: str, origin: str, destination: str,
                   selected_date: date, paid_date_filter: bool) -> None:
    st.subheader("Flight information · Aviationstack")
    if not key:
        st.info("Add AVIATIONSTACK_API_KEY to .streamlit/secrets.toml or an environment variable to enable live flight lookup. Weather works without a key.")
        return
    if paid_date_filter:
        st.caption(f"Requesting flight_date={selected_date.isoformat()} using the Aviationstack date filter (paid access required).")
    else:
        st.caption("Free-plan live search: the chosen date is applied locally to returned records. "
                   "The API may return only recent flights, and the first 100 results are not exhaustive.")
    try:
        flights = get_flights(key, flight_iata, origin, destination, selected_date, paid_date_filter)
    except ApiError as exc:
        st.error(str(exc))
        if paid_date_filter:
            st.info("If your subscription does not allow flight_date filtering, uncheck the paid-plan option under Search options.")
        return
    rows: list[dict[str, Any]] = []
    candidates: list[dict[str, Any]] = []
    for flight in flights:
        if not isinstance(flight, dict):
            continue


        if str(flight.get("flight_date", ""))[:10] != selected_date.isoformat():
            continue

        dep_code = safe_get(flight, "departure", "iata")
        arr_code = safe_get(flight, "arrival", "iata")
        if dep_code != origin or arr_code != destination:
            continue
        candidate = prepare_flight_candidate(flight, origin, destination)
        candidates.append(candidate)
        rows.append({
            "Flight date": pretty(flight.get("flight_date")),
            "Flight": pretty(safe_get(flight, "flight", "iata")),
            "Airline": pretty(safe_get(flight, "airline", "name")),
            "Origin": pretty(dep_code),
            "Destination": pretty(arr_code),
            "Departure (local)": format_airport_local_time(
                safe_get(flight, "departure", "scheduled"), origin,
                safe_get(flight, "departure", "timezone")),
            "Arrival (local)": format_airport_local_time(
                safe_get(flight, "arrival", "scheduled"), destination,
                safe_get(flight, "arrival", "timezone")),
            "Scheduled duration (min)": candidate["elapsed"] if candidate["elapsed"] is not None else "N/A",
            "Estimated arrival (local)": format_airport_local_time(
                safe_get(flight, "arrival", "estimated"), destination,
                safe_get(flight, "arrival", "timezone")),
            "Estimated elapsed (min)": (
                candidate["estimated_duration"]
                if candidate["estimated_duration"] is not None else "N/A"
            ),
            "Elapsed basis": candidate["estimated_duration_basis"] or "N/A",
            "Status": pretty(flight.get("flight_status")),
            "Departure delay (min)": pretty(safe_get(flight, "departure", "delay")),
        })
    st.session_state["flight_candidates"] = candidates
    if not rows:
        st.info(f"No matching {origin} → {destination} flights dated {selected_date.isoformat()} "
                "were found in the returned records. On the free plan, the API cannot search "
                "arbitrary historical/future dates, and only up to 100 records are retrieved.")
    else:
        st.success(f"Showing {len(rows)} flight records for {selected_date.isoformat()} · "
                   "departure/arrival shown in each airport's local time")
        st.caption("Click a flight row to select it, then confirm below. Only one flight can be selected at a time.")
        query_identity = (origin, destination, selected_date.isoformat(), flight_iata, paid_date_filter)
        table_key = "flight_results_" + "_".join(str(value) for value in query_identity)
        selection = st.dataframe(
            pd.DataFrame(rows),
            hide_index=True,
            width="stretch",
            on_select="rerun",
            selection_mode="single-row",
            key=table_key,
        )
        selected_rows = selection.selection.rows
        st.caption("Estimated arrival and elapsed time are operational fields and may be missing or change. "
                   "They are not used as the model's scheduled-duration feature.")
        if selected_rows:
            selected_index = selected_rows[0]
            selected_candidate = candidates[selected_index]
            st.write(f"**Selected:** {selected_candidate['flight']} · {selected_candidate['airline_name']}")
        if st.button("Use selected flight for prediction", type="primary",
                     disabled=not bool(selected_rows), key="confirm_selected_flight"):
            selected_index = selected_rows[0]
            chosen = candidates[selected_index].copy()
            chosen["record_index"] = selected_index
            st.session_state["chosen_flight"] = chosen
            st.session_state["confirmed_flight_query"] = query_identity
        if (st.session_state.get("chosen_flight") is not None
                and st.session_state.get("confirmed_flight_query") == query_identity):
            chosen = st.session_state["chosen_flight"]
            st.success(f"Confirmed: {chosen['flight']} · {chosen['airline_name']}. "
                       "Its scheduled fields will populate the prediction form on the right.")
        else:
            st.session_state["chosen_flight"] = None
    with st.expander("Flight API endpoint and parameters"):
        params = (f"flight_iata={flight_iata.upper()}" if flight_iata
                  else f"dep_iata={origin}&arr_iata={destination}")
        if paid_date_filter:
            params += f"&flight_date={selected_date.isoformat()}"
        st.code(f"GET {FLIGHTS_URL}\n{params}&limit=100\naccess_key=<redacted>", language="text")
        st.caption("Local filtering (free mode) is performed after the API response; it is not an API query parameter.")




def render_prediction(origin: str, destination: str, selected_date: date) -> None:
    """Allow API-assisted prefill or manual input for the saved Ridge model."""
    st.subheader("Conditional arrival delay prediction · Ridge v1")
    st.caption("Estimates arrival delay minutes **only if the flight is delayed by ≥15 minutes**. "
               "It does not estimate the probability of a delay.")
    st.write(f"**Selected route:** {origin} → {destination} · {selected_date.isoformat()}")

    chosen = st.session_state.get("chosen_flight")
    mode_options = ["Manual entry"]
    if chosen is not None:
        mode_options.insert(0, "Selected Aviationstack flight")
    mode = st.radio("Schedule source", mode_options, horizontal=True)
    use_api = mode == "Selected Aviationstack flight" and chosen is not None
    lookups = read_route_distances()
    distance_lookup = lookups.get((origin, destination))
    duration_reference = read_route_durations().get((origin, destination))

    if use_api:
        st.success(f"Using flight {chosen['flight']} ({chosen['airline_name']}) from Aviationstack.")
        st.caption("Scheduled times come from the chosen record. Flight elapsed minutes are calculated "
                   "only from two timezone-aware timestamps. You can correct all fields before predicting.")
        carrier_default = chosen["airline_iata"]
        if carrier_default:
            st.warning(f"Airline code `{carrier_default}` is supplied by Aviationstack. "
                       "Verify that this is the actual **operating** carrier's BTS OP_UNIQUE_CARRIER code, "
                       "especially for codeshare flights.")
        else:
            st.warning("The API did not supply an airline IATA code. Enter the BTS operating carrier code.")
    else:
        st.info("Manual prediction: enter **scheduled**, not actual, flight information. "
                "Times are local to their respective airports. No future schedule is assumed.")
        carrier_default = ""

    dep = chosen.get("departure") if use_api else None
    arr = chosen.get("arrival") if use_api else None
    elapsed_default = chosen.get("elapsed") if use_api else None
    if use_api:
        st.markdown("#### Live flight timing (informational only)")
        live_arr = chosen.get("estimated_arrival")
        live_duration = chosen.get("estimated_duration")
        live_basis = chosen.get("estimated_duration_basis")
        t1, t2 = st.columns(2)
        t1.metric("Estimated arrival (destination local)",
                  live_arr.strftime("%b %d, %I:%M %p %Z") if live_arr else "Not available")
        t2.metric("Estimated elapsed time", f"{live_duration} min" if live_duration is not None else "Not available")
        if live_duration is not None:
            st.caption(f"Estimated elapsed = estimated arrival − {live_basis}. "
                       "This is live operational information, not planned block time.")
        else:
            st.caption("Estimated arrival or a reliable departure reference is unavailable; "
                       "no estimated duration is inferred.")
        st.info("**Model input remains Scheduled elapsed time.** Live estimated/actual arrival or "
                "departure times are never substituted into the Ridge model input. "
                "For a 24-hour-ahead prediction, they would also cause data leakage.")
    if use_api and (dep is None or arr is None):
        st.warning("At least one scheduled timestamp lacks a reliable timezone. "
                   "Please enter/verify local times and scheduled elapsed minutes manually.")
    if use_api and dep is not None and dep.date() != selected_date:
        st.warning("The API departure timestamp's local date differs from the chosen search date. "
                   "Check the flight schedule before predicting.")

    if distance_lookup is None:
        st.warning("No BTS route-distance lookup is available for this route. "
                   "The distance field will be blank until you enter a verified BTS distance. "
                   "An example or placeholder number is NOT an actual value.")
    else:
        st.caption(f"BTS route distance lookup: {distance_lookup:.0f} miles ({origin} → {destination}).")

    if duration_reference is not None:
        reference_minutes = round(duration_reference["median"])
        st.caption(f"Historical BTS typical scheduled block time ({origin} → {destination}): "
                   f"**{reference_minutes} min** from {duration_reference['count']:,} sampled flights. "
                   "This is not the verified schedule of the selected flight.")
    else:
        st.caption("No historical BTS scheduled-duration reference for this route. "
                   "Run build_route_scheduled_durations.py or enter a verified schedule manually.")

    # Explicit opt-in: substitute a historical typical scheduled block time ONLY for a demo estimate.
    use_historical = False
    if use_api and duration_reference is not None and dep is not None:
        use_historical = st.checkbox(
            "Use BTS historical typical duration as an **estimated** schedule (not verified flight data)",
            value=True,
            key=f"historical_duration_{origin}_{destination}_{selected_date}_{chosen['record_index']}",
        )
        if use_historical:
            ref_arrival = arrival_from_reference(dep, destination, reference_minutes)
            arr = ref_arrival
            elapsed_default = reference_minutes
            st.warning(f"Estimated schedule: {origin} {dep:%b %d %H:%M %Z} → "
                       f"{destination} {ref_arrival:%b %d %H:%M %Z}; "
                       f"{reference_minutes} min. This is a BTS historical-route estimate, "
                       "NOT the flight's published itinerary. Confirm the operating carrier before using.")

    if use_api and elapsed_default is not None and not use_historical:
        # A conservative lower bound: the real flown distance is at least the great-circle distance.
        minimum_average_mph = miles_as_crow_flies(origin, destination) / (elapsed_default / 60)
        if minimum_average_mph > 700:
            st.warning(
                f"This API record implies at least {minimum_average_mph:.0f} mph over the "
                f"airport-to-airport straight-line distance. The scheduled times may be unreliable "
                "or refer to a codeshare listing. Verify the operating flight and correct the schedule "
                "before predicting."
            )

    # Distinct keys force form defaults to update when a different flight is selected.
    form_id = (f"api_{origin}_{destination}_{selected_date}_{chosen['record_index']}_"
               f"{'historical' if use_historical else 'original'}"
               if use_api else f"manual_{origin}_{destination}_{selected_date}")
    with st.form(f"prediction_form_{form_id}"):
        carrier = st.text_input("Operating carrier (BTS OP_UNIQUE_CARRIER)",
                                value=carrier_default, key=f"carrier_{form_id}",
                                help="Confirm the operating carrier rather than the codeshare marketing carrier.")
        dep_col, arr_col = st.columns(2)
        with dep_col:
            departure_text = st.text_input(
                f"Scheduled departure · {origin} local time (HH:MM)",
                value=dep.strftime("%H:%M") if dep else "",
                placeholder="14:00", key=f"departure_{form_id}")
        with arr_col:
            arrival_text = st.text_input(
                f"Scheduled arrival · {destination} local time (HH:MM)",
                value=arr.strftime("%H:%M") if arr else "",
                placeholder="17:30", key=f"arrival_{form_id}")
        dur_col, dist_col = st.columns(2)
        with dur_col:
            elapsed = st.number_input("Scheduled elapsed time (minutes)", min_value=1,
                                      max_value=1440, value=elapsed_default, step=1,
                                      key=f"elapsed_{form_id}", placeholder="390")
        with dist_col:
            distance = st.number_input("BTS route distance (miles)", min_value=1.0,
                                       max_value=10000.0, value=distance_lookup, step=1.0,
                                       key=f"distance_{form_id}", placeholder="Enter verified BTS miles")
        historical_ack = True
        if use_historical:
            historical_ack = st.checkbox(
                "I understand these times are an estimated historical schedule, not verified flight times; "
                "I have checked the operating carrier.", value=False, key=f"ack_{form_id}")
        submitted = st.form_submit_button("Predict conditional delay", type="primary", width="stretch")

    if not submitted:
        st.caption("Current regression backend: FastAPI POST /predict · Ridge v1")
        return
    if use_historical and not historical_ack:
        st.error("Confirm the historical-schedule estimate and operating carrier before predicting.")
        return
    carrier = carrier.strip().upper()
    if not re.fullmatch(r"[A-Z0-9]{2,3}", carrier):
        st.error("Enter a valid 2–3 character BTS operating carrier code.")
        return
    try:
        departure_time = time.fromisoformat(departure_text.strip())
        arrival_time = time.fromisoformat(arrival_text.strip())
        if any(t.second or t.microsecond or t.tzinfo is not None for t in (departure_time, arrival_time)):
            raise ValueError("Invalid precision")
        if not re.fullmatch(r"\d{2}:\d{2}", departure_text.strip()) or not re.fullmatch(r"\d{2}:\d{2}", arrival_text.strip()):
            raise ValueError("Invalid format")
    except ValueError:
        st.error("Enter both scheduled local times as HH:MM, for example 14:00 and 17:30.")
        return
    if elapsed is None or distance is None:
        missing = []
        if elapsed is None:
            missing.append("scheduled elapsed time")
        if distance is None:
            missing.append("BTS route distance")
        st.error("Missing required value: " + ", ".join(missing) + ". "
                 "Placeholder text is only an example and is not submitted. "
                 "Please enter the verified value in the field.")
        return
    # Guard against inconsistent manual time edits when using the historical-route estimate.
    if use_historical and dep is not None:
        expected_arrival = arrival_from_reference(dep, destination, int(elapsed))
        if (arrival_text.strip() != expected_arrival.strftime("%H:%M") or
                departure_text.strip() != dep.strftime("%H:%M")):
            st.error("The historical estimate's arrival time must match its departure time and "
                     "scheduled elapsed duration. Switch off the historical option to enter a "
                     "different verified schedule manually.")
            return
    if (use_api and not use_historical and duration_reference is not None
            and chosen.get("elapsed") is not None
            and abs(chosen["elapsed"] - duration_reference["median"]) > max(90, 0.3 * duration_reference["median"])
            and int(elapsed) == chosen["elapsed"]):
        st.error("The original API scheduled duration differs greatly from the historical route "
                 "reference. Verify and correct the scheduled arrival/duration, or explicitly "
                 "select the labeled historical estimate.")
        return
    # Flag implausibly short scheduled elapsed time, using both the BTS route distance
    # and a great-circle lower bound. Neither value is substituted into model features.
    implied_mph = max(float(distance), miles_as_crow_flies(origin, destination)) / (float(elapsed) / 60)
    if implied_mph > 700:
        st.error(f"The route and scheduled duration imply at least {implied_mph:.0f} mph "
                 "average speed. Verify the operating flight, schedule, timezones and BTS distance "
                 "before predicting; do not submit these auto-filled values as-is.")
        return
    if use_historical:
        st.info("The following prediction uses a historical-route estimated schedule, not "
                "the exact published schedule for this flight.")
    payload = {
        "carrier": carrier, "origin": origin, "destination": destination,
        "flight_date": selected_date.isoformat(),
        "scheduled_departure": departure_time.strftime("%H:%M"),
        "scheduled_arrival": arrival_time.strftime("%H:%M"),
        "scheduled_elapsed_minutes": int(elapsed), "distance_miles": float(distance),
    }
    endpoint = os.getenv("PREDICTION_API_URL", "http://127.0.0.1:8000/predict")
    try:
        with st.spinner("Requesting prediction from FastAPI..."):
            response = requests.post(endpoint, json=payload, timeout=20)
    except requests.ConnectionError:
        st.error("Cannot connect to FastAPI. Run `python -m uvicorn server.main:app --reload` "
                 "in another terminal.")
        return
    except requests.Timeout:
        st.error("Prediction server timed out. Please retry.")
        return
    except requests.RequestException as exc:
        st.error(f"Prediction request failed ({type(exc).__name__}).")
        return
    if response.status_code == 422:
        try:
            detail = response.json().get("detail", [])
            if isinstance(detail, list):
                messages = [f"{'.'.join(map(str, e.get('loc', [])))}: {e.get('msg', 'invalid input')}"
                            for e in detail if isinstance(e, dict)]
                st.error("Invalid flight input: " + "; ".join(messages or ["Validation failed"]))
            else:
                st.error(f"Invalid flight input: {detail}")
        except ValueError:
            st.error("The server rejected the flight input (HTTP 422).")
        return
    if response.status_code != 200:
        st.error(f"Prediction server returned HTTP {response.status_code}. Check the FastAPI terminal.")
        return
    try:
        result = response.json()
        minutes = float(result["predicted_delay_minutes"])
    except (ValueError, TypeError, KeyError):
        st.error("The prediction server returned an unexpected response.")
        return
    st.success("Prediction returned successfully (HTTP 200).")
    st.metric("Predicted arrival delay, IF delayed ≥15 min", f"{minutes:.2f} min")
    st.caption(result.get("condition", "Conditional regression; not a delay probability."))
    meta1, meta2, meta3 = st.columns(3)
    meta1.metric("Model version", str(result.get("model_version", "Unknown")))
    mae, rmse = result.get("validation_mae_minutes"), result.get("validation_rmse_minutes")
    meta2.metric("Validation MAE", f"{float(mae):.2f} min" if mae is not None else "N/A")
    meta3.metric("Validation RMSE", f"{float(rmse):.2f} min" if rmse is not None else "N/A")
    st.caption("This regression model does not output calibrated delay probabilities or confidence.")
    with st.expander("Request and raw API response"):
        st.json({"request": payload, "response": result})



@st.cache_data(show_spinner=False)
def load_historical_summary(path: str, modified_ns: int) -> pd.DataFrame:
    """Read daily route-level BTS aggregates; modified_ns invalidates the cache."""
    frame = pd.read_csv(path)
    required = {
        "FL_DATE", "ORIGIN", "DEST", "N_FLIGHTS",
        "N_DELAY_ELIGIBLE", "N_DELAYED", "SUM_ARR_DELAY",
    }
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError("Missing historical summary columns: " + ", ".join(sorted(missing)))
    frame["FL_DATE"] = pd.to_datetime(frame["FL_DATE"], errors="coerce")
    numeric = ["N_FLIGHTS", "N_DELAY_ELIGIBLE", "N_DELAYED", "SUM_ARR_DELAY"]
    for col in numeric:
        frame[col] = pd.to_numeric(frame[col], errors="coerce")
    frame = frame.dropna(subset=["FL_DATE", *numeric]).copy()
    for col in ("ORIGIN", "DEST"):
        frame[col] = frame[col].astype(str).str.strip().str.upper()
    if "OP_UNIQUE_CARRIER" in frame.columns:
        frame["OP_UNIQUE_CARRIER"] = frame["OP_UNIQUE_CARRIER"].astype(str).str.strip().str.upper()
    return frame


def render_historical() -> None:
    st.subheader("Historical Delay Analysis")
    st.caption("BTS on-time performance · Aggregated historical statistics, not live flight status")
    if not HISTORICAL_SUMMARY_PATH.is_file():
        st.info(
            "Historical BTS summary has not been generated yet. "
            "Place `historical_delay_summary.csv` in `flight_delay_dashboard/data/` "
            "to enable the historical charts. No example values are displayed as real data."
        )
        with st.expander("Expected aggregate-data schema"):
            st.code(
                "FL_DATE,ORIGIN,DEST,OP_UNIQUE_CARRIER,N_FLIGHTS,"
                "N_DELAY_ELIGIBLE,N_DELAYED,SUM_ARR_DELAY",
                language="text",
            )
            st.caption(
                "Each row represents one date, route and operating carrier. "
                "N_DELAY_ELIGIBLE counts flights with a valid ARR_DELAY after excluding "
                "cancellations and diversions; N_DELAYED counts ARR_DELAY >= 15; "
                "SUM_ARR_DELAY sums ARR_DELAY across eligible flights, including early arrivals."
            )
        return
    try:
        frame = load_historical_summary(
            str(HISTORICAL_SUMMARY_PATH), HISTORICAL_SUMMARY_PATH.stat().st_mtime_ns
        )
    except (OSError, ValueError, pd.errors.ParserError) as exc:
        st.error(f"Cannot load BTS summary: {exc}")
        return
    if frame.empty:
        st.warning("The historical summary contains no valid records.")
        return

    codes = sorted(set(frame["ORIGIN"]).union(frame["DEST"]))
    choices = ["All airports", *codes]
    start, end = frame["FL_DATE"].min().date(), frame["FL_DATE"].max().date()
    with st.container(border=True):
        a, b = st.columns(2)
        with a:
            hist_origin = st.selectbox("Origin (historical)", choices, key="history_origin")
        with b:
            hist_dest = st.selectbox("Destination (historical)", choices, key="history_dest")
        c, d = st.columns(2)
        with c:
            granularity = st.selectbox("Group by", ["Month", "Week", "Day"], key="history_group")
        with d:
            interval = st.date_input(
                "Historical date range", (start, end), min_value=start, max_value=end,
                key="history_range",
            )
    if not isinstance(interval, (tuple, list)) or len(interval) != 2:
        st.info("Select both a start date and end date.")
        return
    lo, hi = interval
    if lo > hi:
        st.error("Start date must not be later than end date.")
        return
    chosen = frame.loc[frame["FL_DATE"].dt.date.between(lo, hi)].copy()
    if hist_origin != "All airports":
        chosen = chosen.loc[chosen["ORIGIN"].eq(hist_origin)]
    if hist_dest != "All airports":
        chosen = chosen.loc[chosen["DEST"].eq(hist_dest)]
    if chosen.empty:
        st.info("No BTS summary records match these filters.")
        return

    # Sum numerators and denominators first; never average monthly percentages.
    frequency = {"Month": "MS", "Week": "W-MON", "Day": "D"}[granularity]
    series = (
        chosen.set_index("FL_DATE")
        .resample(frequency)[["N_FLIGHTS", "N_DELAY_ELIGIBLE", "N_DELAYED", "SUM_ARR_DELAY"]]
        .sum()
    )
    series = series.loc[series["N_DELAY_ELIGIBLE"] > 0].copy()
    if series.empty:
        st.warning("There are no eligible flights with arrival-delay measurements.")
        return
    series["Delay rate (%)"] = 100 * series["N_DELAYED"] / series["N_DELAY_ELIGIBLE"]
    series["Average arrival delay (min)"] = series["SUM_ARR_DELAY"] / series["N_DELAY_ELIGIBLE"]
    eligible = chosen["N_DELAY_ELIGIBLE"].sum()
    delayed = chosen["N_DELAYED"].sum()
    summed_delay = chosen["SUM_ARR_DELAY"].sum()
    m1, m2, m3 = st.columns(3)
    m1.metric("Flights in sample", f"{int(chosen['N_FLIGHTS'].sum()):,}")
    m2.metric("Arrival delay rate", f"{delayed / eligible:.1%}" if eligible else "N/A")
    m3.metric("Mean arrival delay", f"{summed_delay / eligible:.1f} min" if eligible else "N/A")
    st.markdown("#### Arrival delay rate over time")
    st.line_chart(series[["Delay rate (%)"]], y_label="Flights delayed ≥15 min (%)")
    st.markdown("#### Average arrival delay over time")
    st.line_chart(series[["Average arrival delay (min)"]], y_label="Average ARR_DELAY (minutes)")
    st.caption(
        f"Available BTS summary: {start:%Y-%m-%d} to {end:%Y-%m-%d}. "
        "Delay-rate denominator: non-cancelled, non-diverted flights with valid arrival-delay "
        "labels. Mean delay includes negative ARR_DELAY (early arrivals). "
        "Coverage is limited to the supplied BTS summary dataset."
    )
    with st.expander("Aggregated historical data"):
        st.dataframe(series.reset_index(), hide_index=True, width="stretch")


def aviationstack_key() -> str:
    """Prefer Streamlit Cloud Secrets, then a local environment variable."""
    fallback = os.getenv("AVIATIONSTACK_API_KEY", "").strip()
    try:
        value = st.secrets.get("AVIATIONSTACK_API_KEY", fallback)
    except FileNotFoundError:
        return fallback
    except Exception as exc:
        st.warning(f"Unable to read Streamlit Secrets ({type(exc).__name__}). Check TOML formatting.")
        return fallback
    return str(value).strip() if value is not None else fallback


def main() -> None:
    st.set_page_config(page_title="Flight Delay Intelligence", page_icon="✈️", layout="wide")
    st.title("Flight Delay Intelligence")
    st.caption("Flight prediction · Historical delay patterns · Airport weather")

    prediction_tab, historical_tab, weather_tab = st.tabs(
        ["Flight Prediction", "Historical Delay Analysis", "Airport Weather"]
    )

    with prediction_tab:
        # Streamlit columns appear side by side on desktop and stack on narrow screens.
        find_col, model_col = st.columns([1.12, 1], gap="large")

        with find_col:
            st.subheader("Find a flight")
            st.caption("Search for a flight and select its row to pre-fill prediction inputs.")
            airport_codes = list(AIRPORTS)
            with st.form("flight_search_form"):
                c1, c2 = st.columns(2)
                with c1:
                    origin = st.selectbox(
                        "Origin airport", airport_codes, index=airport_codes.index("JFK"),
                        format_func=lambda code: f"{code} — {AIRPORTS[code][0]}",
                    )
                with c2:
                    destination = st.selectbox(
                        "Destination airport", airport_codes, index=airport_codes.index("LAX"),
                        format_func=lambda code: f"{code} — {AIRPORTS[code][0]}",
                    )
                c3, c4 = st.columns(2)
                with c3:
                    selected_date = st.date_input(
                        "Departure date", value=date.today(), min_value=date(2020, 1, 1),
                        max_value=date.today() + timedelta(days=15),
                    )
                with c4:
                    flight_iata = st.text_input("Flight number (optional)", placeholder="e.g. AA100").strip()
                with st.expander("Search options"):
                    paid_date_filter = st.checkbox(
                        "Use Aviationstack flight_date filter (paid plan only)", value=False,
                        help="Free-plan results are filtered locally and may not include your selected date.",
                    )
                search = st.form_submit_button("Search live flights", type="primary", use_container_width=True)
            if search:
                if origin == destination:
                    st.error("Origin and destination must be different airports.")
                else:
                    st.session_state["query"] = (
                        origin, destination, selected_date, flight_iata, paid_date_filter
                    )
                    st.session_state.pop("chosen_flight", None)
                    st.session_state.pop("confirmed_flight_query", None)

            if "query" not in st.session_state:
                st.info("Search for a flight, or use manual entry on the right.")
            else:
                origin, destination, selected_date, flight_iata, paid_date_filter = st.session_state["query"]
                if origin != destination:
                    st.divider()
                    render_flights(
                        aviationstack_key(), flight_iata, origin, destination,
                        selected_date, paid_date_filter,
                    )

        with model_col:
            st.subheader("Model Predictions")
            st.caption("Predict using a selected flight or manually entered schedule information.")
            if "query" not in st.session_state:
                st.info("Start by searching for a flight on the left. Manual mode is also available after a route search.")
            else:
                origin, destination, selected_date, _, _ = st.session_state["query"]
                if origin != destination:
                    st.caption(
                        "Cancellation and delay-classification probability models will be connected "
                        "after their .joblib pipelines and JSON schemas are verified. "
                        "The current Ridge model predicts conditional delay minutes only."
                    )
                    render_prediction(origin, destination, selected_date)

    with historical_tab:
        render_historical()

    with weather_tab:
        st.subheader("Airport Weather")
        st.caption("Hourly forecasts from Open-Meteo; forecast dates only.")
        weather_airports = list(AIRPORTS)
        default_origin, default_dest = ("JFK", "LAX")
        if "query" in st.session_state:
            default_origin, default_dest = st.session_state["query"][:2]
        left, right = st.columns(2)
        with left:
            weather_origin = st.selectbox(
                "Departure airport", weather_airports,
                index=weather_airports.index(default_origin), key="weather_origin",
            )
        with right:
            weather_dest = st.selectbox(
                "Arrival airport", weather_airports,
                index=weather_airports.index(default_dest), key="weather_dest",
            )
        weather_date = st.date_input(
            "Weather forecast date", value=date.today(),
            min_value=date.today(), max_value=date.today() + timedelta(days=15),
            key="weather_date",
        )
        st.markdown("---")
        render_weather(weather_origin, weather_date)
        st.markdown("---")
        render_weather(weather_dest, weather_date)
        st.caption("Forecast data are estimates from Open-Meteo, not measured airport observations.")


if __name__ == "__main__":
    main()

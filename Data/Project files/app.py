"""
Streamlit app: flight disruption check.

Run:  streamlit run app.py

Layer 1 (historical ML)  : cancellation probability, delay >= 15 min probability, median and
                           80th-percentile delay minutes if delayed.
Layer 2 (live, rules)    : current FAA NAS status / ATCSCC information and severe-weather checks.
The two layers are shown separately on purpose.
"""

from __future__ import annotations

import json
from datetime import date, datetime, timedelta, timezone

import joblib
import numpy as np
import pandas as pd
import streamlit as st

import flight_common as fc
import live_checks as lc

st.set_page_config(page_title="Flight disruption check", page_icon="✈️", layout="wide")

DOW = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]


# =====================================================================================
# Loading saved artifacts
# =====================================================================================
@st.cache_resource(show_spinner="Loading models...")
def load_artifacts():
    d = fc.ARTIFACT_DIR
    needed = ["model_metadata.json", "production_cancel.joblib", "production_delay.joblib",
              "production_minutes_p50.joblib", "production_minutes_p80.joblib",
              "explain_tree_cancel.joblib", "explain_tree_delay.joblib"]
    missing = [n for n in needed if not (d / n).exists()]
    if missing:
        return None, missing
    art = {"meta": json.loads((d / "model_metadata.json").read_text(encoding="utf-8"))}
    for key in ("cancel", "delay"):
        art[key] = joblib.load(d / f"production_{key}.joblib")
        art[f"explain_{key}"] = joblib.load(d / f"explain_tree_{key}.joblib")
    art["p50"] = joblib.load(d / "production_minutes_p50.joblib")
    art["p80"] = joblib.load(d / "production_minutes_p80.joblib")
    return art, []


@st.cache_data(show_spinner=False)
def load_schedule():
    if not fc.SCHEDULE_FILE.exists():
        return None, {}
    sched = pd.read_csv(fc.SCHEDULE_FILE)
    meta_path = fc.ARTIFACT_DIR / "schedule_meta.json"
    meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
    return sched, meta


# =====================================================================================
# Cached live calls (the functions record their own retrieval time)
# =====================================================================================
@st.cache_data(ttl=300, show_spinner=False)
def _cached_faa_ok():
    res = lc.fetch_faa_airport_status()
    return res if res.get("ok") else None


def cached_faa():
    res = _cached_faa_ok()
    return res if res is not None else lc.fetch_faa_airport_status()


@st.cache_data(ttl=300, show_spinner=False)
def _cached_nas_page_ok():
    res = lc.fetch_nas_page_sections()
    return res if res.get("ok") else None


def cached_nas_page():
    res = _cached_nas_page_ok()
    return res if res is not None else lc.fetch_nas_page_sections()


@st.cache_data(ttl=600, show_spinner=False)
def cached_nws(airport, start, end):
    return lc.fetch_nws_alerts(airport, start, end)


@st.cache_data(ttl=900, show_spinner=False)
def cached_hazards(airport, when):
    return lc.fetch_forecast_hazards(airport, when)


@st.cache_data(ttl=900, show_spinner=False)
def cached_model_weather(origin, dest, dep_utc, arr_utc):
    return lc.fetch_model_weather(origin, dest, dep_utc, arr_utc)


# =====================================================================================
# Schedule lookup
# =====================================================================================
def find_legs(sched: pd.DataFrame, carrier: str, number: int, travel_date: date):
    rows = sched[(sched["OP_UNIQUE_CARRIER"] == carrier) & (sched["OP_CARRIER_FL_NUM"] == number)]
    if rows.empty:
        return rows, "none"
    same_day = rows[rows["dow"] == travel_date.weekday()]
    note = "weekday"
    if same_day.empty:
        same_day, note = rows, "other_weekday"
    best = (same_day.sort_values(["times_seen", "last_seen"], ascending=False)
                    .drop_duplicates(["ORIGIN", "DEST"]).reset_index(drop=True))
    return best, note


def leg_label(r) -> str:
    return (f"{r['OP_UNIQUE_CARRIER']}{int(r['OP_CARRIER_FL_NUM'])}: {r['ORIGIN']} → {r['DEST']}  |  "
            f"departs {fc.fmt_clock(r['DEP_MINUTES'])}, arrives {fc.fmt_clock(r['ARR_MINUTES'])} (local times)")


# =====================================================================================
# Small display helpers
# =====================================================================================
def pct(p: float) -> str:
    return f"{p * 100:.1f}%" if p >= 0.0095 else f"{p * 100:.2f}%"


def link_table(rows):
    df = pd.DataFrame(rows, columns=["Source", "Status", "Retrieved (UTC)", "Link"])
    st.dataframe(df, hide_index=True, use_container_width=True,
                 column_config={"Link": st.column_config.LinkColumn("Link")})


def events_table(events):
    if not events:
        return
    st.dataframe(pd.DataFrame([{"Airport": e["airport"], "Type": e["type"].replace("_", " ").title(),
                                "Reason": e["reason"], "Details": e["detail"]} for e in events]),
                 hide_index=True, use_container_width=True)


# =====================================================================================
# Page
# =====================================================================================
st.title("✈️ Flight disruption check")
st.caption("A student machine-learning project (DATS 6202). Not an official source: always confirm "
           "with your airline and the FAA.")

art, missing = load_artifacts()
if art is None:
    st.error("Model files were not found. Run `python train_models.py` first, then restart the app.")
    st.write("Missing:", ", ".join(missing))
    st.stop()
meta = art["meta"]
sched, sched_meta = load_schedule()

with st.sidebar:
    st.header("About the models")
    st.write(f"**Trained on:** {meta['train_date_range'][0]} to {meta['train_date_range'][1]}")
    st.write(f"**Tested on:** {meta['test_date_range'][0]} to {meta['test_date_range'][1]}")
    st.write(f"**Source file:** {meta['source_file']} ({meta['n_rows_total']:,} flights)")
    for key in ("cancel", "delay"):
        t = meta["tasks"][key]
        st.write(f"**{t['label']}:** {t['selected_model']}")
    if sched_meta:
        st.write(f"**Schedule data through:** {sched_meta['latest_data_date']}")
        if sched_meta.get("is_sample"):
            st.warning("Schedule lookup was built from the 3% sample. Most flights will not be found. "
                       "Run build_schedule.py on the full files.")
    if st.button("Refresh live data"):
        st.cache_data.clear()
        st.rerun()

# ----------------------------- inputs -----------------------------
st.subheader("1. Find your flight")
today = datetime.now(timezone.utc).date()
with st.form("search"):
    c1, c2, c3 = st.columns(3)
    carriers = sorted(sched["OP_UNIQUE_CARRIER"].unique()) if sched is not None else []
    carrier = (c1.selectbox("Carrier code", carriers) if carriers
               else c1.text_input("Carrier code (e.g. DL)")).strip().upper()
    number_text = c2.text_input("Flight number (digits only)", value="")
    travel_date = c3.date_input("Travel date", value=today + timedelta(days=1),
                                min_value=today - timedelta(days=7), max_value=today + timedelta(days=15))
    found = st.form_submit_button("Find flight legs")

if found:
    st.session_state.pop("result", None)
    if not number_text.strip().isdigit():
        st.session_state["legs"] = None
        st.warning("Enter the flight number as digits only, for example 1234.")
    elif sched is None:
        st.session_state["legs"] = None
        st.warning("No schedule table yet. Run build_schedule.py, or use manual entry below.")
    else:
        legs, how = find_legs(sched, carrier, int(number_text), travel_date)
        st.session_state["legs"], st.session_state["how"] = legs, how
        st.session_state["travel_date"], st.session_state["carrier"] = travel_date, carrier

with st.expander("My flight is not listed: enter the details manually"):
    m1, m2, m3, m4 = st.columns(4)
    m_carrier = m1.text_input("Carrier", value=carrier if carrier else "").strip().upper()
    m_origin = m2.selectbox("Origin", sorted(fc.AIRPORTS), key="m_origin")
    m_dest = m3.selectbox("Destination", sorted(fc.AIRPORTS), index=1, key="m_dest")
    m_time = m4.time_input("Scheduled departure (origin local time)", value=datetime(2000, 1, 1, 12, 0).time())
    if st.button("Use these details"):
        if m_origin == m_dest or not m_carrier:
            st.warning("Choose different origin and destination airports and enter a carrier.")
        else:
            dep_min = m_time.hour * 60 + m_time.minute
            dep = fc.departure_utc(m_origin, travel_date, dep_min)
            dist = fc.distance_miles(m_origin, m_dest)
            elapsed = round(dist / 8.0 + 30)           # rough block time (~480 mph + 30 min), approximation
            arr = fc.arrival_utc(dep, elapsed)
            st.session_state["legs"] = pd.DataFrame([{
                "OP_UNIQUE_CARRIER": m_carrier, "OP_CARRIER_FL_NUM": 0, "ORIGIN": m_origin, "DEST": m_dest,
                "DEP_MINUTES": dep_min, "ARR_MINUTES": fc.local_minutes(m_dest, arr),
                "CRS_ELAPSED_TIME": elapsed, "DISTANCE": round(dist), "times_seen": 0}])
            st.session_state.update(how="manual", travel_date=travel_date, carrier=m_carrier)
            st.session_state.pop("result", None)

legs = st.session_state.get("legs")
if legs is not None and len(legs) == 0:
    st.warning("No matching flight was found in the schedule table. Check the carrier and number, "
               "or enter the details manually.")
if legs is None or len(legs) == 0:
    st.stop()

how = st.session_state.get("how")
if how == "other_weekday":
    st.info("This flight was not seen on that weekday recently; showing its schedule on other days.")
if how == "manual":
    st.info("Manual entry: flight time is estimated from distance, so treat the results as approximate.")
elif sched_meta:
    st.caption(f"Schedule inferred from flights through {sched_meta['latest_data_date']}. "
               "Airlines change schedules, so confirm the times with your airline.")

st.subheader("2. Choose the leg")
leg_options = {leg_label(r): i for i, r in legs.iterrows()}
choice = st.selectbox("Matching legs", list(leg_options))
leg = legs.iloc[leg_options[choice]]
run = st.button("Run disruption check", type="primary")
if run:
    st.session_state["result"] = (leg.to_dict(), st.session_state["travel_date"])
if "result" not in st.session_state:
    st.stop()

leg, travel_date = st.session_state["result"]
origin, dest, carrier = leg["ORIGIN"], leg["DEST"], leg["OP_UNIQUE_CARRIER"]
dep_utc = fc.departure_utc(origin, travel_date, int(leg["DEP_MINUTES"]))
arr_utc = fc.arrival_utc(dep_utc, leg["CRS_ELAPSED_TIME"])
hours_ahead = (dep_utc - datetime.now(timezone.utc)).total_seconds() / 3600

st.divider()
st.header(f"{carrier}{int(leg['OP_CARRIER_FL_NUM']) or ''}  {fc.airport_label(origin)} → {fc.airport_label(dest)}")
st.caption(f"{travel_date:%A %b %d, %Y} | scheduled departure {lc.iso(dep_utc)} | scheduled arrival {lc.iso(arr_utc)}")
if hours_ahead < 0:
    st.warning("This departure time has already passed. Results are for illustration only.")
elif hours_ahead < 24:
    st.warning(f"This flight departs in {hours_ahead:.0f} hours. The historical models are built for "
               "predictions made at least 24 hours ahead, so rely on live conditions and your airline.")

# ----------------------------- gather everything -----------------------------
with st.spinner("Checking models, FAA status and weather..."):
    wx = cached_model_weather(origin, dest, dep_utc, arr_utc)
    X = fc.build_serving_row(carrier, origin, dest, travel_date, int(leg["DEP_MINUTES"]),
                             int(leg["ARR_MINUTES"]), leg["CRS_ELAPSED_TIME"], leg["DISTANCE"], wx["features"])
    p_cancel = float(art["cancel"].predict_proba(X)[0, 1])
    p_delay = float(art["delay"].predict_proba(X)[0, 1])
    p50 = max(15.0, float(art["p50"].predict(X)[0]))
    p80 = max(p50, float(art["p80"].predict(X)[0]))

    faa, page = cached_faa(), cached_nas_page()
    ev = lc.evaluate_faa(faa, origin, dest)
    win = timedelta(hours=lc.HAZARD_WINDOW_HOURS)
    nws = {origin: cached_nws(origin, dep_utc - win, dep_utc + win),
           dest: cached_nws(dest, arr_utc - win, arr_utc + win)}
    haz = {origin: cached_hazards(origin, dep_utc), dest: cached_hazards(dest, arr_utc)}

weather_alert_now = any(a["overlaps"] is not False for r in nws.values() for a in r["alerts"])
hazard_flag = any(r["flags"] for r in haz.values())

# ----------------------------- live banner first -----------------------------
if ev["event_present"] or weather_alert_now or hazard_flag:
    st.error("**Live operational or weather conditions were found for this trip. Current conditions may be "
             "more relevant than the historical prediction below. Check the FAA and your airline first.**")
elif not (faa["ok"] and nws[origin]["ok"] and nws[dest]["ok"]):
    st.warning("Some live checks could not be completed. This does not mean operations are normal.")

# ----------------------------- layer 1 -----------------------------
st.subheader("Historical prediction (machine learning)")
st.caption("Based on patterns in past flights plus the weather forecast. It does not know about today's FAA "
           "programs or breaking events.")
t_c, t_d = meta["tasks"]["cancel"], meta["tasks"]["delay"]
c1, c2, c3, c4 = st.columns(4)
c1.metric("Cancellation probability", pct(p_cancel))
c1.caption(f"Risk band: **{fc.risk_band(p_cancel, t_c['risk_thresholds'])}** "
           f"(typical rate {pct(t_c['train_positive_rate'])})")
c2.metric("Delay of 15+ minutes", pct(p_delay))
c2.caption(f"Risk band: **{fc.risk_band(p_delay, t_d['risk_thresholds'])}** "
           f"(typical rate {pct(t_d['train_positive_rate'])})")
c3.metric("Median delay, if delayed", f"{p50:.0f} min")
c4.metric("80th-percentile delay", f"{p80:.0f} min")
c4.caption("Only 1 in 5 delayed flights is expected to be later than this.")
st.caption("Delay probability applies to flights that are not cancelled or diverted. Delay minutes apply "
           "only if the flight is delayed 15 minutes or more.")

with st.expander("Selected model performance (held-out test dates)", expanded=False):
    st.write(f"Models were trained on **{meta['train_date_range'][0]} to {meta['train_date_range'][1]}** and "
             f"tested on **{meta['test_date_range'][0]} to {meta['test_date_range'][1]}** "
             "(a date-based split, so no date appears in both).")
    for key, t in (("cancel", t_c), ("delay", t_d)):
        st.markdown(f"**{t['label']}** | selected: **{t['selected_model']}** (best date-fold cross-validation PR AUC)")
        rows = []
        for name, m in t["test_metrics"].items():
            rows.append({"Model": name + (" ✓" if name == t["selected_model"] else ""),
                         "PR AUC": round(m["PR_AUC"], 3), "ROC AUC": round(m["ROC_AUC"], 3),
                         "Brier": round(m["Brier"], 4), "Log loss": round(m["LogLoss"], 4),
                         "Calibration error": round(m["ECE"], 4)})
        st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)
        st.caption(f"No-skill reference: PR AUC = {t['test_positive_rate']:.3f} (the base rate), Brier "
                   f"{next(iter(t['test_metrics'].values()))['Brier_base_rate_only']:.4f}, log loss "
                   f"{next(iter(t['test_metrics'].values()))['LogLoss_base_rate_only']:.4f}.")
        png = fc.ARTIFACT_DIR / f"calibration_{key}.png"
        if png.exists():
            st.image(str(png))
    mm = meta["tasks"]["minutes"]["metrics"]
    st.markdown("**Delay minutes (flights delayed 15+ min)**")
    st.write(f"Median model error (MAE) {mm['p50']['MAE']:.1f} min vs {mm['baseline_train_median_MAE']:.1f} min "
             f"for always guessing the historical median. The 80th-percentile estimate was at or above the actual "
             f"delay for {mm['p80']['coverage']:.0%} of test flights (target 80%).")
    st.caption("Small improvements over the baseline are normal: schedule and weather explain little of "
               "how long a delay lasts.")

with st.expander("Simplified decision explanation", expanded=False):
    st.caption("A shallow decision tree (depth 3) trained on the same data. It illustrates the kind of "
               "reasoning in the data and is NOT the production model that produced the numbers above.")
    for key, t in (("cancel", t_c), ("delay", t_d)):
        steps, rate, n = fc.explain_path(art[f"explain_{key}"], X)
        st.markdown(f"**{t['label']}**")
        st.markdown("\n".join(f"{i + 1}. {s}" for i, s in enumerate(steps)))
        st.write(f"→ Among **{n:,}** similar flights in the training data, **{pct(rate)}** had this outcome.")

# ----------------------------- layer 2 -----------------------------
st.subheader("Current FAA operational status (live, rules-based)")
st.caption("Checked separately from the machine-learning prediction.")
if not faa["ok"]:
    st.error(f"The FAA airport status feed could not be read ({faa['error']}). This does not mean operations "
             "are normal. Check the FAA NAS Status site directly.")
else:
    st.write(f"FAA feed updated: **{faa['feed_update_time'] or 'time not given'}** | "
             f"{ev['total_qualifying_events']} qualifying events nationwide "
             "(closures, ground stops, ground delay programs, arrival/departure delays).")
    for ap, evs in ((origin, ev["origin_events"]), (dest, ev["dest_events"])):
        if evs:
            st.warning(f"Active FAA event(s) at **{fc.airport_label(ap)}**")
            events_table(evs)
    for r in ev["regions"]:
        if r["regional_disruption"]:
            st.error(f"**Regional disruption: {r['region']}.** {r['count']} airports in this region have active "
                     f"FAA events ({', '.join(r['airports_with_events'])}). Flights in this region may be delayed. "
                     "Refer to the FAA for more details.")
        elif r["count"] == 1:
            st.info(f"{r['region']} region: 1 airport with an active FAA event "
                    f"({r['airports_with_events'][0]}); the regional rule needs {lc.REGION_MIN_AIRPORTS}.")
    if ev["national_disruption"]:
        st.error(f"**Widespread disruption:** {len(ev['severe_airports'])} of the {len(fc.AIRPORTS)} monitored airports "
                 f"have a ground stop or closure ({', '.join(ev['severe_airports'])}).")
    if not ev["event_present"]:
        st.success(f"No qualifying FAA event was found for {origin}, {dest} or their regions at "
                   f"{faa['retrieved_utc']}. **This is not proof of normal operations**: the feed can lag, and "
                   "individual flights can be delayed without an airport-level program.")

st.markdown("**En-route events and ATCSCC announcements**")
for title, sec in (("Active en-route events", page["en_route"]), ("ATCSCC announcements", page["atcscc"])):
    if sec["status"] == "events":
        st.warning(f"{title}: present")
        st.text("\n".join(sec["lines"]))
    elif sec["status"] == "none_reported":
        st.write(f"{title}: none listed on the page (not proof of normal operations).")
    else:
        st.write(f"{title}: **could not be read automatically**. Open the NAS Status site to check.")

with st.expander("How the FAA rules work"):
    st.write(f"- Qualifying events: {', '.join(t.replace('_', ' ').title() for t in sorted(lc.QUALIFYING_FAA_TYPES))}.")
    st.write(f"- **Regional disruption:** at least {lc.REGION_MIN_AIRPORTS} of the mapped airports in the flight's "
             "origin or destination region have a qualifying event. FAA events at airports outside the 25 "
             "mapped airports do not count.")
    st.write(f"- **Widespread disruption:** at least {lc.NATIONAL_MIN_AIRPORTS} mapped airports have a ground stop or closure.")
    st.write("- Region mapping:")
    st.dataframe(pd.DataFrame([{"Region": r, "Airports": ", ".join(a for a in codes)}
                               for r, codes in fc.REGIONS.items()]), hide_index=True, use_container_width=True)

st.subheader("Current weather checks (live)")
for ap, when_label in ((origin, "departure"), (dest, "arrival")):
    st.markdown(f"**{fc.airport_label(ap)}** around scheduled {when_label}")
    r, h = nws[ap], haz[ap]
    if not r["ok"]:
        st.write(f"NWS alerts could not be retrieved ({r['error']}). This does not mean the weather is calm.")
    elif r["alerts"]:
        for a in r["alerts"]:
            (st.error if a["overlaps"] is not False else st.warning)(
                f"**{a['event']}** ({a['category']}): {a['timing']}. {a['start']} to {a['end'] or 'end not given'}. "
                f"{a['headline']}")
    else:
        st.write("No flight-relevant NWS alerts are active for this airport right now "
                 "(hurricane, blizzard/winter storm, severe thunderstorm/tornado, high wind, flooding, low visibility).")
    if not h["ok"]:
        st.write(f"Forecast hazard check could not be retrieved ({h['error']}).")
    elif h["flags"]:
        st.warning("Forecast hazards: " + "; ".join(f"{f['hazard']} ({f['value']}, rule {f['rule']})" for f in h["flags"]))
    else:
        st.write(f"No forecast hazard thresholds exceeded within {lc.HAZARD_WINDOW_HOURS} hours of the scheduled time.")
st.caption("Rare events such as hurricanes have too few examples in two years of data for the ML model to learn, "
           "so they are handled by these live alerts instead.")

with st.expander("Weather inputs used by the model"):
    st.write("Origin weather at the scheduled departure hour and destination weather at the scheduled arrival hour.")
    for side, note in wx["notes"].items():
        st.write(f"- {side.title()}: {note}")
    def us_forecast_conversion(col: str, raw_val):
        if pd.isna(raw_val):
            return None, ""
        v = float(raw_val)
        if "_temperature_2m_" in col:
            return round(v * 9 / 5 + 32, 1), "°F"
        if "_wind_speed_10m_" in col:
            return round(v * 0.621371, 1), "mph"
        if "_snowfall_" in col:
            return round(v / 2.54, 2), "in/h"
        if "_precipitation_" in col:
            return round(v / 25.4, 2), "in/h"
        if "_cloud_cover_" in col:
            return round(v, 1), "%"
        return None, ""

    rows = []
    for c in fc.WEATHER:
        raw_val = X.iloc[0][c]
        us_val, us_unit = us_forecast_conversion(c, raw_val)
        rows.append({
            "Input": fc.FRIENDLY[c][0],
            "Metric System Value": None if pd.isna(raw_val) else round(float(raw_val), 1),
            "Metric System Unit": fc.FRIENDLY[c][1].strip(),
            "USA Value": us_val,
            "USA Unit": us_unit,
        })
    st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)
    if not wx["ok"]:
        st.warning(f"Some forecast inputs were missing ({wx['error'] or 'unavailable for that hour'}); the model "
                   "treats missing values as unknown, so the prediction is less reliable.")

# ----------------------------- sources -----------------------------
st.subheader("Data sources and retrieval times")
def status(ok): return "OK" if ok else "Could not retrieve"
link_table([
    ["FAA NAS Status: airport events", status(faa["ok"]), faa["retrieved_utc"], lc.SOURCES["FAA NAS Status (airport events)"]],
    ["FAA NAS Status: en-route events / ATCSCC announcements", status(page["ok"]), page["retrieved_utc"], lc.NAS_PAGE_URL],
    ["FAA ATCSCC advisories database", "Reference link", "", lc.SOURCES["FAA ATCSCC advisories database"]],
    [f"NWS alerts: {origin}", status(nws[origin]["ok"]), nws[origin]["retrieved_utc"], lc.NWS_URL],
    [f"NWS alerts: {dest}", status(nws[dest]["ok"]), nws[dest]["retrieved_utc"], lc.NWS_URL],
    ["National Hurricane Center", "Reference link", "", lc.SOURCES["National Hurricane Center"]],
    ["Open-Meteo forecast hazards", status(haz[origin]["ok"] and haz[dest]["ok"]), haz[origin]["retrieved_utc"], lc.OPEN_METEO_FORECAST],
    ["Open-Meteo model inputs (previous runs)", status(wx["ok"]), wx["retrieved_utc"], lc.OPEN_METEO_PREV],
])
st.caption("Weather data by Open-Meteo.com (CC BY 4.0). FAA and NWS data are US government sources.")

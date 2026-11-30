import os
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Steel Plant Energy Monitor", layout="wide")
st.title("Steel Plant Energy Monitor")

COLS = [
    "date",
    "usage",
    "lag_kvarh",
    "lead_kvarh",
    "co2",
    "lag_pf",
    "lead_pf",
    "nsm",
    "weekstatus",
    "day",
    "load_type",
]

DEFAULT_PATH = "/content/Steel_industry_data.csv"


@st.cache_data
def load_data(source) -> pd.DataFrame:
    df = pd.read_csv(source)
    df.columns = COLS
    df["date"] = pd.to_datetime(df["date"], format="%d/%m/%Y %H:%M", errors="coerce")
    df = df.dropna(subset=["date"]).sort_values("date").reset_index(drop=True)

    df["is_weekend"] = (df["weekstatus"] == "Weekend").astype(int)
    grouped_usage = df.groupby(["is_weekend", "nsm"])["usage"]
    med = grouped_usage.transform("median")
    mad = grouped_usage.transform(lambda s: (s - s.median()).abs().median()).clip(lower=3.0)

    # MAD ~= 0.6745 * sigma for normal data, so sigma_hat = MAD / 0.6745
    df["rz"] = 0.6745 * (df["usage"] - med) / mad
    return df


uploaded_file = st.sidebar.file_uploader("Upload Steel_industry_data.csv", type="csv")
data_source = uploaded_file if uploaded_file is not None else (DEFAULT_PATH if os.path.exists(DEFAULT_PATH) else None)

if data_source is None:
    st.info("Upload Steel_industry_data.csv in the sidebar to begin.")
    st.stop()

df = load_data(data_source)
if df.empty:
    st.warning("The loaded dataset has no valid rows.")
    st.stop()

idle_cut = st.sidebar.slider("Idle / running cutoff (kWh)", min_value=5, max_value=30, value=18)
z_cut = st.sidebar.slider("Anomaly threshold (robust z)", min_value=4.0, max_value=15.0, value=8.0)
pf_target = st.sidebar.slider("Power factor target (%)", min_value=80, max_value=100, value=90)

lo, hi = df["date"].min().date(), df["date"].max().date()
picked_dates = st.sidebar.date_input("Date range", value=(lo, hi), min_value=lo, max_value=hi)

if isinstance(picked_dates, tuple):
    if len(picked_dates) == 2:
        start_date, end_date = picked_dates
    elif len(picked_dates) == 1:
        start_date = end_date = picked_dates[0]
    else:
        start_date, end_date = lo, hi
else:
    start_date = end_date = picked_dates

if start_date > end_date:
    start_date, end_date = end_date, start_date

mask = (df["date"].dt.date >= start_date) & (df["date"].dt.date <= end_date)
view = df.loc[mask].copy()

if view.empty:
    st.warning("No records match the selected date range. Widen the date filter to view metrics.")
    st.stop()

view["state"] = np.where(view["usage"] < idle_cut, "idle", "running")

total = float(view["usage"].sum())
idle_kwh = float(view.loc[view["state"] == "idle", "usage"].sum())
max_kwh = float(view.loc[view["load_type"] == "Maximum_Load", "usage"].sum())

running = view[view["state"] == "running"]
low_pf = float((running["lag_pf"] < pf_target).mean()) if not running.empty else 0.0

flags = view[view["rz"].abs() > z_cut].copy()

c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("Total energy (kWh)", f"{total:,.0f}")
c2.metric("Idle share of energy", f"{idle_kwh / total * 100:.1f}%" if total > 0 else "n/a")
c3.metric("Maximum-band share", f"{max_kwh / total * 100:.1f}%" if total > 0 else "n/a")
c4.metric("Running with low PF", f"{low_pf * 100:.0f}%" if not running.empty else "n/a")
c5.metric("Anomalous readings", f"{len(flags)}")

st.subheader("Usage over time")
daily = view.set_index("date")["usage"].resample("D").sum()
st.line_chart(daily)

left, right = st.columns(2)
with left:
    st.subheader("Average usage by hour")
    hourly = (
        view.assign(hour=view["date"].dt.hour)
        .groupby(["hour", "weekstatus"])["usage"]
        .mean()
        .unstack()
    )
    st.line_chart(hourly)

with right:
    st.subheader("Energy by tariff band and state")
    band = view.groupby(["load_type", "state"])["usage"].sum().unstack(fill_value=0.0)
    st.bar_chart(band)

st.subheader("CO2 scenario: cut idle consumption")
cut_pct = st.slider("Idle energy reduction (%)", min_value=0, max_value=100, value=25)
saved_kwh = idle_kwh * (cut_pct / 100.0)
co2_factor = float(view["co2"].sum() / total) if total > 0 else 0.0
saved_co2 = saved_kwh * co2_factor

st.write(
    f"Energy saved: {saved_kwh:,.0f} kWh, estimated CO2 avoided: {saved_co2:,.2f} tCO2 "
    f"at {co2_factor * 1000:.3f} kg CO2 per kWh."
)

st.subheader("Flagged readings")
if flags.empty:
    st.info("No readings exceed the selected anomaly threshold in this date window.")
else:
    sorted_flags = (
        flags.assign(_abs_rz=flags["rz"].abs())
        .sort_values("_abs_rz", ascending=False)
        .drop(columns="_abs_rz")
    )
    st.dataframe(
        sorted_flags[["date", "usage", "rz", "load_type", "lag_pf", "co2"]].head(200),
        width="stretch",
    )

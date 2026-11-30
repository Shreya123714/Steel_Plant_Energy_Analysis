import os

import numpy as np
import pandas as pd
import streamlit as st


st.set_page_config(
    page_title="Steel Plant Energy Monitor",
    page_icon="⚡",
    layout="wide",
)

st.title("Steel Plant Energy Monitor")
st.caption(
    "Explore electricity-use patterns, indicative tariff opportunities, "
    "power-factor readings and unusual consumption observations."
)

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

NUMERIC_COLS = [
    "usage",
    "lag_kvarh",
    "lead_kvarh",
    "co2",
    "lag_pf",
    "lead_pf",
    "nsm",
]

DEFAULT_PATH = "/content/Steel_industry_data.csv"

# Illustrative relative tariff rates used in the notebook.
# These are cost-index weights, not actual electricity prices.
TARIFF_RATE = {
    "Light_Load": 1.0,
    "Medium_Load": 1.5,
    "Maximum_Load": 2.0,
}


@st.cache_data(show_spinner="Loading and validating dataset...")
def load_data(source) -> pd.DataFrame:
    """Load the 11-column source dataset and prepare dashboard features."""
    raw = pd.read_csv(source)

    if len(raw.columns) != len(COLS):
        raise ValueError(
            f"Expected {len(COLS)} columns, but found {len(raw.columns)}. "
            "Please upload the Steel Industry dataset with its original "
            "11-column structure."
        )

    df = raw.copy()
    df.columns = COLS

    df["date"] = pd.to_datetime(
        df["date"],
        format="%d/%m/%Y %H:%M",
        errors="coerce",
    )

    for col in NUMERIC_COLS:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    # Match the timestamp convention used in the analysis notebook.
    midnight_reading = df["nsm"].eq(0) & df["date"].notna()
    df.loc[midnight_reading, "date"] += pd.Timedelta(days=1)

    df["weekstatus"] = df["weekstatus"].astype("string").str.strip()
    df["load_type"] = df["load_type"].astype("string").str.strip()
    df["day"] = df["day"].astype("string").str.strip()

    # A valid timestamp and energy reading are required for energy metrics.
    df = df.dropna(subset=["date", "usage"]).copy()
    df = df.sort_values("date").reset_index(drop=True)

    if df.empty:
        return df

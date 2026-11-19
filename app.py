"""Cmd to run this script: streamlit run app.py"""
# Imports
from pathlib import Path
import pandas as pd
import plotly.express as px
import streamlit as st


## Page setup
st.set_page_config(page_title="Delaney Molecular Solubility Explorer", layout="wide")

st.html("""
<style>
[data-testid="stMainBlockContainer"] {
    padding-top: 2rem !important;
}
</style>
""")

st.title("Delaney Molecular Solubility Explorer")
st.caption("Aqueous solubility (ESOL) analysis of 1,128 drug-like chemical compounds.")


## Data loading
@st.cache_data
def load_data():
    path = Path(__file__).with_name("delaney-processed.csv")
    df = pd.read_csv(path)
    # Simplify key column names for readability
    df = df.rename(columns={
        "ESOL predicted log solubility in mols per litre": "predicted_solubility",
        "measured log solubility in mols per litre": "measured_solubility",
        "Molecular Weight": "molecular_weight",
        "Number of Rings": "rings",
        "Number of H-Bond Donors": "h_bond_donors",
        "Number of Rotatable Bonds": "rotatable_bonds",
        "Polar Surface Area": "polar_surface_area"
    })
    return df


df = load_data()


## Input widgets (sidebar)
st.sidebar.header("Filter Compounds")

# Search filter by compound name
search_query = st.sidebar.text_input("Search Compound Name", placeholder="e.g. aspirin, citral")

# Molecular weight slider
min_mw = float(df["molecular_weight"].min())
max_mw = float(df["molecular_weight"].max())
mw_range = st.sidebar.slider(
    "Molecular Weight (g/mol)",
    min_value=round(min_mw),
    max_value=round(max_mw),
    value=(round(min_mw), round(max_mw)),
)

# Number of rings filter
unique_rings = sorted(df["rings"].unique())
selected_rings = st.sidebar.multiselect(
    "Number of Rings",
    options=unique_rings,
    default=unique_rings,
)


## Data filtering
filtered = df[
    df["molecular_weight"].between(mw_range[0], mw_range[1])
    & df["rings"].isin(selected_rings)
]

if search_query:
    filtered = filtered[filtered["Compound ID"].str.contains(search_query, case=False, na=False)]

if filtered.empty:
    st.warning("No compounds match the selected filter criteria. Adjust your filters on the sidebar.")
    st.stop()


## Overview Metrics
st.subheader("Overview")

# Calculate model fit metrics
corr = filtered["measured_solubility"].corr(filtered["predicted_solubility"])
r_squared = (corr ** 2) if pd.notnull(corr) else 0.0

col_count, col_mw, col_sol, col_r2 = st.columns(4)
col_count.metric("Compounds Selected", f"{len(filtered):,}")
col_mw.metric("Avg. Molecular Weight", f"{filtered['molecular_weight'].mean():.1f} g/mol")
col_sol.metric("Avg. Measured Solubility", f"{filtered['measured_solubility'].mean():.2f} log mol/L")
col_r2.metric("Model Correlation (R²)", f"{r_squared:.3f}")


## Charts (2 Key Visualizations)
st.subheader("Solubility Insights")

# Chart 1: Measured vs Predicted Solubility (ESOL Model Accuracy)
scatter_accuracy = px.scatter(
    filtered,
    x="measured_solubility",
    y="predicted_solubility",
    color="molecular_weight",
    color_continuous_scale="Viridis",
    title="1. Measured vs. Predicted Solubility (Model Fit)",
    labels={
        "measured_solubility": "Measured Log Solubility (mol/L)",
        "predicted_solubility": "ESOL Predicted Log Solubility (mol/L)",
        "molecular_weight": "MW (g/mol)"
    },
    hover_name="Compound ID",
    hover_data=["rings", "h_bond_donors"],
)

# Add reference y = x diagonal line representing perfect prediction
min_val = min(filtered["measured_solubility"].min(), filtered["predicted_solubility"].min())
max_val = max(filtered["measured_solubility"].max(), filtered["predicted_solubility"].max())
scatter_accuracy.add_shape(
    type="line",
    line=dict(dash="dash", color="rgba(255, 255, 255, 0.4)", width=2),
    x0=min_val, y0=min_val,
    x1=max_val, y1=max_val
)

# Chart 2: Molecular Weight vs Measured Solubility
scatter_structure = px.scatter(
    filtered,
    x="molecular_weight",
    y="measured_solubility",
    color="rings",
    color_continuous_scale="Plasma",
    title="2. Molecular Weight vs. Solubility",
    labels={
        "molecular_weight": "Molecular Weight (g/mol)",
        "measured_solubility": "Measured Log Solubility (mol/L)",
        "rings": "Rings"
    },
    hover_name="Compound ID",
    hover_data=["h_bond_donors", "rotatable_bonds"],
)

# Layout adjustments for both charts
for chart in [scatter_accuracy, scatter_structure]:
    chart.update_layout(
        height=420,
        margin=dict(l=20, r=20, t=60, b=40),
    )

left, right = st.columns(2)
left.plotly_chart(scatter_accuracy, width="stretch")
right.plotly_chart(scatter_structure, width="stretch")


## Compound Data Table
with st.expander("📋 View Filtered Compound Dataset", expanded=False):
    st.dataframe(
        filtered[[
            "Compound ID",
            "measured_solubility",
            "predicted_solubility",
            "molecular_weight",
            "rings",
            "h_bond_donors",
            "smiles"
        ]],
        width="stretch",
        hide_index=True
    )

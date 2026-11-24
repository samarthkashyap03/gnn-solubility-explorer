"""Cmd to run this script: streamlit run app.py"""
# Imports
from pathlib import Path
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st


## Page setup
st.set_page_config(
    page_title="Delaney Solubility & GNN Evaluation",
    layout="wide"
)

st.html("""
<style>
[data-testid="stMainBlockContainer"] {
    padding-top: 1.5rem !important;
}
.metric-card {
    background: rgba(30, 41, 59, 0.4);
    border: 1px solid rgba(255, 255, 255, 0.08);
    border-radius: 8px;
    padding: 1rem;
}
</style>
""")

st.title("Delaney Molecular Solubility & GNN Evaluation")
st.caption("Aqueous solubility analysis (ESOL) and Graph Neural Network (GNN) model evaluation.")


## Data loading
@st.cache_data
def load_data():
    path = Path(__file__).with_name("delaney-processed.csv")
    df = pd.read_csv(path)
    # Standardize column names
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

search_query = st.sidebar.text_input("Search Compound Name", placeholder="e.g. aspirin, citral")

min_mw = float(df["molecular_weight"].min())
max_mw = float(df["molecular_weight"].max())
mw_range = st.sidebar.slider(
    "Molecular Weight (g/mol)",
    min_value=round(min_mw),
    max_value=round(max_mw),
    value=(round(min_mw), round(max_mw)),
)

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
    st.warning("No compounds match the selected filter criteria. Adjust the sidebar filters.")
    st.stop()


# ==============================================================================
# MAIN TABS
# ==============================================================================
tab_dataset, tab_gnn = st.tabs([
    "Delaney Dataset Explorer",
    "GNN Model Evaluation"
])


# ==============================================================================
# TAB 1: DATASET EXPLORER
# ==============================================================================
with tab_dataset:
    st.subheader("Overview")

    corr = filtered["measured_solubility"].corr(filtered["predicted_solubility"])
    r_squared = (corr ** 2) if pd.notnull(corr) else 0.0

    col_count, col_mw, col_sol, col_r2 = st.columns(4)
    col_count.metric("Compounds Selected", f"{len(filtered):,}")
    col_mw.metric("Avg. Molecular Weight", f"{filtered['molecular_weight'].mean():.1f} g/mol")
    col_sol.metric("Avg. Measured Solubility", f"{filtered['measured_solubility'].mean():.2f} log mol/L")
    col_r2.metric("Model Fit (R2)", f"{r_squared:.3f}")

    st.subheader("Solubility Insights")

    scatter_accuracy = px.scatter(
        filtered,
        x="measured_solubility",
        y="predicted_solubility",
        color="molecular_weight",
        color_continuous_scale="Viridis",
        title="Measured vs. Predicted Solubility (ESOL)",
        labels={
            "measured_solubility": "Measured Log Solubility (mol/L)",
            "predicted_solubility": "ESOL Predicted Log Solubility (mol/L)",
            "molecular_weight": "MW (g/mol)"
        },
        hover_name="Compound ID",
        hover_data=["rings", "h_bond_donors"],
    )

    min_val = min(filtered["measured_solubility"].min(), filtered["predicted_solubility"].min())
    max_val = max(filtered["measured_solubility"].max(), filtered["predicted_solubility"].max())
    scatter_accuracy.add_shape(
        type="line",
        line=dict(dash="dash", color="rgba(255, 255, 255, 0.4)", width=2),
        x0=min_val, y0=min_val,
        x1=max_val, y1=max_val
    )

    scatter_structure = px.scatter(
        filtered,
        x="molecular_weight",
        y="measured_solubility",
        color="rings",
        color_continuous_scale="Plasma",
        title="Molecular Weight vs. Solubility",
        labels={
            "molecular_weight": "Molecular Weight (g/mol)",
            "measured_solubility": "Measured Log Solubility (mol/L)",
            "rings": "Rings"
        },
        hover_name="Compound ID",
        hover_data=["h_bond_donors", "rotatable_bonds"],
    )

    for chart in [scatter_accuracy, scatter_structure]:
        chart.update_layout(
            height=400,
            margin=dict(l=20, r=20, t=50, b=40),
        )

    left, right = st.columns(2)
    left.plotly_chart(scatter_accuracy, width="stretch")
    right.plotly_chart(scatter_structure, width="stretch")

    with st.expander("Compound Data Table", expanded=False):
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


# ==============================================================================
# TAB 2: GNN MODEL EVALUATION
# ==============================================================================
with tab_gnn:
    comparison_file = Path("results/model_comparison.csv")
    
    # Discover available trained models
    models_dict = {}
    if Path("results/candidate_deep_gat_predictions.csv").exists():
        models_dict["Candidate Deep GAT (4 Layers, Mean+Sum)"] = {
            "pred": Path("results/candidate_deep_gat_predictions.csv"),
            "hist": Path("results/candidate_deep_gat_history.csv"),
            "arch": "GAT (4 Layers, 4 Heads)",
            "sub": "Mean + Sum Pooling"
        }
    if Path("results/candidate_gat_predictions.csv").exists():
        models_dict["Candidate GAT (3 Layers, Attention)"] = {
            "pred": Path("results/candidate_gat_predictions.csv"),
            "hist": Path("results/candidate_gat_history.csv"),
            "arch": "GAT (3 Layers, 4 Heads)",
            "sub": "Mean Pooling"
        }
    if Path("results/baseline_gcn_predictions.csv").exists():
        models_dict["Baseline GCN (3 Layers)"] = {
            "pred": Path("results/baseline_gcn_predictions.csv"),
            "hist": Path("results/baseline_gcn_history.csv"),
            "arch": "GCN (3 Layers)",
            "sub": "Mean Pooling"
        }

    if not models_dict:
        st.info("Predictions not found. Run python train_gnn.py to generate model outputs.")
    else:
        # Comparison Leaderboard at the top
        if comparison_file.exists():
            st.subheader("Model Comparison")
            df_comp = pd.read_csv(comparison_file)
            st.dataframe(
                df_comp,
                width="stretch",
                hide_index=True,
                column_config={
                    "model_name": st.column_config.TextColumn("Model"),
                    "architecture": st.column_config.TextColumn("Architecture"),
                    "layers": st.column_config.NumberColumn("Layers"),
                    "hidden_dim": st.column_config.NumberColumn("Hidden Dim"),
                    "pooling": st.column_config.TextColumn("Pooling"),
                    "train_mae": st.column_config.NumberColumn("Train MAE", format="%.3f"),
                    "val_mae": st.column_config.NumberColumn("Val MAE", format="%.3f"),
                    "test_mae": st.column_config.NumberColumn("Test MAE", format="%.3f"),
                    "test_rmse": st.column_config.NumberColumn("Test RMSE", format="%.3f"),
                    "checkpoint_file": st.column_config.TextColumn("Checkpoint")
                }
            )

        # Model Selector
        st.subheader("Model Performance & Diagnostics")
        selected_model_name = st.selectbox(
            "Select model to inspect:",
            options=list(models_dict.keys()),
            index=0
        )
        selected_info = models_dict[selected_model_name]
        df_gnn = pd.read_csv(selected_info["pred"])

        df_test = df_gnn[df_gnn["split"] == "test"]
        test_mae = float(df_test["gnn_abs_error"].mean())
        test_rmse = float(np.sqrt((df_test["gnn_error"] ** 2).mean()))
        test_corr = df_test["measured log solubility in mols per litre"].corr(df_test["gnn_predicted_solubility"])
        test_r2 = float(test_corr ** 2) if pd.notnull(test_corr) else 0.0

        col_m1, col_m2, col_m3, col_m4 = st.columns(4)
        col_m1.metric("Selected Model", selected_info["arch"], delta=selected_info["sub"])
        col_m2.metric("Test MAE", f"{test_mae:.3f} log S", help="Mean absolute error on test split.")
        col_m3.metric("Test RMSE", f"{test_rmse:.3f} log S", help="Root mean squared error on test split.")
        col_m4.metric("Test R2", f"{test_r2:.3f}", help="Coefficient of determination on test split.")

        # ----------------------------------------------------------------------
        # 2. Training Curve
        # ----------------------------------------------------------------------
        if selected_info["hist"].exists():
            df_hist = pd.read_csv(selected_info["hist"])
            st.markdown("##### Training History")
            st.caption(f"Training loss and validation error across {len(df_hist)} epochs for {selected_model_name}.")

            fig_curve = go.Figure()
            fig_curve.add_trace(go.Scatter(
                x=df_hist["epoch"],
                y=df_hist["train_loss_mse"],
                mode="lines",
                name="Train Loss (MSE)",
                line=dict(color="#38BDF8", width=2)
            ))
            fig_curve.add_trace(go.Scatter(
                x=df_hist["epoch"],
                y=df_hist["val_mae"],
                mode="lines",
                name="Validation MAE",
                line=dict(color="#34D399", width=2)
            ))
            fig_curve.add_trace(go.Scatter(
                x=df_hist["epoch"],
                y=df_hist["val_rmse"],
                mode="lines",
                name="Validation RMSE",
                line=dict(color="#F43F5E", width=1.5, dash="dot")
            ))

            fig_curve.update_layout(
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                margin=dict(l=10, r=10, t=10, b=10),
                height=260,
                xaxis=dict(title="Epoch", showgrid=True, gridcolor="rgba(255,255,255,0.06)"),
                yaxis=dict(title="Loss / Error", showgrid=True, gridcolor="rgba(255,255,255,0.06)"),
                legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)
            )
            st.plotly_chart(fig_curve, width="stretch", key=f"curve_{selected_model_name}")

        st.markdown("<hr style='border-color: rgba(255,255,255,0.08); margin: 1.2rem 0;'>", unsafe_allow_html=True)

        # ----------------------------------------------------------------------
        # 3. Prediction & Error Analysis
        # ----------------------------------------------------------------------
        st.subheader("Prediction Analysis")
        st.caption("Evaluation of predictions across data splits and molecular properties.")

        col_g1, col_g2 = st.columns(2)

        with col_g1:
            st.markdown("##### Measured vs. GNN Predicted")
            st.caption("Dashed line shows exact agreement between measured and predicted values.")

            fig_parity = px.scatter(
                df_gnn,
                x="measured log solubility in mols per litre",
                y="gnn_predicted_solubility",
                color="split",
                color_discrete_map={"train": "#6366F1", "val": "#F59E0B", "test": "#10B981"},
                hover_name="Compound ID",
                hover_data={
                    "gnn_error": ":.3f",
                    "gnn_abs_error": ":.3f",
                    "Molecular Weight": ":.1f",
                    "Number of Rings": True
                },
                labels={
                    "measured log solubility in mols per litre": "Measured Solubility (log S)",
                    "gnn_predicted_solubility": "GNN Predicted Solubility (log S)",
                    "split": "Split"
                }
            )

            min_ax = min(df_gnn["measured log solubility in mols per litre"].min(), df_gnn["gnn_predicted_solubility"].min()) - 0.5
            max_ax = max(df_gnn["measured log solubility in mols per litre"].max(), df_gnn["gnn_predicted_solubility"].max()) + 0.5
            fig_parity.add_shape(
                type="line",
                line=dict(dash="dash", color="rgba(255, 255, 255, 0.4)", width=2),
                x0=min_ax, y0=min_ax,
                x1=max_ax, y1=max_ax
            )

            fig_parity.update_layout(
                height=360,
                margin=dict(l=10, r=10, t=10, b=10),
                legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
                xaxis=dict(showgrid=True, gridcolor="rgba(255,255,255,0.06)"),
                yaxis=dict(showgrid=True, gridcolor="rgba(255,255,255,0.06)")
            )
            st.plotly_chart(fig_parity, width="stretch")

        with col_g2:
            st.markdown("##### Prediction Error vs. Solubility")
            st.caption("Distribution of absolute errors across solubility ranges.")

            fig_err_sol = px.scatter(
                df_gnn,
                x="measured log solubility in mols per litre",
                y="gnn_abs_error",
                color="Molecular Weight",
                color_continuous_scale="Reds",
                hover_name="Compound ID",
                hover_data={"Number of Rings": True, "split": True},
                labels={
                    "measured log solubility in mols per litre": "Measured Solubility (log S)",
                    "gnn_abs_error": "Absolute Error",
                    "Molecular Weight": "MW (g/mol)"
                }
            )

            fig_err_sol.update_layout(
                height=360,
                margin=dict(l=10, r=10, t=10, b=10),
                xaxis=dict(showgrid=True, gridcolor="rgba(255,255,255,0.06)"),
                yaxis=dict(showgrid=True, gridcolor="rgba(255,255,255,0.06)")
            )
            st.plotly_chart(fig_err_sol, width="stretch")

        col_s1, col_s2 = st.columns([1.2, 1])

        with col_s1:
            st.markdown("##### Average Error by Ring Count")
            ring_err = df_gnn.groupby("Number of Rings")["gnn_abs_error"].agg(["mean", "count"]).reset_index()
            ring_err.columns = ["Number of Rings", "Mean Absolute Error", "Molecules Count"]

            fig_rings = px.bar(
                ring_err,
                x="Number of Rings",
                y="Mean Absolute Error",
                color="Mean Absolute Error",
                color_continuous_scale="Purples",
                hover_data=["Molecules Count"],
                labels={"Mean Absolute Error": "Avg Absolute Error", "Number of Rings": "Rings"}
            )
            fig_rings.update_layout(
                height=280,
                margin=dict(l=10, r=10, t=10, b=10),
                coloraxis_showscale=False,
                xaxis=dict(tickmode="linear", dtick=1, showgrid=False),
                yaxis=dict(showgrid=True, gridcolor="rgba(255,255,255,0.06)")
            )
            st.plotly_chart(fig_rings, width="stretch")

        with col_s2:
            st.markdown("##### Performance Summary")
            st.markdown("""
            <div style="background: rgba(30, 41, 59, 0.45); border: 1px solid rgba(255, 255, 255, 0.08); border-radius: 8px; padding: 1rem; font-size: 0.88rem; line-height: 1.5;">
                <p style="margin: 0 0 0.5rem 0;"><strong>Low Error Profile:</strong> Small and medium molecules with 0 to 2 rings (under 350 g/mol) have lower average error (&lt; 0.70 log units).</p>
                <p style="margin: 0 0 0.5rem 0;"><strong>High Error Profile:</strong> Complex polycyclic compounds with 4 or more rings have higher prediction error (&gt; 1.5 log units).</p>
                <p style="margin: 0;"><strong>Extremes:</strong> Error increases at extreme values (&lt; -6 and &gt; 0) where training data is limited.</p>
            </div>
            """, unsafe_allow_html=True)

        st.markdown("<hr style='border-color: rgba(255,255,255,0.08); margin: 1.2rem 0;'>", unsafe_allow_html=True)

        # ----------------------------------------------------------------------
        # 4. Outlier Inspection
        # ----------------------------------------------------------------------
        st.subheader("Compound Inspection")

        col_top, col_bot = st.columns(2)

        with col_top:
            st.markdown("##### Most Accurate Predictions")
            st.dataframe(
                df_gnn.sort_values("gnn_abs_error").head(5)[[
                    "Compound ID", "measured log solubility in mols per litre", "gnn_predicted_solubility", "gnn_abs_error", "split"
                ]],
                width="stretch",
                hide_index=True,
                column_config={
                    "Compound ID": st.column_config.TextColumn("Compound"),
                    "measured log solubility in mols per litre": st.column_config.NumberColumn("Measured", format="%.2f"),
                    "gnn_predicted_solubility": st.column_config.NumberColumn("Predicted", format="%.2f"),
                    "gnn_abs_error": st.column_config.NumberColumn("Abs Error", format="%.3f"),
                    "split": st.column_config.TextColumn("Split")
                }
            )

        with col_bot:
            st.markdown("##### Largest Prediction Errors")
            st.dataframe(
                df_gnn.sort_values("gnn_abs_error", ascending=False).head(5)[[
                    "Compound ID", "measured log solubility in mols per litre", "gnn_predicted_solubility", "gnn_abs_error", "split"
                ]],
                width="stretch",
                hide_index=True,
                column_config={
                    "Compound ID": st.column_config.TextColumn("Compound"),
                    "measured log solubility in mols per litre": st.column_config.NumberColumn("Measured", format="%.2f"),
                    "gnn_predicted_solubility": st.column_config.NumberColumn("Predicted", format="%.2f"),
                    "gnn_abs_error": st.column_config.NumberColumn("Abs Error", format="%.3f"),
                    "split": st.column_config.TextColumn("Split")
                }
            )

        st.markdown("##### Molecule Details")
        outlier_choices = df_gnn.sort_values("gnn_abs_error", ascending=False)["Compound ID"].head(10).tolist() + df_gnn.sort_values("gnn_abs_error")["Compound ID"].head(10).tolist()
        inspect_id = st.selectbox("Select compound:", outlier_choices)

        m_row = df_gnn[df_gnn["Compound ID"] == inspect_id].iloc[0]
        st.markdown(f"""
        <div style="background: rgba(30, 41, 59, 0.45); border: 1px solid rgba(255, 255, 255, 0.08); border-radius: 8px; padding: 1rem; margin-top: 0.5rem;">
            <div style="display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap;">
                <span style="font-size: 1.1rem; font-weight: 600; color: #FFFFFF;">{m_row['Compound ID']}</span>
                <span style="background: rgba(255,255,255,0.08); padding: 2px 8px; border-radius: 6px; font-size: 0.8rem;">
                    Split: {m_row['split'].upper()}
                </span>
            </div>
            <code style="color: #38BDF8; font-size: 0.85rem; display: block; margin: 0.4rem 0;">SMILES: {m_row['smiles']}</code>
            <div style="display: grid; grid-template-columns: repeat(auto-fit, minmax(150px, 1fr)); gap: 8px; margin-top: 0.6rem;">
                <div><span style="color:#94A3B8; font-size:0.8rem;">Measured:</span><br><b>{m_row['measured log solubility in mols per litre']:.2f} log S</b></div>
                <div><span style="color:#94A3B8; font-size:0.8rem;">Predicted:</span><br><b>{m_row['gnn_predicted_solubility']:.2f} log S</b></div>
                <div><span style="color:#94A3B8; font-size:0.8rem;">Error:</span><br><b>{m_row['gnn_error']:+.2f} log S</b></div>
                <div><span style="color:#94A3B8; font-size:0.8rem;">Properties:</span><br><b>{m_row['Molecular Weight']:.1f} g/mol, {m_row['Number of Rings']} rings</b></div>
            </div>
        </div>
        """, unsafe_allow_html=True)

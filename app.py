"""Cmd to run this script: streamlit run app.py"""
# Imports
from pathlib import Path
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

try:
    from rdkit import Chem
    from rdkit.Chem.Draw import rdMolDraw2D
    HAS_RDKIT = True
except ImportError:
    HAS_RDKIT = False


def render_mol_svg(smiles: str, width: int = 280, height: int = 210) -> str | None:
    """Render a SMILES string to an RDKit SVG string, or None if unavailable."""
    if not HAS_RDKIT:
        return None
    mol = Chem.MolFromSmiles(str(smiles).strip())
    if mol is None:
        return None
    drawer = rdMolDraw2D.MolDraw2DSVG(width, height)
    drawer.DrawMolecule(mol)
    drawer.FinishDrawing()
    return drawer.GetDrawingText()


def header_with_info(title: str, info_text: str, subheader: bool = False):
    """Render a section heading with a compact info popover."""
    c_title, c_info = st.columns([12, 1])
    with c_title:
        if subheader:
            st.subheader(title)
        else:
            st.markdown(f"##### {title}")
    with c_info:
        with st.popover("i", help="Click for a simple explanation"):
            st.markdown(info_text)


def render_compound_card(row, accent_color: str = "#34D399"):
    """Render a compact card showing a compound's prediction metrics above its 2D structure."""
    with st.container(border=True):
        c_name, c_split = st.columns([3.5, 1])
        c_name.markdown(f"**{row['Compound ID']}**")
        c_split.markdown(
            f"<div style='text-align:right; font-size:0.75rem; color:#94A3B8;'>{row['split'].upper()}</div>",
            unsafe_allow_html=True
        )
        m1, m2, m3 = st.columns(3)
        m1.markdown(f"<span style='color:#94A3B8; font-size:0.78rem;'>Measured</span><br><b>{row['measured log solubility in mols per litre']:.2f}</b>", unsafe_allow_html=True)
        m2.markdown(f"<span style='color:#94A3B8; font-size:0.78rem;'>Predicted</span><br><b>{row['gnn_predicted_solubility']:.2f}</b>", unsafe_allow_html=True)
        m3.markdown(f"<span style='color:#94A3B8; font-size:0.78rem;'>Abs Error</span><br><b style='color:{accent_color};'>{row['gnn_abs_error']:.3f}</b>", unsafe_allow_html=True)
        svg = render_mol_svg(row["smiles"], width=230, height=130)
        if svg:
            st.markdown(
                f'<div style="background:#FFFFFF; border-radius:6px; padding:4px; margin-top:6px; display:flex; justify-content:center;">{svg}</div>',
                unsafe_allow_html=True
            )


## Page setup
st.set_page_config(
    page_title="Delaney Solubility & GNN Evaluation",
    layout="wide"
)

st.html("""
<style>
[data-testid="stMainBlockContainer"] {
    padding-top: 3.5rem !important;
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
    
    # Discover available trained models (Shared Model first as default)
    models_dict = {}
    if Path("results/shared_resgated_predictions.csv").exists():
        models_dict["Shared Model: ResGatedGraphConv (3L, Scaffold)"] = {
            "pred": Path("results/shared_resgated_predictions.csv"),
            "hist": Path("results/shared_resgated_history.csv"),
            "arch": "Shared Model",
            "sub": "Add Pooling (Shared)"
        }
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
        col_sel1, col_sel2 = st.columns([2, 1])
        with col_sel1:
            selected_model_name = st.selectbox(
                "Select model to inspect:",
                options=list(models_dict.keys()),
                index=0
            )
        with col_sel2:
            selected_split = st.selectbox(
                "Filter data split:",
                options=["All", "test", "val", "train"],
                index=0,
                help="Filter metrics, charts, and molecule cards to a specific split (e.g. unseen test molecules)."
            )

        selected_info = models_dict[selected_model_name]
        df_gnn = pd.read_csv(selected_info["pred"])
        df_view = df_gnn if selected_split == "All" else df_gnn[df_gnn["split"] == selected_split].copy()

        split_label = "Overall" if selected_split == "All" else selected_split.capitalize()
        view_mae = float(df_view["gnn_abs_error"].mean())
        view_rmse = float(np.sqrt((df_view["gnn_error"] ** 2).mean()))
        view_corr = df_view["measured log solubility in mols per litre"].corr(df_view["gnn_predicted_solubility"])
        view_r2 = float(view_corr ** 2) if pd.notnull(view_corr) else 0.0

        col_m1, col_m2, col_m3, col_m4 = st.columns(4)
        col_m1.metric("Selected Model", selected_info["arch"], delta=selected_info["sub"])
        col_m2.metric(f"{split_label} MAE", f"{view_mae:.3f} log S", help="Average mistake in log S (smaller is better).")
        col_m3.metric(f"{split_label} RMSE", f"{view_rmse:.3f} log S", help="Penalizes big mistakes more heavily than MAE (smaller is better).")
        col_m4.metric(f"{split_label} R²", f"{view_r2:.3f}", help="How closely predictions match real solubility, from 0 to 1 (1.0 is perfect).")

        if comparison_file.exists():
            header_with_info(
                "Model Comparison",
                "Each row is a trained model tested on the exact same molecules.\n\n"
                "- **MAE / RMSE**: Average mistake in solubility prediction. **Lower is better.**\n"
                "- **Progression**: Moving from Baseline GCN (0.996 error) to Candidate Deep GAT (0.632 error) cuts mistakes by about **37%**."
            )
            st.caption("1,128 compounds (80/10/10 split, seed=42) | Shared ResGated uses DeepChem scaffold split (500 epochs, dim=32); Task 1 candidates use random split (150 epochs, dim=64).")
            df_comp = pd.read_csv(comparison_file)
            display_cols = ["model_name", "architecture", "layers", "pooling", "val_mae", "test_mae", "test_rmse"]
            st.dataframe(
                df_comp[display_cols],
                width="stretch",
                hide_index=True,
                column_config={
                    "model_name": st.column_config.TextColumn("Model"),
                    "architecture": st.column_config.TextColumn("Architecture"),
                    "layers": st.column_config.NumberColumn("Layers"),
                    "pooling": st.column_config.TextColumn("Pooling"),
                    "val_mae": st.column_config.NumberColumn("Val MAE", format="%.3f"),
                    "test_mae": st.column_config.NumberColumn("Test MAE", format="%.3f"),
                    "test_rmse": st.column_config.NumberColumn("Test RMSE", format="%.3f")
                }
            )

        if selected_info["hist"].exists():
            df_hist = pd.read_csv(selected_info["hist"])
            header_with_info(
                "Training History",
                "Shows how the model improved during training. Both training loss and validation error should go down and stay close together — that means it is learning real patterns, not just memorizing."
            )

            fig_curve = go.Figure()
            fig_curve.add_trace(go.Scatter(
                x=df_hist["epoch"],
                y=df_hist["train_loss_mse"],
                mode="lines",
                name="Train Loss (MSE)",
                line=dict(color="#38BDF8", width=2)
            ))
            if "val_mae" in df_hist.columns:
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
        # Prediction & Error Analysis
        # ----------------------------------------------------------------------
        st.subheader("Prediction Analysis")
        st.caption(f"Showing {len(df_view)} compounds ({selected_split} split) across solubility and molecular characteristics.")

        col_g1, col_g2 = st.columns(2)

        with col_g1:
            header_with_info(
                "Measured vs. GNN Predicted",
                "Each dot is a molecule. Dots close to the dashed diagonal line are accurate predictions; dots far away are mistakes."
            )

            fig_parity = px.scatter(
                df_view,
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

            min_ax = min(df_view["measured log solubility in mols per litre"].min(), df_view["gnn_predicted_solubility"].min()) - 0.5
            max_ax = max(df_view["measured log solubility in mols per litre"].max(), df_view["gnn_predicted_solubility"].max()) + 0.5
            fig_parity.add_shape(
                type="line",
                line=dict(dash="dash", color="rgba(255, 255, 255, 0.4)", width=2),
                x0=min_ax, y0=min_ax,
                x1=max_ax, y1=max_ax
            )

            fig_parity.update_layout(
                height=340,
                margin=dict(l=10, r=10, t=10, b=10),
                legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
                xaxis=dict(showgrid=True, gridcolor="rgba(255,255,255,0.06)"),
                yaxis=dict(showgrid=True, gridcolor="rgba(255,255,255,0.06)")
            )
            st.plotly_chart(fig_parity, width="stretch", key=f"parity_{selected_model_name}_{selected_split}")

        with col_g2:
            header_with_info(
                "Prediction Error vs. Solubility",
                "Higher dots mean bigger mistakes. Darker red means heavier molecules. Errors usually rise at very low (< -6) or very high (> 0) solubility."
            )

            fig_err_sol = px.scatter(
                df_view,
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
                height=340,
                margin=dict(l=10, r=10, t=10, b=10),
                xaxis=dict(showgrid=True, gridcolor="rgba(255,255,255,0.06)"),
                yaxis=dict(showgrid=True, gridcolor="rgba(255,255,255,0.06)")
            )
            st.plotly_chart(fig_err_sol, width="stretch", key=f"err_sol_{selected_model_name}_{selected_split}")

        col_s1, col_s2 = st.columns([1.2, 1])

        with col_s1:
            header_with_info(
                "Average Error by Characteristic",
                "Shows the average prediction mistake grouped by a molecular property, so you can spot which molecule types are easiest or hardest."
            )
            char_options = [
                "Number of Rings",
                "Molecular Weight",
                "Number of H-Bond Donors",
                "Number of Rotatable Bonds",
                "Polar Surface Area"
            ]
            col_c1, col_c2 = st.columns([3, 1])
            with col_c1:
                selected_char = st.selectbox(
                    "Group error by:",
                    options=char_options,
                    index=0,
                    key=f"char_select_{selected_model_name}"
                )

            df_char = df_view.copy()
            if selected_char == "Molecular Weight":
                bins = [0, 150, 250, 350, 1000]
                labels_b = ["<150", "150-250", "250-350", "350+"]
                df_char["group_val"] = pd.cut(df_char[selected_char], bins=bins, labels=labels_b, right=False)
                is_categorical = True
            elif selected_char == "Polar Surface Area":
                bins = [-0.1, 0.1, 40, 80, 1000]
                labels_b = ["0 (Non-polar)", "1-40", "40-80", "80+"]
                df_char["group_val"] = pd.cut(df_char[selected_char], bins=bins, labels=labels_b, right=False)
                is_categorical = True
            else:
                df_char["group_val"] = df_char[selected_char]
                is_categorical = False

            char_err = df_char.groupby("group_val", observed=False)["gnn_abs_error"].agg(["mean", "count"]).reset_index()
            char_err.columns = ["Group", "Mean Absolute Error", "Molecules Count"]
            char_err = char_err[char_err["Molecules Count"] > 0]

            with col_c2:
                st.markdown("<div style='height: 1.7rem;'></div>", unsafe_allow_html=True)
                with st.popover("i Trend", help="Click to see what this chart shows"):
                    if not char_err.empty:
                        min_row = char_err.loc[char_err["Mean Absolute Error"].idxmin()]
                        max_row = char_err.loc[char_err["Mean Absolute Error"].idxmax()]
                        char_notes = {
                            "Number of Rings": "Simple molecules with fewer rings are easier to predict. Compounds with 4+ rings are rarer and more complex, so errors rise.",
                            "Molecular Weight": "Lighter molecules are easier to estimate. Heavy molecules (350+ g/mol) have more atoms and interactions, leading to larger mistakes.",
                            "Number of H-Bond Donors": "Molecules with 0-2 donors are very common. Those with many donors interact strongly with water and have fewer training examples.",
                            "Number of Rotatable Bonds": "Very rigid molecules (0 rotatable bonds) or very flexible chains (6+) tend to have higher errors than average.",
                            "Polar Surface Area": "Non-polar molecules (PSA = 0) and very polar ones (80+) sit at the extremes of water solubility, making them harder to predict."
                        }
                        st.markdown(
                            f"**Lowest error:** `{min_row['Group']}` ({min_row['Mean Absolute Error']:.2f} log S, n={int(min_row['Molecules Count'])})\n\n"
                            f"**Highest error:** `{max_row['Group']}` ({max_row['Mean Absolute Error']:.2f} log S, n={int(max_row['Molecules Count'])})\n\n"
                            f"{char_notes.get(selected_char, '')}"
                        )

            fig_char = px.bar(
                char_err,
                x="Group",
                y="Mean Absolute Error",
                color="Mean Absolute Error",
                color_continuous_scale="Purples",
                hover_data=["Molecules Count"],
                labels={"Mean Absolute Error": "Avg Absolute Error", "Group": selected_char}
            )
            fig_char.update_layout(
                height=260,
                margin=dict(l=10, r=10, t=10, b=10),
                coloraxis_showscale=False,
                xaxis=dict(
                    tickmode="array" if is_categorical else "linear",
                    dtick=None if is_categorical else 1,
                    showgrid=False
                ),
                yaxis=dict(showgrid=True, gridcolor="rgba(255,255,255,0.06)")
            )
            st.plotly_chart(fig_char, width="stretch", key=f"char_{selected_model_name}_{selected_split}_{selected_char}")

        with col_s2:
            st.markdown("##### Performance Summary")
            within_10 = float((df_view["gnn_abs_error"] <= 1.0).mean() * 100) if len(df_view) > 0 else 0.0

            low_ring = df_view[df_view["Number of Rings"] <= 2]["gnn_abs_error"]
            high_ring = df_view[df_view["Number of Rings"] >= 4]["gnn_abs_error"]
            low_ring_txt = f"{low_ring.mean():.2f}" if len(low_ring) > 0 else "N/A"
            high_ring_txt = f"{high_ring.mean():.2f}" if len(high_ring) > 0 else "N/A"

            mid_sol = df_view[(df_view["measured log solubility in mols per litre"] >= -6) & (df_view["measured log solubility in mols per litre"] <= 0)]["gnn_abs_error"]
            ext_sol = df_view[(df_view["measured log solubility in mols per litre"] < -6) | (df_view["measured log solubility in mols per litre"] > 0)]["gnn_abs_error"]
            mid_sol_txt = f"{mid_sol.mean():.2f}" if len(mid_sol) > 0 else "N/A"
            ext_sol_txt = f"{ext_sol.mean():.2f}" if len(ext_sol) > 0 else "N/A"

            heavy_mol = df_view[df_view["Molecular Weight"] >= 350]["gnn_abs_error"]
            heavy_txt = f"{heavy_mol.mean():.2f}" if len(heavy_mol) > 0 else "N/A"

            st.markdown(f"""
            <div style="background: rgba(30, 41, 59, 0.45); border: 1px solid rgba(255, 255, 255, 0.08); border-radius: 8px; padding: 1.1rem; font-size: 0.9rem; line-height: 1.55;">
                <div style="margin-bottom: 0.8rem;">
                    <div style="font-weight: 600; color: #FFFFFF; margin-bottom: 0.2rem;">Overall ({split_label}, {len(df_view)} molecules)</div>
                    <div style="color: #CBD5E1;">Average mistake is <b>{view_mae:.2f} log S</b>, and <b>{within_10:.0f}%</b> of predictions are within 1.0 log S.</div>
                </div>
                <div style="margin-bottom: 0.8rem;">
                    <div style="font-weight: 600; color: #34D399; margin-bottom: 0.2rem;">Where it works well</div>
                    <ul style="margin: 0; padding-left: 1.2rem; color: #CBD5E1;">
                        <li>Simple molecules (0-2 rings): avg error <b>{low_ring_txt}</b></li>
                        <li>Normal solubility (-6 to 0): avg error <b>{mid_sol_txt}</b></li>
                    </ul>
                </div>
                <div>
                    <div style="font-weight: 600; color: #F87171; margin-bottom: 0.2rem;">Where it struggles</div>
                    <ul style="margin: 0; padding-left: 1.2rem; color: #CBD5E1;">
                        <li>Multi-ring molecules (4+ rings): avg error <b>{high_ring_txt}</b></li>
                        <li>Heavy molecules (350+ g/mol): avg error <b>{heavy_txt}</b></li>
                        <li>Extreme solubility (&lt;-6 or &gt;0): avg error <b>{ext_sol_txt}</b></li>
                    </ul>
                </div>
            </div>
            """, unsafe_allow_html=True)

        st.markdown("<hr style='border-color: rgba(255,255,255,0.08); margin: 1.2rem 0;'>", unsafe_allow_html=True)

        # ----------------------------------------------------------------------
        # Compound Inspection
        # ----------------------------------------------------------------------
        c_insp, c_toggle = st.columns([4, 1])
        with c_insp:
            header_with_info(
                "Compound Inspection",
                "Compare the best predictions (left, green) with the largest mistakes (right, red), each shown directly above its 2D molecular structure.",
                subheader=True
            )
        with c_toggle:
            show_top_5 = st.checkbox("Show top 5", value=False)
        n_cards = 5 if show_top_5 else 3

        top_acc_df = df_view.sort_values("gnn_abs_error").head(n_cards)
        top_err_df = df_view.sort_values("gnn_abs_error", ascending=False).head(n_cards)

        col_top, col_bot = st.columns(2)

        with col_top:
            st.markdown("##### Most Accurate Predictions")
            for _, row_a in top_acc_df.iterrows():
                render_compound_card(row_a, accent_color="#34D399")

        with col_bot:
            st.markdown("##### Largest Prediction Errors")
            for _, row_e in top_err_df.iterrows():
                render_compound_card(row_e, accent_color="#F87171")

        st.markdown("<hr style='border-color: rgba(255,255,255,0.08); margin: 1.2rem 0;'>", unsafe_allow_html=True)
        st.markdown("##### Molecule Details")
        top_err_ids = df_view.sort_values("gnn_abs_error", ascending=False)["Compound ID"].head(10).tolist()
        top_acc_ids = df_view.sort_values("gnn_abs_error")["Compound ID"].head(10).tolist()
        all_ids = df_view["Compound ID"].tolist()
        outlier_choices = list(dict.fromkeys(top_err_ids + top_acc_ids + all_ids))
        inspect_id = st.selectbox("Select or search compound:", outlier_choices, key=f"inspect_{selected_model_name}_{selected_split}")

        m_row = df_view[df_view["Compound ID"] == inspect_id].iloc[0]

        col_mol1, col_mol2 = st.columns([1, 2.2])
        with col_mol1:
            svg_str = render_mol_svg(m_row["smiles"], width=280, height=210)
            if svg_str:
                st.markdown(
                    f'<div style="background: #FFFFFF; border-radius: 8px; padding: 0.5rem; display: flex; justify-content: center; align-items: center;">{svg_str}</div>',
                    unsafe_allow_html=True
                )
            elif not HAS_RDKIT:
                st.info("Install RDKit to view 2D molecular structure.")
            else:
                st.info("Could not parse SMILES structure.")

        with col_mol2:
            st.markdown(f"""
            <div style="background: rgba(30, 41, 59, 0.45); border: 1px solid rgba(255, 255, 255, 0.08); border-radius: 8px; padding: 1rem;">
                <div style="display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap;">
                    <span style="font-size: 1.15rem; font-weight: 600; color: #FFFFFF;">{m_row['Compound ID']}</span>
                    <span style="background: rgba(255,255,255,0.08); padding: 2px 8px; border-radius: 6px; font-size: 0.8rem;">
                        Split: {m_row['split'].upper()}
                    </span>
                </div>
                <code style="color: #38BDF8; font-size: 0.85rem; display: block; margin: 0.4rem 0;">SMILES: {m_row['smiles']}</code>
                <div style="display: grid; grid-template-columns: repeat(auto-fit, minmax(130px, 1fr)); gap: 10px; margin-top: 0.7rem;">
                    <div><span style="color:#94A3B8; font-size:0.8rem;">Measured:</span><br><b>{m_row['measured log solubility in mols per litre']:.2f} log S</b></div>
                    <div><span style="color:#94A3B8; font-size:0.8rem;">GNN Predicted:</span><br><b>{m_row['gnn_predicted_solubility']:.2f} log S</b></div>
                    <div><span style="color:#94A3B8; font-size:0.8rem;">Signed Error:</span><br><b>{m_row['gnn_error']:+.2f} log S</b></div>
                    <div><span style="color:#94A3B8; font-size:0.8rem;">Abs Error:</span><br><b>{m_row['gnn_abs_error']:.3f} log S</b></div>
                    <div><span style="color:#94A3B8; font-size:0.8rem;">Molecular Weight:</span><br><b>{m_row['Molecular Weight']:.1f} g/mol</b></div>
                    <div><span style="color:#94A3B8; font-size:0.8rem;">Rings / HBD / Rot:</span><br><b>{int(m_row['Number of Rings'])} / {int(m_row['Number of H-Bond Donors'])} / {int(m_row['Number of Rotatable Bonds'])}</b></div>
                    <div><span style="color:#94A3B8; font-size:0.8rem;">Polar Surface Area:</span><br><b>{m_row['Polar Surface Area']:.1f} A^2</b></div>
                    <div><span style="color:#94A3B8; font-size:0.8rem;">ESOL Baseline:</span><br><b>{m_row['ESOL predicted log solubility in mols per litre']:.2f} log S</b></div>
                </div>
            </div>
            """, unsafe_allow_html=True)

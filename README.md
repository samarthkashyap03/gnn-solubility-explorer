# Understanding Molecular Predictions: Solubility GNN & Visual Analytics

An interactive visual analytics dashboard and Graph Neural Network (GNN) evaluation pipeline for molecular aqueous solubility prediction on the Delaney ESOL dataset (`1,128` compounds).  
This repository is part of a **university coursework Master Project** (*Visualization and Artificial Intelligence, WS 26/27*).

---

## Project Scope & Roadmap

### Phase 1: Model Training & Error Analytics Dashboard (Completed)
1. **GNN Model Training (`train_gnn.py`)**:
   - Constructed molecular graphs from SMILES using RDKit (6 atom features) with a fixed `80% Train (902) / 10% Val (113) / 10% Test (113)` split (`seed=42`) and consistent training settings (`hidden_dim=64`, Adam `lr=0.001`, MSE loss, `150` epochs).
   - Trained and compared three progressive architectures:
     - `Baseline GCN` (3 layers, Mean pooling) — Test MAE: `0.996`, Test RMSE: `1.305`
     - `Candidate GAT` (3 layers, 4 attention heads, Mean pooling) — Test MAE: `0.793`, Test RMSE: `1.031`
     - `Candidate Deep GAT` (4 layers, 4 attention heads, Mean+Sum pooling) — Test MAE: `0.632`, Test RMSE: `0.898` ($R^2 = 0.801$)
2. **Interactive Dashboard (`app.py`)**:
   - **Delaney Dataset Explorer (Tab 1)**: Overview metrics, ESOL baseline parity plot, structure-property scatter plots, interactive filters, and searchable raw data table.
   - **GNN Model Evaluation (Tab 2)**: Model comparison leaderboard, training history curves, split filtering (`All`, `test`, `val`, `train`), Measured vs. Predicted parity plot, Error vs. Solubility scatter, error breakdown by molecular characteristics (Rings, Molecular Weight, H-Bond Donors, Rotatable Bonds, Polar Surface Area), and paired 2D molecular structure inspection for accurate and inaccurate predictions.

### Phase 2: Explainability & Evaluation (Upcoming)
- Finalize a shared model configuration across the team.
- Integrate GNN explainability methods (such as GNNExplainer / atom- and bond-level attribution) into the dashboard to visualize which substructures drive accurate predictions and systematic errors.

---

## Quick Start

### 1. Set Up Virtual Environment & Install Dependencies
```bash
python -m venv .venv
# Windows (PowerShell):
.\.venv\Scripts\Activate.ps1
# macOS/Linux:
source .venv/bin/activate

pip install -r requirements.txt
```

### 2. Train GNN Models (Optional — Pre-trained Checkpoints Included)
```bash
python train_gnn.py --model gcn
python train_gnn.py --model gat
python train_gnn.py --model deep_gat
```

### 3. Run the Dashboard
```bash
streamlit run app.py
```
Open your browser at `http://localhost:8501`.

---

## Project Structure

```text
streamlit-tutorial/
├── app.py                   # Two-tab Streamlit visual analytics dashboard
├── train_gnn.py             # PyTorch Geometric GNN training & evaluation script
├── delaney-processed.csv    # Delaney ESOL aqueous solubility dataset (1,128 compounds)
├── models/                  # Saved PyTorch model checkpoints (.pt)
├── results/                 # Prediction CSVs, training histories, and model_comparison.csv
├── requirements.txt         # Python package dependencies
├── .gitignore               # Ignored files (venv, caches, local reports)
└── README.md                # Project documentation
```

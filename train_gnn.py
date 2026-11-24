"""
train_gnn.py - Delaney ESOL Graph Neural Network Training Pipeline
==================================================================
This script trains a Graph Neural Network (GNN) on the Delaney dataset
to predict aqueous solubility (log S) directly from molecular graphs.

Pipeline Structure:
1. SMILES -> Graph Conversion (RDKit -> PyG Data objects)
2. Reproducible Train / Validation / Test Splitting (80% / 10% / 10%)
3. GNN Architecture Definition (Baseline: 3-layer GCN with Global Mean Pooling)
4. Training & Validation Loop with Early Best-Model Checkpointing
5. Evaluation & Export:
   - Checkpoint: models/baseline_gcn.pt
   - Predictions: results/baseline_gcn_predictions.csv
   - Epoch History: results/baseline_gcn_history.csv
   - Comparison Leaderboard: results/model_comparison.csv
"""

import os
from pathlib import Path
import random
import numpy as np
import pandas as pd

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader
from torch_geometric.nn import GCNConv, global_mean_pool

from rdkit import Chem


# ==============================================================================
# 1. REPRODUCIBILITY SETUP
# ==============================================================================
# Setting a fixed random seed ensures that every run uses the exact same data split
# and weight initializations for strict experimental reproducibility.
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"🚀 Using computing device: {DEVICE}")


# ==============================================================================
# 2. MOLECULAR GRAPH FEATURIZATION
# ==============================================================================
# We convert 2D text SMILES strings into graph structures G = (V, E)
# - Nodes (V) = Atoms
# - Edges (E) = Chemical Bonds
def smiles_to_graph(smiles: str, y_target: float, compound_id: str, row_idx: int):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None

    # Node Features: 6 key chemical properties per atom
    # 1. Atomic Number (identifies element: Carbon=6, Nitrogen=7, Oxygen=8, etc.)
    # 2. Total Degree (number of bonded neighbor atoms)
    # 3. Formal Charge (ionic electrical state)
    # 4. Is Aromatic (1 if part of a conjugated ring, 0 otherwise)
    # 5. Total Hydrogens (number of attached H atoms)
    # 6. Hybridization Type (SP, SP2, SP3 encoded as integer)
    hybridization_types = [
        Chem.rdchem.HybridizationType.SP,
        Chem.rdchem.HybridizationType.SP2,
        Chem.rdchem.HybridizationType.SP3,
        Chem.rdchem.HybridizationType.SP3D,
        Chem.rdchem.HybridizationType.SP3D2,
    ]

    atom_features = []
    for atom in mol.GetAtoms():
        hyb = atom.GetHybridization()
        hyb_idx = hybridization_types.index(hyb) if hyb in hybridization_types else len(hybridization_types)
        
        features = [
            float(atom.GetAtomicNum()),
            float(atom.GetTotalDegree()),
            float(atom.GetFormalCharge()),
            1.0 if atom.GetIsAromatic() else 0.0,
            float(atom.GetTotalNumHs()),
            float(hyb_idx),
        ]
        atom_features.append(features)

    x = torch.tensor(atom_features, dtype=torch.float)

    # Edge Indices: Undirected connectivity between bonded atoms [2, 2 * num_bonds]
    edge_indices = []
    for bond in mol.GetBonds():
        i = bond.GetBeginAtomIdx()
        j = bond.GetEndAtomIdx()
        edge_indices.append([i, j])
        edge_indices.append([j, i])  # Undirected: atom i -> atom j and j -> i

    if len(edge_indices) == 0:
        # Isolated single atom edge handling
        edge_index = torch.empty((2, 0), dtype=torch.long)
    else:
        edge_index = torch.tensor(edge_indices, dtype=torch.long).t().contiguous()

    # Target: measured log solubility in mols per litre
    y = torch.tensor([y_target], dtype=torch.float)

    data = Data(x=x, edge_index=edge_index, y=y)
    data.compound_id = compound_id
    data.smiles = smiles
    data.row_idx = row_idx
    return data


# ==============================================================================
# 3. DATA LOADING & DATA SPLITTING
# ==============================================================================
def prepare_dataset(csv_path="delaney-processed.csv"):
    df = pd.read_csv(csv_path)
    print(f"📂 Loaded dataset: {len(df)} compounds from {csv_path}")

    graph_list = []
    valid_indices = []
    for idx, row in df.iterrows():
        g = smiles_to_graph(
            smiles=row["smiles"],
            y_target=row["measured log solubility in mols per litre"],
            compound_id=row["Compound ID"],
            row_idx=idx
        )
        if g is not None:
            graph_list.append(g)
            valid_indices.append(idx)

    # Clean subset of dataframe matching valid graphs
    df_clean = df.loc[valid_indices].copy().reset_index(drop=True)
    num_samples = len(graph_list)
    
    # 80% Train, 10% Validation, 10% Test
    # Using fixed permutation indices for exact reproducibility
    indices = list(range(num_samples))
    random.seed(SEED)
    random.shuffle(indices)

    train_end = int(0.80 * num_samples)
    val_end = int(0.90 * num_samples)

    train_idx = indices[:train_end]
    val_idx = indices[train_end:val_end]
    test_idx = indices[val_end:]

    # Assign split labels into dataframe for analysis
    df_clean["split"] = "train"
    df_clean.loc[val_idx, "split"] = "val"
    df_clean.loc[test_idx, "split"] = "test"

    train_data = [graph_list[i] for i in train_idx]
    val_data = [graph_list[i] for i in val_idx]
    test_data = [graph_list[i] for i in test_idx]

    print(f"📊 Dataset split: {len(train_data)} Train | {len(val_data)} Val | {len(test_data)} Test")
    return train_data, val_data, test_data, df_clean


# ==============================================================================
# 4. GNN BASELINE ARCHITECTURE
# ==============================================================================
# A 3-layer Graph Convolutional Network (GCN) with Global Mean Pooling:
# Atom features -> GCNConv -> GCNConv -> GCNConv -> Global Mean Pool -> MLP -> Scalar (log S)
class BaselineGCN(nn.Module):
    def __init__(self, in_channels=6, hidden_channels=64, out_channels=1, dropout=0.1):
        super().__init__()
        self.conv1 = GCNConv(in_channels, hidden_channels)
        self.conv2 = GCNConv(hidden_channels, hidden_channels)
        self.conv3 = GCNConv(hidden_channels, hidden_channels)
        self.dropout = dropout

        # Fully connected predictor head
        self.fc1 = nn.Linear(hidden_channels, 32)
        self.fc2 = nn.Linear(32, out_channels)

    def forward(self, x, edge_index, batch):
        # Layer 1: Atom information exchange with 1-hop neighbor atoms
        x = self.conv1(x, edge_index)
        x = F.relu(x)
        x = F.dropout(x, p=self.dropout, training=self.training)

        # Layer 2: Information exchange with 2-hop neighbors
        x = self.conv2(x, edge_index)
        x = F.relu(x)
        x = F.dropout(x, p=self.dropout, training=self.training)

        # Layer 3: Information exchange with 3-hop neighbors
        x = self.conv3(x, edge_index)
        x = F.relu(x)

        # Graph Readout / Pooling:
        # Aggregates variable number of atom vectors into a single fixed-size molecule vector
        mol_embedding = global_mean_pool(x, batch)

        # Prediction Head: Predicts log S scalar value
        out = F.relu(self.fc1(mol_embedding))
        out = self.fc2(out)
        return out.squeeze(-1)


# ==============================================================================
# 5. TRAINING & EVALUATION FUNCTIONS
# ==============================================================================
def train_epoch(model, loader, optimizer, criterion):
    model.train()
    total_loss = 0.0
    for batch in loader:
        batch = batch.to(DEVICE)
        optimizer.zero_grad()
        preds = model(batch.x, batch.edge_index, batch.batch)
        loss = criterion(preds, batch.y)
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * batch.num_graphs
    return total_loss / len(loader.dataset)


@torch.no_grad()
def evaluate(model, loader):
    model.eval()
    all_preds = []
    all_targets = []
    for batch in loader:
        batch = batch.to(DEVICE)
        preds = model(batch.x, batch.edge_index, batch.batch)
        all_preds.extend(preds.cpu().numpy().tolist())
        all_targets.extend(batch.y.cpu().numpy().tolist())

    preds = np.array(all_preds)
    targets = np.array(all_targets)

    # Calculate RMSE and MAE in log S units
    mae = float(np.mean(np.abs(preds - targets)))
    rmse = float(np.sqrt(np.mean((preds - targets) ** 2)))
    return mae, rmse, preds


# ==============================================================================
# 6. MAIN EXECUTION PIPELINE
# ==============================================================================
def main():
    # Create directories for models and results
    os.makedirs("models", exist_ok=True)
    os.makedirs("results", exist_ok=True)

    # Prepare data & loaders
    train_data, val_data, test_data, df_clean = prepare_dataset("delaney-processed.csv")
    
    batch_size = 32
    train_loader = DataLoader(train_data, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_data, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_data, batch_size=batch_size, shuffle=False)

    # Initialize Baseline GCN
    model = BaselineGCN(in_channels=6, hidden_channels=64, out_channels=1, dropout=0.1).to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001, weight_decay=1e-5)
    criterion = nn.MSELoss()

    epochs = 100
    best_val_mae = float("inf")
    checkpoint_path = "models/baseline_gcn.pt"

    history_records = []
    print(f"\n🏋️ Training Baseline GCN (3 Layers, Hidden=64, Mean Pooling)...")

    for epoch in range(1, epochs + 1):
        train_loss = train_epoch(model, train_loader, optimizer, criterion)
        val_mae, val_rmse, _ = evaluate(model, val_loader)

        history_records.append({
            "epoch": epoch,
            "train_loss_mse": train_loss,
            "val_mae": val_mae,
            "val_rmse": val_rmse
        })

        # Save best model checkpoint based on Validation MAE
        if val_mae < best_val_mae:
            best_val_mae = val_mae
            torch.save({
                "model_state_dict": model.state_dict(),
                "model_name": "Baseline GCN",
                "in_channels": 6,
                "hidden_channels": 64,
                "layers": 3,
                "pooling": "mean",
                "val_mae": val_mae,
                "epoch": epoch
            }, checkpoint_path)

        if epoch % 10 == 0 or epoch == epochs:
            print(f"Epoch {epoch:03d}/{epochs:03d} | Train MSE: {train_loss:.4f} | Val MAE: {val_mae:.4f} | Val RMSE: {val_rmse:.4f}")

    # Load best checkpoint for final evaluation
    print(f"\n✅ Training complete. Loading best checkpoint from {checkpoint_path}...")
    checkpoint = torch.load(checkpoint_path, map_location=DEVICE, weights_only=False)
    model.load_state_dict(checkpoint["model_state_dict"])

    # Final Evaluation across all splits
    train_mae, train_rmse, train_preds = evaluate(model, DataLoader(train_data, batch_size=batch_size, shuffle=False))
    val_mae, val_rmse, val_preds = evaluate(model, val_loader)
    test_mae, test_rmse, test_preds = evaluate(model, test_loader)

    print("\n" + "="*50)
    print("🏆 FINAL BASELINE MODEL PERFORMANCE (log S units)")
    print("="*50)
    print(f"Train Set : MAE = {train_mae:.3f} | RMSE = {train_rmse:.3f}")
    print(f"Val Set   : MAE = {val_mae:.3f} | RMSE = {val_rmse:.3f}")
    print(f"Test Set  : MAE = {test_mae:.3f} | RMSE = {test_rmse:.3f}")
    print("="*50)

    # Save epoch history to CSV
    pd.DataFrame(history_records).to_csv("results/baseline_gcn_history.csv", index=False)

    # Combine all predictions into full dataset for dashboard visual analytics
    # Re-evaluate all samples in original order
    full_loader = DataLoader([smiles_to_graph(r["smiles"], r["measured log solubility in mols per litre"], r["Compound ID"], idx) for idx, r in df_clean.iterrows()], batch_size=batch_size, shuffle=False)
    _, _, all_preds = evaluate(model, full_loader)

    df_clean["gnn_predicted_solubility"] = np.round(all_preds, 3)
    df_clean["gnn_error"] = np.round(df_clean["gnn_predicted_solubility"] - df_clean["measured log solubility in mols per litre"], 3)
    df_clean["gnn_abs_error"] = np.round(np.abs(df_clean["gnn_error"]), 3)

    predictions_path = "results/baseline_gcn_predictions.csv"
    df_clean.to_csv(predictions_path, index=False)
    print(f"📁 Saved molecule-level predictions to: {predictions_path}")

    # Update or Create the master model comparison summary table
    summary_path = "results/model_comparison.csv"
    summary_row = {
        "model_name": "Baseline GCN",
        "architecture": "GCN",
        "layers": 3,
        "hidden_dim": 64,
        "pooling": "mean",
        "learning_rate": 0.001,
        "split_seed": SEED,
        "train_mae": round(train_mae, 3),
        "train_rmse": round(train_rmse, 3),
        "val_mae": round(val_mae, 3),
        "val_rmse": round(val_rmse, 3),
        "test_mae": round(test_mae, 3),
        "test_rmse": round(test_rmse, 3),
        "checkpoint_file": checkpoint_path
    }

    if os.path.exists(summary_path):
        summary_df = pd.read_csv(summary_path)
        # Update if model_name exists, else append
        if "Baseline GCN" in summary_df["model_name"].values:
            summary_df.loc[summary_df["model_name"] == "Baseline GCN"] = list(summary_row.values())
        else:
            summary_df = pd.concat([summary_df, pd.DataFrame([summary_row])], ignore_index=True)
    else:
        summary_df = pd.DataFrame([summary_row])

    summary_df.to_csv(summary_path, index=False)
    print(f"📋 Master comparison table updated at: {summary_path}\n")


if __name__ == "__main__":
    main()

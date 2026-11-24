"""
train_gnn.py - Delaney ESOL Graph Neural Network Training Pipeline
==================================================================
This script trains and compares Graph Neural Networks (GNNs) on the Delaney dataset
to predict aqueous solubility (log S) directly from molecular graphs.

Supported Models:
1. Baseline GCN (3 Layers, Mean Pooling)
2. Candidate GAT (3 Layers, 4 Attention Heads, Mean Pooling)
3. Candidate Deep GCN (4 Layers, Sum Pooling)
"""

import os
import argparse
from pathlib import Path
import random
import numpy as np
import pandas as pd

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader
from torch_geometric.nn import GCNConv, GATConv, global_mean_pool, global_add_pool

from rdkit import Chem


# ==============================================================================
# 1. REPRODUCIBILITY SETUP
# ==============================================================================
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using computing device: {DEVICE}")


# ==============================================================================
# 2. MOLECULAR GRAPH FEATURIZATION
# ==============================================================================
def smiles_to_graph(smiles: str, y_target: float, compound_id: str, row_idx: int):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None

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

    edge_indices = []
    for bond in mol.GetBonds():
        i = bond.GetBeginAtomIdx()
        j = bond.GetEndAtomIdx()
        edge_indices.append([i, j])
        edge_indices.append([j, i])

    if len(edge_indices) == 0:
        edge_index = torch.empty((2, 0), dtype=torch.long)
    else:
        edge_index = torch.tensor(edge_indices, dtype=torch.long).t().contiguous()

    y = torch.tensor([y_target], dtype=torch.float)

    data = Data(x=x, edge_index=edge_index, y=y)
    data.compound_id = compound_id
    data.smiles = smiles
    data.row_idx = row_idx
    return data


# ==============================================================================
# 3. DATA PREPARATION & SPLITTING
# ==============================================================================
def prepare_dataset(csv_path="delaney-processed.csv"):
    df = pd.read_csv(csv_path)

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

    df_clean = df.loc[valid_indices].copy().reset_index(drop=True)
    num_samples = len(graph_list)
    
    indices = list(range(num_samples))
    random.seed(SEED)
    random.shuffle(indices)

    train_end = int(0.80 * num_samples)
    val_end = int(0.90 * num_samples)

    train_idx = indices[:train_end]
    val_idx = indices[train_end:val_end]
    test_idx = indices[val_end:]

    df_clean["split"] = "train"
    df_clean.loc[val_idx, "split"] = "val"
    df_clean.loc[test_idx, "split"] = "test"

    train_data = [graph_list[i] for i in train_idx]
    val_data = [graph_list[i] for i in val_idx]
    test_data = [graph_list[i] for i in test_idx]

    return train_data, val_data, test_data, df_clean


# ==============================================================================
# 4. GNN ARCHITECTURES
# ==============================================================================

# Model 1: Baseline GCN (3 Layers, Mean Pool)
class BaselineGCN(nn.Module):
    def __init__(self, in_channels=6, hidden_channels=64, out_channels=1, dropout=0.1):
        super().__init__()
        self.conv1 = GCNConv(in_channels, hidden_channels)
        self.conv2 = GCNConv(hidden_channels, hidden_channels)
        self.conv3 = GCNConv(hidden_channels, hidden_channels)
        self.dropout = dropout

        self.fc1 = nn.Linear(hidden_channels, 32)
        self.fc2 = nn.Linear(32, out_channels)

    def forward(self, x, edge_index, batch):
        x = F.relu(self.conv1(x, edge_index))
        x = F.dropout(x, p=self.dropout, training=self.training)
        x = F.relu(self.conv2(x, edge_index))
        x = F.dropout(x, p=self.dropout, training=self.training)
        x = F.relu(self.conv3(x, edge_index))

        mol = global_mean_pool(x, batch)
        out = F.relu(self.fc1(mol))
        out = self.fc2(out)
        return out.squeeze(-1)


# Model 2: Candidate GAT (Graph Attention Network with Multi-Head Attention)
class CandidateGAT(nn.Module):
    def __init__(self, in_channels=6, hidden_channels=64, out_channels=1, heads=4, dropout=0.1):
        super().__init__()
        # Each head computes attention weights for neighbor atoms
        self.conv1 = GATConv(in_channels, hidden_channels // heads, heads=heads)
        self.conv2 = GATConv(hidden_channels, hidden_channels // heads, heads=heads)
        self.conv3 = GATConv(hidden_channels, hidden_channels // heads, heads=heads)
        self.dropout = dropout

        self.fc1 = nn.Linear(hidden_channels, 32)
        self.fc2 = nn.Linear(32, out_channels)

    def forward(self, x, edge_index, batch):
        x = F.elu(self.conv1(x, edge_index))
        x = F.dropout(x, p=self.dropout, training=self.training)
        x = F.elu(self.conv2(x, edge_index))
        x = F.dropout(x, p=self.dropout, training=self.training)
        x = F.elu(self.conv3(x, edge_index))

        mol = global_mean_pool(x, batch)
        out = F.relu(self.fc1(mol))
        out = self.fc2(out)
        return out.squeeze(-1)


# Model 3: Candidate Deep GAT (4 Layers, 4 Attention Heads, Mean + Sum Pooling)
class CandidateDeepGAT(nn.Module):
    def __init__(self, in_channels=6, hidden_channels=64, out_channels=1, heads=4, dropout=0.1):
        super().__init__()
        self.conv1 = GATConv(in_channels, hidden_channels // heads, heads=heads)
        self.conv2 = GATConv(hidden_channels, hidden_channels // heads, heads=heads)
        self.conv3 = GATConv(hidden_channels, hidden_channels // heads, heads=heads)
        self.conv4 = GATConv(hidden_channels, hidden_channels // heads, heads=heads)
        self.dropout = dropout

        # Concatenating mean + sum pooling doubles the embedding dimension (hidden_channels * 2)
        self.fc1 = nn.Linear(hidden_channels * 2, 32)
        self.fc2 = nn.Linear(32, out_channels)

    def forward(self, x, edge_index, batch):
        x = F.elu(self.conv1(x, edge_index))
        x = F.dropout(x, p=self.dropout, training=self.training)
        x = F.elu(self.conv2(x, edge_index))
        x = F.dropout(x, p=self.dropout, training=self.training)
        x = F.elu(self.conv3(x, edge_index))
        x = F.dropout(x, p=self.dropout, training=self.training)
        x = F.elu(self.conv4(x, edge_index))

        # Combine average chemical density (mean) with total molecular size (sum)
        mol_mean = global_mean_pool(x, batch)
        mol_sum = global_add_pool(x, batch)
        mol = torch.cat([mol_mean, mol_sum], dim=1)

        out = F.relu(self.fc1(mol))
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

    mae = float(np.mean(np.abs(preds - targets)))
    rmse = float(np.sqrt(np.mean((preds - targets) ** 2)))
    return mae, rmse, preds


# ==============================================================================
# 6. TRAIN & LOG A SPECIFIC MODEL
# ==============================================================================
def train_and_evaluate_model(model_type="gat", epochs=100):
    os.makedirs("models", exist_ok=True)
    os.makedirs("results", exist_ok=True)

    train_data, val_data, test_data, df_clean = prepare_dataset("delaney-processed.csv")
    
    batch_size = 32
    train_loader = DataLoader(train_data, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_data, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_data, batch_size=batch_size, shuffle=False)

    if model_type.lower() == "gat":
        model_name = "Candidate GAT"
        arch = "GAT (Attention)"
        layers = 3
        hidden_dim = 64
        pooling = "mean"
        model = CandidateGAT(in_channels=6, hidden_channels=64, heads=4, dropout=0.1).to(DEVICE)
        checkpoint_path = "models/candidate_gat.pt"
        pred_path = "results/candidate_gat_predictions.csv"
        hist_path = "results/candidate_gat_history.csv"
    elif model_type.lower() == "deep_gat":
        model_name = "Candidate Deep GAT"
        arch = "GAT (Attention)"
        layers = 4
        hidden_dim = 64
        pooling = "mean+sum"
        model = CandidateDeepGAT(in_channels=6, hidden_channels=64, heads=4, dropout=0.1).to(DEVICE)
        checkpoint_path = "models/candidate_deep_gat.pt"
        pred_path = "results/candidate_deep_gat_predictions.csv"
        hist_path = "results/candidate_deep_gat_history.csv"
    else:
        model_name = "Baseline GCN"
        arch = "GCN"
        layers = 3
        hidden_dim = 64
        pooling = "mean"
        model = BaselineGCN(in_channels=6, hidden_channels=64, dropout=0.1).to(DEVICE)
        checkpoint_path = "models/baseline_gcn.pt"
        pred_path = "results/baseline_gcn_predictions.csv"
        hist_path = "results/baseline_gcn_history.csv"

    optimizer = torch.optim.Adam(model.parameters(), lr=0.001, weight_decay=1e-5)
    criterion = nn.MSELoss()

    best_val_mae = float("inf")
    history_records = []
    print(f"\nTraining {model_name} ({layers} layers, {pooling} pooling, hidden={hidden_dim})...")

    for epoch in range(1, epochs + 1):
        train_loss = train_epoch(model, train_loader, optimizer, criterion)
        val_mae, val_rmse, _ = evaluate(model, val_loader)

        history_records.append({
            "epoch": epoch,
            "train_loss_mse": train_loss,
            "val_mae": val_mae,
            "val_rmse": val_rmse
        })

        if val_mae < best_val_mae:
            best_val_mae = val_mae
            torch.save({
                "model_state_dict": model.state_dict(),
                "model_name": model_name,
                "in_channels": 6,
                "hidden_channels": hidden_dim,
                "layers": layers,
                "pooling": pooling,
                "val_mae": val_mae,
                "epoch": epoch
            }, checkpoint_path)

        if epoch % 10 == 0 or epoch == epochs:
            print(f"Epoch {epoch:03d}/{epochs:03d} | Train MSE: {train_loss:.4f} | Val MAE: {val_mae:.4f} | Val RMSE: {val_rmse:.4f}")

    # Load best weights
    checkpoint = torch.load(checkpoint_path, map_location=DEVICE, weights_only=False)
    model.load_state_dict(checkpoint["model_state_dict"])

    train_mae, train_rmse, _ = evaluate(model, DataLoader(train_data, batch_size=batch_size, shuffle=False))
    val_mae, val_rmse, _ = evaluate(model, val_loader)
    test_mae, test_rmse, _ = evaluate(model, test_loader)

    print("\n" + "="*50)
    print(f"RESULTS FOR {model_name.upper()}")
    print("="*50)
    print(f"Train Set : MAE = {train_mae:.3f} | RMSE = {train_rmse:.3f}")
    print(f"Val Set   : MAE = {val_mae:.3f} | RMSE = {val_rmse:.3f}")
    print(f"Test Set  : MAE = {test_mae:.3f} | RMSE = {test_rmse:.3f}")
    print("="*50)

    # Save history
    pd.DataFrame(history_records).to_csv(hist_path, index=False)

    # Predict full dataset
    full_loader = DataLoader([smiles_to_graph(r["smiles"], r["measured log solubility in mols per litre"], r["Compound ID"], idx) for idx, r in df_clean.iterrows()], batch_size=batch_size, shuffle=False)
    _, _, all_preds = evaluate(model, full_loader)

    df_clean["gnn_predicted_solubility"] = np.round(all_preds, 3)
    df_clean["gnn_error"] = np.round(df_clean["gnn_predicted_solubility"] - df_clean["measured log solubility in mols per litre"], 3)
    df_clean["gnn_abs_error"] = np.round(np.abs(df_clean["gnn_error"]), 3)
    df_clean.to_csv(pred_path, index=False)
    print(f"Saved predictions to: {pred_path}")

    # Update comparison leaderboard
    summary_path = "results/model_comparison.csv"
    summary_row = {
        "model_name": model_name,
        "architecture": arch,
        "layers": layers,
        "hidden_dim": hidden_dim,
        "pooling": pooling,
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
        if model_name in summary_df["model_name"].values:
            summary_df.loc[summary_df["model_name"] == model_name] = list(summary_row.values())
        else:
            summary_df = pd.concat([summary_df, pd.DataFrame([summary_row])], ignore_index=True)
    else:
        summary_df = pd.DataFrame([summary_row])

    summary_df.to_csv(summary_path, index=False)
    print(f"Updated comparison table: {summary_path}\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, default="deep_gat", choices=["gcn", "gat", "deep_gat"], help="Model architecture")
    parser.add_argument("--epochs", type=int, default=100, help="Training epochs")
    args = parser.parse_args()

    train_and_evaluate_model(model_type=args.model, epochs=args.epochs)

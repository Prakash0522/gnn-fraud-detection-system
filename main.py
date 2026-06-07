"""
Graph Neural Network for Fraud Detection System

A production-quality GNN-based fraud detection system that models user-transaction
graphs using PyTorch Geometric. Supports training, evaluation, and inference
on heterogeneous transaction graphs.

Author: Senior AI/ML Engineer
Date: June 07, 2026
"""

import os
import logging
from typing import Dict, List, Optional, Tuple

import numpy as np
import networkx as nx
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import Adam
from torch.optim.lr_scheduler import ReduceLROnPlateau
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    classification_report,
)

try:
    from torch_geometric.data import Data
    from torch_geometric.nn import GATConv, GCNConv, SAGEConv, BatchNorm
    from torch_geometric.utils import from_networkx, to_undirected
except ImportError:
    raise ImportError("torch_geometric is required. Install via: pip install torch-geometric")

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)


class FraudGNN(nn.Module):
    """Graph Neural Network model for fraud detection using multi-layer architecture."""

    def __init__(
        self,
        in_channels: int,
        hidden_channels: int = 64,
        out_channels: int = 2,
        num_layers: int = 3,
        dropout: float = 0.3,
        conv_type: str = "sage",
    ) -> None:
        super().__init__()
        self.num_layers = num_layers
        self.dropout = dropout

        self.convs = nn.ModuleList()
        self.norms = nn.ModuleList()

        conv_cls = {"gcn": GCNConv, "gat": GATConv, "sage": SAGEConv}.get(conv_type, SAGEConv)

        self.convs.append(conv_cls(in_channels, hidden_channels))
        self.norms.append(BatchNorm(hidden_channels))

        for _ in range(num_layers - 2):
            self.convs.append(conv_cls(hidden_channels, hidden_channels))
            self.norms.append(BatchNorm(hidden_channels))

        self.convs.append(conv_cls(hidden_channels, hidden_channels))
        self.norms.append(BatchNorm(hidden_channels))

        self.classifier = nn.Sequential(
            nn.Linear(hidden_channels, hidden_channels // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_channels // 2, out_channels),
        )

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        for i in range(self.num_layers):
            x = self.convs[i](x, edge_index)
            x = self.norms[i](x)
            x = F.relu(x)
            x = F.dropout(x, p=self.dropout, training=self.training)
        return self.classifier(x)

    def get_embeddings(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        """Extract node embeddings before the classification head."""
        with torch.no_grad():
            for i in range(self.num_layers):
                x = self.convs[i](x, edge_index)
                x = self.norms[i](x)
                x = F.relu(x)
        return x


def generate_synthetic_fraud_graph(
    num_users: int = 1000,
    num_features: int = 16,
    fraud_ratio: float = 0.1,
    avg_edges_per_node: int = 5,
    seed: int = 42,
) -> Data:
    """Generate a synthetic transaction graph for fraud detection."""
    np.random.seed(seed)
    torch.manual_seed(seed)

    G = nx.DiGraph()
    num_fraudsters = int(num_users * fraud_ratio)
    labels = np.zeros(num_users, dtype=np.int64)
    fraud_indices = np.random.choice(num_users, num_fraudsters, replace=False)
    labels[fraud_indices] = 1

    features = np.random.randn(num_users, num_features).astype(np.float32)
    features[fraud_indices] += np.random.randn(num_fraudsters, num_features).astype(np.float32) * 0.5
    features[fraud_indices, 0] += 2.0  # anomalous transaction amount signal
    features[fraud_indices, 1] -= 1.5  # anomalous frequency signal

    for i in range(num_users):
        G.add_node(i)

    edges_src, edges_dst = [], []
    for i in range(num_users):
        n_edges = np.random.poisson(avg_edges_per_node)
        if labels[i] == 1:
            fraud_neighbors = fraud_indices[fraud_indices != i]
            n_fraud_edges = min(max(1, n_edges // 2), len(fraud_neighbors))
            selected_fraud = np.random.choice(fraud_neighbors, n_fraud_edges, replace=False)
            for j in selected_fraud:
                edges_src.append(i)
                edges_dst.append(int(j))

            n_normal = n_edges - n_fraud_edges
            if n_normal > 0:
                normal_pool = np.setdiff1d(np.arange(num_users), np.append(fraud_indices, i))
                if len(normal_pool) > 0:
                    selected_normal = np.random.choice(
                        normal_pool, min(n_normal, len(normal_pool)), replace=False
                    )
                    for j in selected_normal:
                        edges_src.append(i)
                        edges_dst.append(int(j))
        else:
            targets = np.random.choice(
                [x for x in range(num_users) if x != i], min(n_edges, num_users - 1), replace=False
            )
            for j in targets:
                edges_src.append(i)
                edges_dst.append(int(j))

    edge_index = torch.tensor([edges_src, edges_dst], dtype=torch.long)
    edge_index = to_undirected(edge_index)

    x = torch.tensor(features, dtype=torch.float)
    y = torch.tensor(labels, dtype=torch.long)

    n = num_users
    perm = torch.randperm(n)
    train_size, val_size = int(0.6 * n), int(0.2 * n)

    train_mask = torch.zeros(n, dtype=torch.bool)
    val_mask = torch.zeros(n, dtype=torch.bool)
    test_mask = torch.zeros(n, dtype=torch.bool)

    train_mask[perm[:train_size]] = True
    val_mask[perm[train_size : train_size + val_size]] = True
    test_mask[perm[train_size + val_size :]] = True

    data = Data(x=x, edge_index=edge_index, y=y, train_mask=train_mask, val_mask=val_mask, test_mask=test_mask)
    logger.info(
        f"Generated graph: {data.num_nodes} nodes, {data.num_edges} edges, "
        f"{num_fraudsters} fraudsters ({fraud_ratio*100:.1f}%)"
    )
    return data


class FraudDetectionSystem:
    """End-to-end fraud detection system using GNN."""

    def __init__(
        self,
        in_channels: int,
        hidden_channels: int = 64,
        num_layers: int = 3,
        dropout: float = 0.3,
        lr: float = 0.005,
        weight_decay: float = 5e-4,
        conv_type: str = "sage",
        device: Optional[str] = None,
    ) -> None:
        self.device = torch.device(
            device if device else ("cuda" if torch.cuda.is_available() else "cpu")
        )
        self.model = FraudGNN(
            in_channels=in_channels,
            hidden_channels=hidden_channels,
            num_layers=num_layers,
            dropout=dropout,
            conv_type=conv_type,
        ).to(self.device)
        self.optimizer = Adam(self.model.parameters(), lr=lr, weight_decay=weight_decay)
        self.scheduler = ReduceLROnPlateau(self.optimizer, mode="min", patience=10, factor=0.5)
        logger.info(f"Model initialized on {self.device} with {sum(p.numel() for p in self.model.parameters())} params")

    def _compute_class_weights(self, labels: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """Compute inverse frequency class weights for imbalanced data."""
        masked_labels = labels[mask]
        counts = torch.bincount(masked_labels, minlength=2).float()
        weights = counts.sum() / (len(counts) * counts.clamp(min=1))
        return weights.to(self.device)

    def train(self, data: Data, epochs: int = 200, patience: int = 30) -> List[Dict[str, float]]:
        """Train the GNN model with early stopping."""
        data = data.to(self.device)
        class_weights = self._compute_class_weights(data.y, data.train_mask)
        criterion = nn.CrossEntropyLoss(weight=class_weights)

        best_val_loss = float("inf")
        patience_counter = 0
        history: List[Dict[str, float]] = []

        for epoch in range(1, epochs + 1):
            self.model.train()
            self.optimizer.zero_grad()
            out = self.model(data.x, data.edge_index)
            loss = criterion(out[data.train_mask], data.y[data.train_mask])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            self.optimizer.step()

            val_metrics = self.evaluate(data, mask_type="val")
            val_loss = val_metrics["loss"]
            self.scheduler.step(val_loss)

            record = {"epoch": epoch, "train_loss": loss.item(), **{f"val_{k}": v for k, v in val_metrics.items()}}
            history.append(record)

            if val_loss < best_val_loss:
                best_val_loss = val_loss
                patience_counter = 0
                self._best_state = {k: v.cpu().clone() for k, v in self.model.state_dict().items()}
            else:
                patience_counter += 1

            if epoch % 20 == 0 or epoch == 1:
                logger.info(
                    f"Epoch {epoch:03d} | Train Loss: {loss.item():.4f} | "
                    f"Val Loss: {val_loss:.4f} | Val F1: {val_metrics['f1']:.4f} | "
                    f"Val AUC: {val_metrics['auc']:.4f}"
                )

            if patience_counter >= patience:
                logger.info(f"Early stopping at epoch {epoch}")
                break

        if hasattr(self, "_best_state"):
            self.model.load_state_dict(self._best_state)
            self.model.to(self.device)
        return history

    @torch.no_grad()
    def evaluate(self, data: Data, mask_type: str = "test") -> Dict[str, float]:
        """Evaluate model performance on specified data split."""
        self.model.eval()
        data = data.to(self.device)
        mask = getattr(data, f"{mask_type}_mask")

        out = self.model(data.x, data.edge_index)
        loss = F.cross_entropy(out[mask], data.y[mask]).item()
        probs = F.softmax(out[mask], dim=1)
        preds = out[mask].argmax(dim=1).cpu().numpy()
        labels = data.y[mask].cpu().numpy()
        probs_np = probs[:, 1].cpu().numpy()

        try:
            auc = roc_auc_score(labels, probs_np)
        except ValueError:
            auc = 0.0

        return {
            "loss": loss,
            "accuracy": accuracy_score(labels, preds),
            "precision": precision_score(labels, preds, zero_division=0),
            "recall": recall_score(labels, preds, zero_division=0),
            "f1": f1_score(labels, preds, zero_division=0),
            "auc": auc,
        }

    @torch.no_grad()
    def predict(self, data: Data) -> Tuple[np.ndarray, np.ndarray]:
        """Predict fraud probabilities for all nodes."""
        self.model.eval()
        data = data.to(self.device)
        out = self.model(data.x, data.edge_index)
        probs = F.softmax(out, dim=1).cpu().numpy()
        preds = out.argmax(dim=1).cpu().numpy()
        return preds, probs

    def save_model(self, path: str) -> None:
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        torch.save({"model_state": self.model.state_dict()}, path)
        logger.info(f"Model saved to {path}")

    def load_model(self, path: str) -> None:
        checkpoint = torch.load(path, map_location=self.device, weights_only=True)
        self.model.load_state_dict(checkpoint["model_state"])
        logger.info(f"Model loaded from {path}")


def main() -> None:
    """Main execution pipeline for fraud detection."""
    data = generate_synthetic_fraud_graph(num_users=2000, num_features=16, fraud_ratio=0.08, seed=42)

    system = FraudDetectionSystem(
        in_channels=16, hidden_channels=64, num_layers=3, dropout=0.3, lr=0.005, conv_type="sage"
    )

    history = system.train(data, epochs=200, patience=30)

    test_metrics = system.evaluate(data, mask_type="test")
    logger.info("=" * 60)
    logger.info("TEST SET RESULTS")
    for metric, value in test_metrics.items():
        logger.info(f"  {metric:>12s}: {value:.4f}")
    logger.info("=" * 60)

    preds, probs = system.predict(data)
    test_labels = data.y[data.test_mask].numpy()
    test_preds = preds[data.test_mask.numpy()]
    logger.info("\n" + classification_report(test_labels, test_preds, target_names=["Legitimate", "Fraud"]))

    system.save_model("models/fraud_gnn.pt")


if __name__ == "__main__":
    main()
# 🕵️‍♂️ GNN Fraud Detection System

[![Python 3.8+](https://img.shields.io/badge/Python-3.8%2B-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](https://opensource.org/licenses/MIT)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-ee4c2c.svg)](https://pytorch.org/)
[![PyG](https://img.shields.io/badge/PyTorch%20Geometric-2.4%2B-3C2179.svg)](https://pyg.org/)

A Graph Neural Network-based fraud detection system that models complex user-transaction relationships as heterogeneous graphs, leveraging the power of PyTorch Geometric to identify fraudulent activities with high accuracy and interpretability.

---

## 📋 Overview

Traditional fraud detection systems rely on tabular feature engineering, often missing the rich relational patterns between users, transactions, merchants, and devices. **gnn-fraud-detection-system** addresses this by constructing a heterogeneous graph where entities are nodes and their interactions are edges, then applying state-of-the-art GNN architectures to learn structural and behavioral patterns indicative of fraud.

The system ingests raw transaction data, builds a dynamic user-transaction graph, and classifies nodes/edges as fraudulent or legitimate using message-passing neural networks. This approach captures multi-hop neighborhood context — such as shared devices, common merchants, or unusual transaction chains — that flat feature vectors cannot represent.

### Why GNNs for Fraud Detection?

- **Relational Reasoning**: Fraudsters often operate in rings; GNNs naturally capture collaborative fraud patterns across connected entities.
- **Inductive Learning**: Generalizes to unseen nodes and graph structures, critical for detecting novel fraud schemes.
- **Feature Propagation**: Aggregates information from multi-hop neighborhoods, enriching each node's representation with contextual signals.

---

## ✨ Features

- **🔗 Heterogeneous Graph Construction** — Automatically builds multi-relational graphs from raw transaction logs with configurable node types (users, merchants, devices, IPs) and edge types (transactions, logins, transfers).

- **🧠 Multiple GNN Architectures** — Supports GraphSAGE, GAT (Graph Attention Networks), GCN, and HGT (Heterogeneous Graph Transformer) with easy architecture swapping via configuration.

- **⚖️ Imbalanced Learning Strategies** — Built-in support for focal loss, class-weighted sampling, SMOTE-based graph augmentation, and neighbor-aware oversampling to handle the extreme class imbalance inherent in fraud datasets.

- **📊 Comprehensive Evaluation Suite** — Generates precision-recall curves, ROC-AUC analysis, confusion matrices, and threshold-tuned metrics optimized for fraud detection KPIs (minimizing false negatives while controlling false positives).

- **🔍 Explainability & Interpretability** — Integrated GNNExplainer and attention visualization to identify which nodes, edges, and features contributed most to a fraud prediction, supporting compliance and audit requirements.

- **⚡ Scalable Mini-Batch Training** — Leverages PyG's NeighborLoader for mini-batch training on large-scale graphs with millions of nodes, enabling training on commodity GPUs.

- **🔄 Temporal Graph Support** — Models time-aware transaction sequences with temporal edge features and supports snapshot-based dynamic graph evolution for detecting emerging fraud patterns.

- **🐳 Production-Ready Pipeline** — Includes Docker support, REST API inference endpoint, model versioning, and batch/real-time prediction modes.

---

## 🏗️ Architecture
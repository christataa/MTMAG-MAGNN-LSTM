"""
MAGNN with Spatial Adjacency Only (GMAN-Style)
===============================================
Trains MAGNN using ONLY the spatial (distance-based) adjacency matrix.
No multi-aspect fusion - pure geographic/spatial graph structure.

Comparison with MTMAG:
- MTMAG: Uses W = α·A_spatial + (1-α)·B_functional (multi-aspect fusion)
- GMAN-Style: Uses A_spatial only (distance-based connections)

This allows us to compare the impact of multi-aspect fusion vs spatial-only.
"""
import os
import sys
import json
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Dict, List, Tuple, Optional

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

from model import MAGNNRegressor
from data_pipeline import DataPipeline, Config as DPConfig
from graph_utils import build_multi_view_from_csv, extract_segments_with_coords

ROOT = os.path.dirname(os.path.abspath(__file__))
OUTPUTS_DIR = os.path.join(ROOT, 'outputs', 'gman_magnn')
os.makedirs(OUTPUTS_DIR, exist_ok=True)

# ============================================================================
# METRICS COMPUTATION
# ============================================================================

def compute_metrics(preds: np.ndarray, trues: np.ndarray, scale: float = 1.0) -> Dict[str, float]:
    """Compute MSE, RMSE, MAE, R², MAPE"""
    preds = np.asarray(preds).ravel() * float(scale)
    trues = np.asarray(trues).ravel() * float(scale)

    mse = float(np.mean((preds - trues) ** 2))
    rmse = float(np.sqrt(mse))
    mae = float(np.mean(np.abs(preds - trues)))

    ss_res = float(np.sum((trues - preds) ** 2))
    ss_tot = float(np.sum((trues - np.mean(trues)) ** 2))
    r2 = 1.0 - (ss_res / ss_tot) if ss_tot > 0 else float('nan')

    mask = trues != 0
    if mask.sum() == 0:
        mape = float('inf')
    else:
        mape = float(np.mean(np.abs((trues[mask] - preds[mask]) / trues[mask])) * 100.0)

    return {
        'MSE': mse,
        'RMSE': rmse,
        'MAE': mae,
        'R2': r2,
        'MAPE%': mape
    }

# ============================================================================
# MANDATORY PREPROCESSING
# ============================================================================

def add_trip_totals(df):
    """MANDATORY PREPROCESSING - DO NOT MODIFY"""
    df = df.copy()
    df['travel_time_sec'] = df['travel_time_sec'].astype(float)
    df['distance_m'] = df['distance_m'].astype(float)
    df['timestamp'] = pd.to_datetime(df['timestamp'])
    df['date'] = df['timestamp'].dt.date

    df['trip_key'] = (
        df['trip_id'].astype(str) + '_' +
        df['date'].astype(str) + '_' +
        df['originStopName'].astype(str) + '_' +
        df['destinationStopName'].astype(str)
    )

    trip_totals = df.groupby('trip_key').agg(
        total_travel_time_sec=('travel_time_sec', 'sum'),
        total_distance_km=('distance_m', 'sum')
    ).reset_index()

    df_agg = df.merge(trip_totals, on='trip_key', how='left')
    return df_agg

# ============================================================================
# SPATIAL-ONLY GRAPH CONSTRUCTION
# ============================================================================

def build_spatial_only_graph(train_csv: str,
                             epsilon: float = 0.1,
                             max_rows: Optional[int] = None) -> Tuple[np.ndarray, List[str], pd.DataFrame]:
    """
    Build SPATIAL-ONLY adjacency matrix (distance-based).

    Unlike MTMAG which fuses spatial + functional, this uses ONLY spatial adjacency.

    Args:
        train_csv: Path to training data
        epsilon: Sparsity threshold for edge weights
        max_rows: Optional row limit

    Returns:
        (A_spatial, segment_list, context_dataframe)
    """
    print("\n" + "="*70)
    print("SPATIAL-ONLY GRAPH CONSTRUCTION (GMAN-STYLE)")
    print("="*70)

    if not os.path.exists(train_csv):
        print(f"⚠️  Training data not found: {train_csv}")
        eye = np.eye(1, dtype=np.float32)
        return eye, ["dummy"], pd.DataFrame()

    print(f"\n📊 Loading data from: {train_csv}")
    if max_rows:
        print(f"   Using {max_rows:,} row sample")

    df = pd.read_csv(train_csv, nrows=max_rows, low_memory=False)
    print(f"   Loaded {len(df):,} rows")

    # Extract segments
    print(f"\n   Extracting segments from training data...")
    df_seg, _ = extract_segments_with_coords(df)
    segment_list = df_seg['segment_id'].unique().tolist()
    print(f"   ✓ Found {len(segment_list)} unique segments")

    # Build multi-view adjacencies (we'll only use A)
    print(f"\n   Building spatial adjacency matrix...")
    A, B, C, ctx_df, feature_names = build_multi_view_from_csv(
        train_csv,
        segment_list,
        epsilon_A=epsilon,
        epsilon_B=epsilon,
        max_rows=max_rows
    )

    print(f"   ✓ A (Spatial adjacency): {A.shape}")
    print(f"      - Based on: Haversine distance between segment coordinates")
    print(f"      - Sparsity threshold: {epsilon}")
    print(f"   ℹ️  Note: Functional adjacency (B) was computed but NOT used")

    # Statistics for spatial adjacency only
    N = len(segment_list)
    num_edges_A = np.sum(A > 0) - N
    density_A = num_edges_A / (N * (N - 1)) if N > 1 else 0.0
    avg_degree_A = np.mean(np.sum(A > 0, axis=1) - 1)

    print(f"\n{'='*70}")
    print(f"✓ SPATIAL-ONLY GRAPH CONSTRUCTION COMPLETE")
    print(f"{'='*70}")
    print(f"   Graph Statistics:")
    print(f"      Total segments (nodes): {N}")
    print(f"      Spatial edges:          {int(num_edges_A)}")
    print(f"      Graph density:          {density_A:.4f}")
    print(f"      Avg degree:             {avg_degree_A:.2f}")

    print(f"\n   Output:")
    print(f"      → A: Spatial adjacency (distance-based, used for MAGNN)")

    return A.astype(np.float32), segment_list, ctx_df


def build_station_adjacency_from_segments(segment_adjacency: np.ndarray,
                                          segment_list: List[str],
                                          station_list: List[str]) -> np.ndarray:
    """Aggregate segment-level adjacency to station-level."""
    print(f"\n🔄 Aggregating segment-level graph to station-level...")
    print(f"   Segments: {len(segment_list)} -> Stations: {len(station_list)}")

    M = len(station_list)
    station_adj = np.zeros((M, M), dtype=np.float32)
    station_to_idx = {str(s): i for i, s in enumerate(station_list)}

    segment_to_stations = {}
    for seg in segment_list:
        if '->' in seg:
            parts = seg.split('->')
            if len(parts) == 2:
                origin, dest = parts[0], parts[1]
                segment_to_stations[seg] = (origin, dest)

    print(f"   Parsed {len(segment_to_stations)}/{len(segment_list)} segments")

    for i, seg_i in enumerate(segment_list):
        if seg_i not in segment_to_stations:
            continue
        origin_i, dest_i = segment_to_stations[seg_i]
        station_i_origin = station_to_idx.get(origin_i)
        station_i_dest = station_to_idx.get(dest_i)

        for j, seg_j in enumerate(segment_list):
            if seg_j not in segment_to_stations:
                continue
            origin_j, dest_j = segment_to_stations[seg_j]
            station_j_origin = station_to_idx.get(origin_j)
            station_j_dest = station_to_idx.get(dest_j)

            weight = segment_adjacency[i, j]

            if weight > 0:
                if station_i_origin is not None and station_j_origin is not None:
                    station_adj[station_i_origin, station_j_origin] = max(
                        station_adj[station_i_origin, station_j_origin], weight
                    )
                if station_i_origin is not None and station_j_dest is not None:
                    station_adj[station_i_origin, station_j_dest] = max(
                        station_adj[station_i_origin, station_j_dest], weight
                    )
                if station_i_dest is not None and station_j_origin is not None:
                    station_adj[station_i_dest, station_j_origin] = max(
                        station_adj[station_i_dest, station_j_origin], weight
                    )
                if station_i_dest is not None and station_j_dest is not None:
                    station_adj[station_i_dest, station_j_dest] = max(
                        station_adj[station_i_dest, station_j_dest], weight
                    )

    np.fill_diagonal(station_adj, 1.0)
    row_sum = station_adj.sum(axis=1, keepdims=True) + 1e-8
    station_adj = station_adj / row_sum

    num_edges = np.sum(station_adj > 0) - M
    print(f"   ✓ Station-level adjacency created")
    print(f"      Non-zero edges: {int(num_edges)}")
    print(f"      Density: {num_edges / (M * (M - 1)) if M > 1 else 0:.4f}")

    return station_adj

# ============================================================================
# VISUALIZATION
# ============================================================================

def visualize_adjacency(adj: np.ndarray, station_list: List[str]):
    """Visualize spatial adjacency matrix"""
    print("\n🎨 Generating adjacency matrix visualization...")

    fig, axes = plt.subplots(1, 2, figsize=(16, 7))

    sns.heatmap(adj, cmap='YlOrRd', ax=axes[0], cbar_kws={'label': 'Weight'})
    axes[0].set_title(f'Spatial Adjacency Matrix ({len(station_list)} nodes)', fontsize=14, fontweight='bold')
    axes[0].set_xlabel('Destination Node')
    axes[0].set_ylabel('Origin Node')

    degrees = np.sum(adj > 0, axis=1) - 1
    axes[1].hist(degrees, bins=20, color='steelblue', edgecolor='black', alpha=0.7)
    axes[1].set_title('Node Degree Distribution', fontsize=14, fontweight='bold')
    axes[1].set_xlabel('Degree (Number of Connections)')
    axes[1].set_ylabel('Frequency')
    axes[1].grid(axis='y', alpha=0.3)

    plt.tight_layout()
    save_path = os.path.join(OUTPUTS_DIR, 'spatial_adjacency_visualization.png')
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"   ✓ Saved: {save_path}")
    plt.close()

def visualize_training_history(history: Dict[str, List[float]]):
    """Visualize training and validation loss"""
    print("\n🎨 Generating training history visualization...")

    fig, ax = plt.subplots(1, 1, figsize=(10, 6))

    epochs = range(1, len(history['train_loss']) + 1)
    ax.plot(epochs, history['train_loss'], 'b-o', label='Training Loss', linewidth=2, markersize=4)
    if 'val_loss' in history and history['val_loss']:
        ax.plot(epochs, history['val_loss'], 'r-s', label='Validation Loss', linewidth=2, markersize=4)

    ax.set_title('MAGNN Training History (Spatial Only)', fontsize=14, fontweight='bold')
    ax.set_xlabel('Epoch', fontsize=12)
    ax.set_ylabel('Loss (MSE)', fontsize=12)
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    save_path = os.path.join(OUTPUTS_DIR, 'training_history.png')
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"   ✓ Saved: {save_path}")
    plt.close()

def visualize_predictions(trues: np.ndarray, preds: np.ndarray):
    """Visualize prediction accuracy"""
    print("\n🎨 Generating prediction visualization...")

    fig, axes = plt.subplots(1, 2, figsize=(16, 6))

    axes[0].scatter(trues, preds, alpha=0.5, s=20, c='steelblue', edgecolors='navy', linewidth=0.5)
    min_val = min(trues.min(), preds.min())
    max_val = max(trues.max(), preds.max())
    axes[0].plot([min_val, max_val], [min_val, max_val], 'r--', linewidth=2, label='Perfect Prediction')
    axes[0].set_xlabel('True Values', fontsize=12)
    axes[0].set_ylabel('Predicted Values', fontsize=12)
    axes[0].set_title('Prediction Accuracy', fontsize=14, fontweight='bold')
    axes[0].legend(fontsize=11)
    axes[0].grid(True, alpha=0.3)

    residuals = preds - trues
    axes[1].hist(residuals, bins=50, color='coral', edgecolor='black', alpha=0.7)
    axes[1].axvline(0, color='red', linestyle='--', linewidth=2, label='Zero Error')
    axes[1].set_xlabel('Residual (Predicted - True)', fontsize=12)
    axes[1].set_ylabel('Frequency', fontsize=12)
    axes[1].set_title('Residual Distribution', fontsize=14, fontweight='bold')
    axes[1].legend(fontsize=11)
    axes[1].grid(axis='y', alpha=0.3)

    plt.tight_layout()
    save_path = os.path.join(OUTPUTS_DIR, 'prediction_analysis.png')
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"   ✓ Saved: {save_path}")
    plt.close()

# ============================================================================
# TRAINING
# ============================================================================

def train_epoch(model: nn.Module, dataloader: DataLoader, optimizer: torch.optim.Optimizer,
               criterion: nn.Module, adj: torch.Tensor, device: torch.device) -> float:
    """Train for one epoch"""
    model.train()
    total_loss = 0.0
    num_batches = 0

    for batch in dataloader:
        X = batch['X_seq'].to(device)
        y = batch['y'].to(device)
        node_idx = batch['node_idx'].to(device)

        optimizer.zero_grad()
        pred = model(X, node_idx, adj, adj_views=None)  # No multi-view for spatial-only
        loss = criterion(pred, y)

        if not torch.isfinite(loss):
            print(f"⚠️  Warning: Non-finite loss detected, skipping batch")
            continue

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=0.5)
        optimizer.step()

        total_loss += loss.item()
        num_batches += 1

    return total_loss / num_batches if num_batches > 0 else 0.0

def evaluate(model: nn.Module, dataloader: DataLoader, criterion: nn.Module,
            adj: torch.Tensor, device: torch.device) -> Tuple[float, np.ndarray, np.ndarray]:
    """Evaluate model"""
    model.eval()
    total_loss = 0.0
    num_batches = 0
    all_preds = []
    all_trues = []

    with torch.no_grad():
        for batch in dataloader:
            X = batch['X_seq'].to(device)
            y = batch['y'].to(device)
            node_idx = batch['node_idx'].to(device)

            pred = model(X, node_idx, adj, adj_views=None)
            loss = criterion(pred, y)

            total_loss += loss.item()
            num_batches += 1

            all_preds.append(pred.cpu().numpy())
            all_trues.append(y.cpu().numpy())

    avg_loss = total_loss / num_batches if num_batches > 0 else 0.0
    preds = np.concatenate(all_preds) if all_preds else np.array([])
    trues = np.concatenate(all_trues) if all_trues else np.array([])

    return avg_loss, preds, trues

# ============================================================================
# MAIN PIPELINE
# ============================================================================

def main():
    print("="*70)
    print("MAGNN WITH SPATIAL ADJACENCY ONLY (GMAN-STYLE)")
    print("="*70)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"\n🖥️  Device: {device}")

    # Paths
    train_csv = os.path.join(ROOT, 'data', 'raw', 'train.csv')
    val_csv = os.path.join(ROOT, 'data', 'raw', 'val.csv')
    test_csv = os.path.join(ROOT, 'data', 'raw', 'test.csv')

    if not os.path.exists(train_csv):
        print(f"\n❌ Training data not found: {train_csv}")
        return 1

    # Step 1: Data Preparation
    print("\n" + "="*70)
    print("STEP 1: DATA PREPARATION")
    print("="*70)

    SAMPLE_SIZE = 20000
    print(f"\n⚡ SAMPLE MODE: Using {SAMPLE_SIZE:,} random samples")

    # STEP 1A: Mandatory Preprocessing
    print(f"\n🔧 STEP 1A: MANDATORY PREPROCESSING (add_trip_totals)")
    print(f"="*70)

    print(f"\n📂 Loading and preprocessing training data...")
    df_train_raw = pd.read_csv(train_csv, nrows=SAMPLE_SIZE, low_memory=False)
    print(f"   Loaded {len(df_train_raw):,} raw training rows")

    df_train_preprocessed = add_trip_totals(df_train_raw)
    print(f"   ✓ Applied add_trip_totals preprocessing")

    if 'travel_time_sec' not in df_train_preprocessed.columns:
        raise ValueError("Target column 'travel_time_sec' missing after preprocessing!")
    print(f"   ✓ Target column 'travel_time_sec' confirmed present")

    temp_train_path = os.path.join(ROOT, 'data', 'raw', 'temp_train_preprocessed.csv')
    df_train_preprocessed.to_csv(temp_train_path, index=False)
    print(f"   ✓ Saved preprocessed training data")

    # Preprocess validation data
    temp_val_path = None
    if os.path.exists(val_csv):
        print(f"\n📂 Loading and preprocessing validation data...")
        df_val_raw = pd.read_csv(val_csv, nrows=5000, low_memory=False)
        print(f"   Loaded {len(df_val_raw):,} raw validation rows")

        df_val_preprocessed = add_trip_totals(df_val_raw)
        print(f"   ✓ Applied add_trip_totals preprocessing")

        if 'travel_time_sec' in df_val_preprocessed.columns:
            temp_val_path = os.path.join(ROOT, 'data', 'raw', 'temp_val_preprocessed.csv')
            df_val_preprocessed.to_csv(temp_val_path, index=False)
            print(f"   ✓ Saved preprocessed validation data")

    # Preprocess test data
    temp_test_path = None
    if os.path.exists(test_csv):
        print(f"\n📂 Loading and preprocessing test data...")
        df_test_raw = pd.read_csv(test_csv, nrows=5000, low_memory=False)
        print(f"   Loaded {len(df_test_raw):,} raw test rows")

        df_test_preprocessed = add_trip_totals(df_test_raw)
        print(f"   ✓ Applied add_trip_totals preprocessing")

        if 'travel_time_sec' in df_test_preprocessed.columns:
            temp_test_path = os.path.join(ROOT, 'data', 'raw', 'temp_test_preprocessed.csv')
            df_test_preprocessed.to_csv(temp_test_path, index=False)
            print(f"   ✓ Saved preprocessed test data")

    # STEP 1B: Fit Pipeline
    print(f"\n🔧 STEP 1B: FITTING PIPELINE")
    print(f"="*70)

    cfg = DPConfig(seq_len=12, pred_horizon=1, batch_size=64, num_workers=0, max_rows=None)
    pipeline = DataPipeline(cfg)
    extra_csvs = [p for p in [temp_val_path, temp_test_path] if p]
    if extra_csvs:
        print(f"\n🔗 Augmenting station index with {len(extra_csvs)} extra datasets for overlap")
    meta = pipeline.fit(temp_train_path, extra_station_csvs=extra_csvs)

    station_list = meta['stations']
    feature_cols = meta['feature_cols']

    print(f"\n✓ Pipeline fitted successfully:")
    print(f"   Stations (nodes): {len(station_list)}")
    print(f"   Features: {len(feature_cols)}")

    # STEP 1C: Transform Datasets
    print(f"\n🔧 STEP 1C: TRANSFORMING DATASETS")
    print(f"="*70)

    train_ds = pipeline.transform(temp_train_path, dataset_name="train")
    print(f"\n✓ Training samples: {len(train_ds)}")

    val_ds = None
    if temp_val_path:
        val_ds = pipeline.transform(temp_val_path, dataset_name="validation")
        if len(val_ds) > 0:
            print(f"✓ Validation samples: {len(val_ds)}")
        else:
            val_ds = None

    test_ds = None
    if temp_test_path:
        test_ds = pipeline.transform(temp_test_path, dataset_name="test")
        if len(test_ds) > 0:
            print(f"✓ Test samples: {len(test_ds)}")
        else:
            test_ds = None

    # Cleanup
    print(f"\n🧹 Cleaning up temporary files...")
    if os.path.exists(temp_train_path):
        os.remove(temp_train_path)
    if temp_val_path and os.path.exists(temp_val_path):
        os.remove(temp_val_path)
    if temp_test_path and os.path.exists(temp_test_path):
        os.remove(temp_test_path)
    print(f"   ✓ Temporary files removed")

    # Create dataloaders
    train_loader = DataLoader(train_ds, batch_size=cfg.batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=cfg.batch_size, shuffle=False, num_workers=0) if val_ds else None
    test_loader = DataLoader(test_ds, batch_size=cfg.batch_size, shuffle=False, num_workers=0) if test_ds else None

    # Step 2: Build Spatial-Only Graph
    print("\n" + "="*70)
    print("STEP 2: SPATIAL-ONLY GRAPH CONSTRUCTION")
    print("="*70)

    EPSILON = 0.1

    # Build spatial-only graph
    A_spatial_seg, segment_list_extracted, ctx_df = build_spatial_only_graph(
        train_csv,
        epsilon=EPSILON,
        max_rows=SAMPLE_SIZE
    )

    # Aggregate to station-level
    adj_np = build_station_adjacency_from_segments(
        A_spatial_seg,
        segment_list_extracted,
        station_list
    )

    adj = torch.FloatTensor(adj_np).to(device)

    print(f"\n{'='*70}")
    print(f"✓ SPATIAL-ONLY GRAPH COMPLETE")
    print(f"{'='*70}")
    print(f"\n   Comparison with MTMAG:")
    print(f"   • MTMAG: W = α·A_spatial + (1-α)·B_functional")
    print(f"   • This:  W = A_spatial only")
    print(f"\n   Station-level adjacency: {adj.shape}")
    print(f"   → MAGNN will use spatial connections only")

    visualize_adjacency(adj_np, station_list)

    # Step 3: Initialize Model
    print("\n" + "="*70)
    print("STEP 3: MODEL INITIALIZATION")
    print("="*70)

    model = MAGNNRegressor(
        num_nodes=len(station_list),
        in_feat_dim=len(feature_cols),
        g_hidden_dim=32,
        g_heads=2,
        g_layers=1,
        dropout=0.3,
        temporal_pooling='mean',
        use_multi_mask=False,
        num_views=1
    ).to(device)

    total_params = sum(p.numel() for p in model.parameters())
    print(f"\n🤖 Model Architecture:")
    print(f"   Total parameters: {total_params:,}")
    print(f"   Graph input: Spatial adjacency ONLY (distance-based)")
    print(f"   Multi-aspect fusion: DISABLED")

    # Step 4: Training
    print("\n" + "="*70)
    print("STEP 4: TRAINING")
    print("="*70)

    criterion = nn.MSELoss()
    BASE_LR = 5e-5
    WARMUP_EPOCHS = 5

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=BASE_LR,
        weight_decay=1e-3,
        betas=(0.9, 0.999),
        eps=1e-8
    )

    def lr_lambda(epoch):
        if epoch < WARMUP_EPOCHS:
            return (epoch + 1) / WARMUP_EPOCHS
        else:
            progress = (epoch - WARMUP_EPOCHS) / max(1, num_epochs - WARMUP_EPOCHS)
            return 0.5 * (1.0 + np.cos(np.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    num_epochs = 100
    best_val_loss = float('inf')
    history = {'train_loss': [], 'val_loss': []}
    patience_counter = 0
    patience = 25

    print(f"\n🏋️  Training Configuration:")
    print(f"   Learning rate: {BASE_LR:.6f}")
    print(f"   Epochs: {num_epochs}")
    print(f"   Patience: {patience}")

    for epoch in range(num_epochs):
        train_loss = train_epoch(model, train_loader, optimizer, criterion, adj, device)
        history['train_loss'].append(train_loss)

        scheduler.step()
        current_lr = optimizer.param_groups[0]['lr']

        if val_loader:
            val_loss, _, _ = evaluate(model, val_loader, criterion, adj, device)
            history['val_loss'].append(val_loss)

            MIN_DELTA = 1e-5
            if val_loss < best_val_loss - MIN_DELTA:
                best_val_loss = val_loss
                patience_counter = 0
                torch.save({
                    'model': model.state_dict(),
                    'meta': meta,
                    'epoch': epoch,
                    'val_loss': val_loss
                }, os.path.join(OUTPUTS_DIR, 'best_model.pt'))
            else:
                patience_counter += 1

            if (epoch + 1) % 5 == 0 or epoch < WARMUP_EPOCHS:
                phase = "WARMUP" if epoch < WARMUP_EPOCHS else "TRAIN"
                print(f"   [{phase}] Epoch {epoch+1}/{num_epochs} - Train: {train_loss:.6f}, Val: {val_loss:.6f}, LR: {current_lr:.7f}")

            if patience_counter >= patience:
                print(f"\n✓ Early stopping at epoch {epoch+1}")
                print(f"   Best validation loss: {best_val_loss:.6f}")
                break
        else:
            if (epoch + 1) % 5 == 0 or epoch < WARMUP_EPOCHS:
                phase = "WARMUP" if epoch < WARMUP_EPOCHS else "TRAIN"
                print(f"   [{phase}] Epoch {epoch+1}/{num_epochs} - Train: {train_loss:.6f}, LR: {current_lr:.7f}")

    print(f"\n✓ Training complete!")
    if val_loader:
        print(f"   Best validation loss: {best_val_loss:.6f}")

    visualize_training_history(history)

    # Load best model
    if val_loader and os.path.exists(os.path.join(OUTPUTS_DIR, 'best_model.pt')):
        checkpoint = torch.load(os.path.join(OUTPUTS_DIR, 'best_model.pt'))
        model.load_state_dict(checkpoint['model'])
        print("\n✓ Loaded best model from checkpoint")

    # Step 5: Evaluation
    print("\n" + "="*70)
    print("STEP 5: EVALUATION")
    print("="*70)

    # Evaluate on validation set
    if val_loader and len(val_ds) > 0:
        print(f"\n📊 Evaluating on validation set")
        val_loss, val_preds, val_trues = evaluate(model, val_loader, criterion, adj, device)

        if hasattr(pipeline, 'denormalize') and pipeline.normalize_targets:
            print(f"\n🔄 Denormalizing predictions...")
            print(f"   Using: mean={pipeline.target_mean:.2f}s, std={pipeline.target_std:.2f}s")
            val_preds_denorm = pipeline.denormalize(val_preds)
            val_trues_denorm = pipeline.denormalize(val_trues)
        else:
            val_preds_denorm = val_preds
            val_trues_denorm = val_trues

        metrics = compute_metrics(val_preds_denorm, val_trues_denorm, scale=1.0)

        print(f"\n📈 VALIDATION SET METRICS (Spatial-Only):")
        print("="*70)
        for key, value in metrics.items():
            if key == 'MAPE%':
                print(f"   {key:8s}: {value:10.2f}%")
            elif key == 'R2':
                status = "✓" if value > 0.5 else "⚠️"
                print(f"   {key:8s}: {value:10.6f}  {status}")
            else:
                print(f"   {key:8s}: {value:10.6f}")

        # Save validation metrics
        val_metrics_path = os.path.join(OUTPUTS_DIR, 'val_metrics.json')
        with open(val_metrics_path, 'w') as f:
            json.dump(metrics, f, indent=2)
        print(f"\n💾 Saved validation metrics: {val_metrics_path}")

        visualize_predictions(val_trues_denorm, val_preds_denorm)

        # Interpretation
        print("\n" + "="*70)
        print("VALIDATION INTERPRETATION")
        print("="*70)

        r2 = metrics['R2']
        if r2 > 0.9:
            print(f"   R² = {r2:.4f}  →  EXCELLENT model fit! ✨")
        elif r2 > 0.7:
            print(f"   R² = {r2:.4f}  →  Good model fit ✓")
        elif r2 > 0.5:
            print(f"   R² = {r2:.4f}  →  Moderate model fit")
        else:
            print(f"   R² = {r2:.4f}  →  Poor model fit (needs improvement)")

        mape = metrics['MAPE%']
        if mape < 10:
            print(f"   MAPE = {mape:.2f}%  →  EXCELLENT accuracy ✨")
        elif mape < 20:
            print(f"   MAPE = {mape:.2f}%  →  Good accuracy ✓")
        elif mape < 50:
            print(f"   MAPE = {mape:.2f}%  →  Acceptable accuracy")
        else:
            print(f"   MAPE = {mape:.2f}%  →  High error (review data normalization)")

        print(f"   RMSE = {metrics['RMSE']:.6f}  →  Average prediction error")

    # Evaluate on test set
    if test_loader and len(test_ds) > 0:
        print(f"\n📊 Evaluating on test set")
        test_loss, test_preds, test_trues = evaluate(model, test_loader, criterion, adj, device)

        if hasattr(pipeline, 'denormalize') and pipeline.normalize_targets:
            print(f"\n🔄 Denormalizing predictions...")
            print(f"   Using: mean={pipeline.target_mean:.2f}s, std={pipeline.target_std:.2f}s")
            test_preds_denorm = pipeline.denormalize(test_preds)
            test_trues_denorm = pipeline.denormalize(test_trues)
        else:
            test_preds_denorm = test_preds
            test_trues_denorm = test_trues

        test_metrics = compute_metrics(test_preds_denorm, test_trues_denorm, scale=1.0)

        print(f"\n📈 TEST SET METRICS (Spatial-Only):")
        print("="*70)
        for key, value in test_metrics.items():
            if key == 'MAPE%':
                print(f"   {key:8s}: {value:10.2f}%")
            elif key == 'R2':
                status = "✓" if value > 0.5 else "⚠️"
                print(f"   {key:8s}: {value:10.6f}  {status}")
            else:
                print(f"   {key:8s}: {value:10.6f}")

        # Save test metrics
        test_metrics_path = os.path.join(OUTPUTS_DIR, 'test_metrics.json')
        with open(test_metrics_path, 'w') as f:
            json.dump(test_metrics, f, indent=2)
        print(f"\n💾 Saved test metrics: {test_metrics_path}")

        # Interpretation
        print("\n" + "="*70)
        print("TEST INTERPRETATION")
        print("="*70)

        r2 = test_metrics['R2']
        if r2 > 0.9:
            print(f"   R² = {r2:.4f}  →  EXCELLENT model fit! ✨")
        elif r2 > 0.7:
            print(f"   R² = {r2:.4f}  ��  Good model fit ✓")
        elif r2 > 0.5:
            print(f"   R² = {r2:.4f}  →  Moderate model fit")
        else:
            print(f"   R² = {r2:.4f}  →  Poor model fit (needs improvement)")

        mape = test_metrics['MAPE%']
        if mape < 10:
            print(f"   MAPE = {mape:.2f}%  →  EXCELLENT accuracy ✨")
        elif mape < 20:
            print(f"   MAPE = {mape:.2f}%  →  Good accuracy ✓")
        elif mape < 50:
            print(f"   MAPE = {mape:.2f}%  →  Acceptable accuracy")
        else:
            print(f"   MAPE = {mape:.2f}%  →  High error (review data normalization)")

        print(f"   RMSE = {test_metrics['RMSE']:.6f}  →  Average prediction error")

    elif not val_loader and not test_loader:
        print(f"\n⚠️  WARNING: No validation or test data available for evaluation")
        print(f"   Creating placeholder metrics file")

        placeholder_metrics = {
            'MSE': 0.0,
            'RMSE': 0.0,
            'MAE': 0.0,
            'R2': 0.0,
            'MAPE%': 0.0,
            'note': 'No evaluation possible - no overlapping stations between train and val/test'
        }
        metrics_path = os.path.join(OUTPUTS_DIR, 'test_metrics.json')
        with open(metrics_path, 'w') as f:
            json.dump(placeholder_metrics, f, indent=2)
        print(f"💾 Saved placeholder metrics: {metrics_path}")

    # Final summary
    print("\n" + "="*70)
    print("PIPELINE COMPLETE ✅")
    print("="*70)
    print(f"\n📁 All outputs saved to: {OUTPUTS_DIR}")
    print(f"\nGenerated files:")
    print(f"   • best_model.pt - Trained MAGNN model (spatial-only)")
    if val_loader and len(val_ds) > 0:
        print(f"   • val_metrics.json - Validation performance metrics")
    if test_loader and len(test_ds) > 0:
        print(f"   • test_metrics.json - Test performance metrics")
    print(f"   • spatial_adjacency_visualization.png - Graph structure")
    print(f"   • training_history.png - Training curves")
    print(f"   • prediction_analysis.png - Prediction accuracy")

    print(f"\n💡 Comparison:")
    print(f"   Compare these results with outputs/mtmag_magnn/ to see")
    print(f"   the impact of multi-aspect fusion vs spatial-only adjacency.")

    if val_loader and test_loader:
        print(f"\n📊 Quick Comparison:")
        if 'val_ds' in locals() and 'test_ds' in locals():
            print(f"   Validation samples: {len(val_ds)}")
            print(f"   Test samples: {len(test_ds)}")

    return 0

if __name__ == '__main__':
    sys.exit(main())

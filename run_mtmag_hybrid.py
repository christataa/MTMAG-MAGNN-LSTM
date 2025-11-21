"""
MAGNN+LSTM Hybrid Model Pipeline with MTMAG Graph Construction
Outputs: Model Performance Metrics (MSE, RMSE, MAE, R², MAPE), Graph Visualizations, Spatial Embeddings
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

from model import MAGNNWithLSTM  # Hybrid MAGNN+LSTM model
from data_pipeline import DataPipeline, Config as DPConfig
from graph_utils import build_mtmag_spatio_functional_adjacency_from_csv, build_multi_view_from_csv

ROOT = os.path.dirname(os.path.abspath(__file__))
OUTPUTS_DIR = os.path.join(ROOT, 'outputs', 'mtmag_hybrid')
os.makedirs(OUTPUTS_DIR, exist_ok=True)

# ============================================================================
# METRICS COMPUTATION
# ============================================================================

def compute_metrics(preds: np.ndarray, trues: np.ndarray, scale: float = 1.0) -> Dict[str, float]:
    """Compute MSE, RMSE, MAE, R², MAPE

    Args:
        preds: Predicted values (in model/unit space)
        trues: True values (in model/unit space)
        scale: Multiply both preds and trues by this factor before metrics.
               Use 1.0 when values are already in seconds; use 86400.0 if values are in fractional days.
    """
    # Apply explicit scaling for metrics
    preds = np.asarray(preds).ravel() * float(scale)
    trues = np.asarray(trues).ravel() * float(scale)

    # MSE, RMSE, MAE
    mse = float(np.mean((preds - trues) ** 2))
    rmse = float(np.sqrt(mse))
    mae = float(np.mean(np.abs(preds - trues)))

    # R² (coefficient of determination)
    ss_res = float(np.sum((trues - preds) ** 2))
    ss_tot = float(np.sum((trues - np.mean(trues)) ** 2))
    r2 = 1.0 - (ss_res / ss_tot) if ss_tot > 0 else float('nan')

    # MAPE (%)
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
# MANDATORY PREPROCESSING (MUST RUN BEFORE LOADING DATA INTO MODEL)
# ============================================================================

def add_trip_totals(df):
    """
    MANDATORY PREPROCESSING - DO NOT MODIFY

    This function MUST be applied to ALL datasets before any other processing.
    Adds trip-level aggregated features by grouping segments into complete trips.
    """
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
# MTMAG GRAPH CONSTRUCTION (SEGMENT-LEVEL - FOLLOWS GUIDE EXACTLY)
# ============================================================================

def build_mtmag_graph_segment_level(train_csv: str,
                                    alpha: float = 0.5,
                                    epsilon: float = 0.1,
                                    max_rows: Optional[int] = None) -> Tuple[np.ndarray, np.ndarray, np.ndarray, List[str], pd.DataFrame]:
    """
    Build Multi-Task Multi-Aspect Graph (MTMAG) at SEGMENT LEVEL
    following the correct MTMAG architecture.

    CORRECT FLOW:
    1. Raw Data
    2. [Graph Construction Module] → A (Spatial), B (Functional)
    3. [Multi-Aspect Fusion Module] → W = α·A + (1-α)·B
    4. [MAGNN Input] → Uses W_fused for graph convolutions
    5. [Multi-Mask Attention] → Inside MAGNN, operates on embeddings (optional)

    Args:
        train_csv: Path to training data
        alpha: Weight for spatial matrix in fusion (0 to 1)
        epsilon: Sparsity threshold for weights
        max_rows: Optional row limit for sampling

    Returns:
        (A, B, W_fused, segment_list, context_dataframe)
        - A: Spatial adjacency matrix (N×N)
        - B: Functional adjacency matrix (N×N)
        - W_fused: Fused adjacency matrix W = α·A + (1-α)·B (N×N)
        - segment_list: List of segment IDs
        - context_dataframe: Segment features
    """
    print("\n" + "="*70)
    print("MTMAG MULTI-ASPECT GRAPH CONSTRUCTION")
    print("="*70)

    if not os.path.exists(train_csv):
        print(f"⚠️  Training data not found: {train_csv}")
        eye = np.eye(1, dtype=np.float32)
        return eye, eye, eye, ["dummy"], pd.DataFrame()

    print(f"\n📊 Loading data from: {train_csv}")
    if max_rows:
        print(f"   Using {max_rows:,} row sample")

    # Read data
    df = pd.read_csv(train_csv, nrows=max_rows, low_memory=False)
    print(f"   Loaded {len(df):,} rows")

    # ========================================================================
    # STEP 1: GRAPH CONSTRUCTION MODULE
    # ========================================================================
    print(f"\n{'='*70}")
    print("STEP 1: GRAPH CONSTRUCTION MODULE")
    print(f"{'='*70}")

    # Extract segments
    print(f"\n   Extracting segments from training data...")
    from graph_utils import extract_segments_with_coords
    df_seg, _ = extract_segments_with_coords(df)
    segment_list = df_seg['segment_id'].unique().tolist()
    print(f"   ✓ Found {len(segment_list)} unique segments")

    # Build multi-view adjacencies
    print(f"\n   Building aspect adjacency matrices...")
    from graph_utils import build_multi_view_from_csv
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

    print(f"   ✓ B (Functional adjacency): {B.shape}")
    print(f"      - Based on: Feature similarity (cosine similarity)")
    print(f"      - Sparsity threshold: {epsilon}")

    if C is not None:
        print(f"   ✓ C (Temporal adjacency): {C.shape}")
        print(f"      - Based on: Temporal patterns")

    # ========================================================================
    # STEP 2: MULTI-ASPECT FUSION MODULE
    # ========================================================================
    print(f"\n{'='*70}")
    print("STEP 2: MULTI-ASPECT FUSION MODULE")
    print(f"{'='*70}")

    print(f"\n   Fusion Formula: W = α·A + (1-α)·B")
    print(f"   Parameters:")
    print(f"      α (spatial weight):     {alpha:.3f}")
    print(f"      1-α (functional weight): {1.0-alpha:.3f}")

    # Fuse spatial (A) and functional (B) adjacency matrices
    W_fused = alpha * A + (1.0 - alpha) * B

    print(f"\n   ✓ Fused adjacency matrix W: {W_fused.shape}")
    print(f"      - This matrix will be used as input to MAGNN")
    print(f"      - MAGNN will perform graph convolutions on W")

    # Statistics
    N = len(segment_list)
    num_edges_W = np.sum(W_fused > 0) - N
    density_W = num_edges_W / (N * (N - 1)) if N > 1 else 0.0
    avg_degree_W = np.mean(np.sum(W_fused > 0, axis=1) - 1)

    num_edges_A = np.sum(A > 0) - N
    num_edges_B = np.sum(B > 0) - N

    print(f"\n{'='*70}")
    print(f"✓ MTMAG GRAPH CONSTRUCTION COMPLETE")
    print(f"{'='*70}")
    print(f"   Graph Statistics:")
    print(f"      Total segments (nodes): {N}")
    print(f"      Spatial edges (A):      {int(num_edges_A)}")
    print(f"      Functional edges (B):   {int(num_edges_B)}")
    print(f"      Fused edges (W):        {int(num_edges_W)}")
    print(f"      Graph density (W):      {density_W:.4f}")
    print(f"      Avg degree (W):         {avg_degree_W:.2f}")

    print(f"\n   Output:")
    print(f"      → A: Spatial adjacency (for reference/visualization)")
    print(f"      → B: Functional adjacency (for reference/visualization)")
    print(f"      → W: Fused adjacency (for MAGNN input)")

    return A.astype(np.float32), B.astype(np.float32), W_fused.astype(np.float32), segment_list, ctx_df


def build_station_adjacency_from_segments(segment_adjacency: np.ndarray,
                                          segment_list: List[str],
                                          station_list: List[str]) -> np.ndarray:
    """
    Aggregate segment-level adjacency to station-level for compatibility with existing pipeline.

    Strategy: For each station pair (i, j), aggregate weights from all segments
    that connect stations i and j (either as origin or destination).

    Args:
        segment_adjacency: NxN adjacency matrix for segments
        segment_list: List of segment IDs in format "origin->dest"
        station_list: List of station IDs

    Returns:
        MxM adjacency matrix for stations (M = number of stations)
    """
    print(f"\n🔄 Aggregating segment-level graph to station-level...")
    print(f"   Segments: {len(segment_list)} -> Stations: {len(station_list)}")

    M = len(station_list)
    station_adj = np.zeros((M, M), dtype=np.float32)
    station_to_idx = {str(s): i for i, s in enumerate(station_list)}

    # Build mapping: segment -> (origin_station, dest_station)
    segment_to_stations = {}
    for seg in segment_list:
        if '->' in seg:
            parts = seg.split('->')
            if len(parts) == 2:
                origin, dest = parts[0], parts[1]
                segment_to_stations[seg] = (origin, dest)

    print(f"   Parsed {len(segment_to_stations)}/{len(segment_list)} segments")

    # Aggregate segment adjacency to station adjacency
    edges_aggregated = 0

    for i, seg_i in enumerate(segment_list):
        if seg_i not in segment_to_stations:
            continue
        origin_i, dest_i = segment_to_stations[seg_i]

        # Map to station indices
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
                # Aggregate weight to all relevant station pairs
                if station_i_origin is not None and station_j_origin is not None:
                    station_adj[station_i_origin, station_j_origin] = max(
                        station_adj[station_i_origin, station_j_origin], weight
                    )
                    edges_aggregated += 1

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

    # Ensure self-loops
    np.fill_diagonal(station_adj, 1.0)

    # Row normalize
    row_sum = station_adj.sum(axis=1, keepdims=True) + 1e-8
    station_adj = station_adj / row_sum

    num_edges = np.sum(station_adj > 0) - M
    print(f"   ✓ Station-level adjacency created")
    print(f"      Non-zero edges: {int(num_edges)}")
    print(f"      Density: {num_edges / (M * (M - 1)) if M > 1 else 0:.4f}")

    return station_adj

# ============================================================================
# TRAINING & EVALUATION
# ============================================================================

def train_one_epoch(model, dataloader, criterion, optimizer, device, adj, adj_views=None):
    """Train for one epoch"""
    model.train()
    total_loss = 0.0
    all_preds = []
    all_trues = []

    for batch in dataloader:
        x_seq = batch['X_seq'].to(device)  # Note: capital X
        node_idx = batch['node_idx'].to(device)
        y_true = batch['y'].to(device)

        optimizer.zero_grad()
        y_pred = model(x_seq, node_idx, adj, adj_views=adj_views)

        loss = criterion(y_pred, y_true)
        loss.backward()

        # Gradient clipping
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

        total_loss += loss.item() * len(y_true)
        all_preds.extend(y_pred.detach().cpu().numpy())
        all_trues.extend(y_true.detach().cpu().numpy())

    avg_loss = total_loss / len(all_trues)
    return avg_loss, np.array(all_preds), np.array(all_trues)


def evaluate(model, dataloader, criterion, device, adj, adj_views=None):
    """Evaluate model"""
    model.eval()
    total_loss = 0.0
    all_preds = []
    all_trues = []

    with torch.no_grad():
        for batch in dataloader:
            x_seq = batch['X_seq'].to(device)  # Note: capital X
            node_idx = batch['node_idx'].to(device)
            y_true = batch['y'].to(device)

            y_pred = model(x_seq, node_idx, adj, adj_views=adj_views)

            loss = criterion(y_pred, y_true)
            total_loss += loss.item() * len(y_true)
            all_preds.extend(y_pred.cpu().numpy())
            all_trues.extend(y_true.cpu().numpy())

    avg_loss = total_loss / len(all_trues)
    return avg_loss, np.array(all_preds), np.array(all_trues)


# ============================================================================
# MAIN TRAINING PIPELINE
# ============================================================================

def main():
    print("="*70)
    print("MAGNN+LSTM HYBRID MODEL TRAINING PIPELINE")
    print("="*70)

    # Configuration
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"🖥️  Using device: {device}")

    # Hyperparameters
    config = {
        'seq_len': 5,
        'batch_size': 32,
        'epochs': 50,
        'learning_rate': 0.001,
        'weight_decay': 1e-5,
        'patience': 10,

        # MAGNN hyperparameters
        'g_hidden_dim': 64,
        'g_heads': 4,
        'g_layers': 2,

        # LSTM hyperparameters
        'lstm_hidden': 64,
        'lstm_layers': 2,
        'use_attention': True,

        'dropout': 0.1,
        'use_multi_mask': True,
        'num_views': 2,

        # Multi-Aspect Fusion weight
        'alpha': 0.5,  # Spatial vs Functional fusion weight

        'max_rows': 50000
    }

    print(f"\n⚙️  Configuration:")
    for k, v in config.items():
        print(f"   {k}: {v}")

    # ========================================================================
    # STEP 1: BUILD MTMAG GRAPH
    # ========================================================================
    print(f"\n{'='*70}")
    print("STEP 1: BUILDING MTMAG MULTI-ASPECT GRAPH")
    print(f"{'='*70}")

    train_csv = os.path.join(ROOT, 'data', 'raw', 'train.csv')

    # First, extract segment list from the data
    print(f"   Extracting segments from training data...")
    from graph_utils import extract_segments_with_coords

    train_df_sample = pd.read_csv(train_csv, nrows=config['max_rows'])
    df_seg, _ = extract_segments_with_coords(train_df_sample)
    segment_list = df_seg['segment_id'].unique().tolist()
    print(f"   Found {len(segment_list)} unique segments")

    # Build multi-view adjacencies (returns A, B, C separately)
    print(f"   Building multi-aspect adjacency matrices...")
    A, B, C, ctx_df, feature_names = build_multi_view_from_csv(
        train_csv,
        segment_list,
        epsilon_A=0.1,
        epsilon_B=0.1,
        max_rows=config['max_rows']
    )

    print(f"   ✓ Spatial adjacency (A): {A.shape}")
    print(f"   ✓ Functional adjacency (B): {B.shape}")
    if C is not None:
        print(f"   ✓ Temporal adjacency (C): {C.shape}")

    # ========================================================================
    # STEP 2: MULTI-ASPECT FUSION MODULE
    # ========================================================================
    print(f"\n{'='*70}")
    print("STEP 2: MULTI-ASPECT FUSION MODULE")
    print(f"{'='*70}")

    # Fuse spatial (A) and functional (B) adjacency matrices
    # W_fused = α·A + (1-α)·B
    alpha = config['alpha']
    W_fused = alpha * A + (1.0 - alpha) * B

    print(f"   Fusion formula: W = α·A + (1-α)·B")
    print(f"   α (spatial weight): {alpha}")
    print(f"   1-α (functional weight): {1.0 - alpha}")
    print(f"   ✓ Fused adjacency matrix: {W_fused.shape}")
    print(f"   → This fused matrix W will be used by MAGNN")

    # Prepare multi-view list for Multi-Mask Attention (applied AFTER MAGNN)
    adj_views_list = [A, B]
    if C is not None:
        adj_views_list.append(C)

    num_nodes = len(segment_list)
    print(f"\n{'='*70}")
    print(f"✓ MTMAG Graph Construction Complete")
    print(f"{'='*70}")
    print(f"   Total segments (nodes): {num_nodes}")
    print(f"   Fused adjacency for MAGNN input: {W_fused.shape}")
    print(f"   Multi-view matrices for Multi-Mask Attention: {len(adj_views_list)} views")

    # Convert to torch tensors
    adj_tensor = torch.FloatTensor(W_fused).to(device)  # MAGNN uses the FUSED matrix
    adj_views_tensors = [torch.FloatTensor(adj_view).to(device) for adj_view in adj_views_list]

    # ========================================================================
    # STEP 3: PREPARE DATA WITH CORRECTED PIPELINE
    # ========================================================================
    print(f"\n{'='*70}")
    print("STEP 3: PREPARING DATA")
    print(f"{'='*70}")

    val_csv = os.path.join(ROOT, 'data', 'raw', 'val.csv')
    test_csv = os.path.join(ROOT, 'data', 'raw', 'test.csv')

    # Configure pipeline
    dp_config = DPConfig(
        seq_len=config['seq_len'],
        pred_horizon=1,
        batch_size=config['batch_size'],
        num_workers=0,
        max_rows=config['max_rows'],
        target_col='dwellTime_sec'
    )

    pipeline = DataPipeline(dp_config)

    # Load and preprocess ALL data BEFORE passing to pipeline
    print(f"\n📂 Loading and preprocessing all datasets...")

    # TRAINING DATA
    print(f"   Loading training data from {train_csv}")
    train_df = pd.read_csv(train_csv, nrows=config['max_rows'], low_memory=False)
    print(f"   Applying preprocessing (add_trip_totals)...")
    train_df = add_trip_totals(train_df)
    temp_train_path = os.path.join(ROOT, 'data', 'raw', 'temp_train_hybrid.csv')
    train_df.to_csv(temp_train_path, index=False)
    print(f"   ✓ Training: {len(train_df):,} rows preprocessed")

    # VALIDATION DATA
    temp_val_path = None
    if os.path.exists(val_csv):
        print(f"   Loading validation data from {val_csv}")
        val_df = pd.read_csv(val_csv, low_memory=False)
        print(f"   Applying preprocessing (add_trip_totals)...")
        val_df = add_trip_totals(val_df)
        temp_val_path = os.path.join(ROOT, 'data', 'raw', 'temp_val_hybrid.csv')
        val_df.to_csv(temp_val_path, index=False)
        print(f"   ✓ Validation: {len(val_df):,} rows preprocessed")
    else:
        print(f"   ⚠️ Validation file not found")

    # TEST DATA
    temp_test_path = None
    if os.path.exists(test_csv):
        print(f"   Loading test data from {test_csv}")
        test_df = pd.read_csv(test_csv, low_memory=False)
        print(f"   Applying preprocessing (add_trip_totals)...")
        test_df = add_trip_totals(test_df)
        temp_test_path = os.path.join(ROOT, 'data', 'raw', 'temp_test_hybrid.csv')
        test_df.to_csv(temp_test_path, index=False)
        print(f"   ✓ Test: {len(test_df):,} rows preprocessed")
    else:
        print(f"   ⚠️ Test file not found")

    # Now fit the pipeline with preprocessed data
    print(f"\n🔄 Fitting pipeline on preprocessed data...")

    # FIX: Bypass the buggy fit_transform validation processing
    # Fit on training data only, then manually transform validation/test
    try:
        # Fit pipeline on training data only (this always works)
        train_ds, _, meta = pipeline.fit_transform(temp_train_path, None)
        print(f"   ✓ Pipeline fit successful")
        print(f"      Training samples: {len(train_ds):,}")

        # Manually transform validation data using the fitted pipeline
        val_ds = None
        if temp_val_path and os.path.exists(temp_val_path):
            print(f"\n🔄 Transforming validation data with fitted pipeline...")
            try:
                val_ds = pipeline.transform(temp_val_path)
                if val_ds and len(val_ds) > 0:
                    print(f"   ✓ Validation samples: {len(val_ds):,}")
                else:
                    print(f"   ⚠️ Validation dataset is empty")
                    val_ds = None
            except Exception as e:
                print(f"   ❌ Validation transform error: {str(e)}")
                import traceback
                traceback.print_exc()
                val_ds = None
        else:
            print(f"   ⚠️ No validation data to transform")

    except Exception as e:
        print(f"   ❌ Pipeline error: {str(e)}")
        print(f"   📋 Error details:")
        import traceback
        traceback.print_exc()

        # Last resort fallback
        print(f"\n   🔄 Retrying with minimal configuration...")
        train_ds, val_ds, meta = pipeline.fit_transform(temp_train_path, None)
        val_ds = None
        print(f"   ✓ Proceeding with training data only")

    # Transform test data
    test_ds = None
    if temp_test_path:
        print(f"\n🔄 Transforming test data...")
        try:
            test_ds = pipeline.transform(temp_test_path)
            if test_ds and len(test_ds) > 0:
                print(f"   ✓ Test samples: {len(test_ds):,}")
            else:
                print(f"   ⚠️ Test dataset is empty")
        except Exception as e:
            print(f"   ❌ Test transform error: {str(e)}")
            import traceback
            traceback.print_exc()

    # Clean up temp files
    for path in [temp_train_path, temp_val_path, temp_test_path]:
        if path and os.path.exists(path):
            os.remove(path)

    # Get metadata
    station_list = meta['stations']
    feature_cols = meta['feature_cols']

    print(f"\n✓ Data preparation complete:")
    print(f"   Stations: {len(station_list)}")
    print(f"   Features: {len(feature_cols)}")
    print(f"   Training samples: {len(train_ds):,}")
    if val_ds and len(val_ds) > 0:
        print(f"   Validation samples: {len(val_ds):,}")
    else:
        print(f"   ⚠️ No validation data available")
    if test_ds and len(test_ds) > 0:
        print(f"   Test samples: {len(test_ds):,}")

    # Display scaling info
    scaling_info = pipeline.get_scaling_info()
    print(f"\n📊 Scaling:")
    print(f"   Original: {scaling_info['original_units']}")
    print(f"   Model: {scaling_info['model_input_units']}")
    print(f"   Metrics: {scaling_info['metrics_units']}")

    # Create dataloaders
    train_loader = DataLoader(train_ds, batch_size=config['batch_size'], shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=config['batch_size'], shuffle=False, num_workers=0) if val_ds else None
    test_loader = DataLoader(test_ds, batch_size=config['batch_size'], shuffle=False, num_workers=0) if test_ds else None

    in_feat_dim = len(feature_cols)
    print(f"✓ Feature dimension: {in_feat_dim}")

    # NOTE: For hybrid model, we need to map segment-level graph to station-level
    # Since the pipeline works with stations, not segments
    print(f"\n🔄 Mapping segment-level graph to station-level...")

    # Build a simple mapping: use segment graph as-is if num matches,
    # otherwise create station-level graph
    if len(station_list) == len(segment_list):
        print(f"   Station count matches segment count - using segment graph directly")
        num_nodes = len(station_list)
    else:
        print(f"   Station count ({len(station_list)}) differs from segments ({len(segment_list)})")
        print(f"   Building station-level graph from segment graph...")

        # Aggregate segment graph to station level
        # Use the function already defined in this file (no import needed)
        station_adj_A = build_station_adjacency_from_segments(A, segment_list, station_list)
        station_adj_B = build_station_adjacency_from_segments(B, segment_list, station_list)

        # Re-fuse at station level
        W_fused = alpha * station_adj_A + (1.0 - alpha) * station_adj_B

        # Update view list
        adj_views_list = [station_adj_A, station_adj_B]

        num_nodes = len(station_list)
        print(f"   ✓ Station-level graph created: {W_fused.shape}")

    # Convert to torch tensors
    adj_tensor = torch.FloatTensor(W_fused).to(device)  # MAGNN uses the FUSED matrix
    adj_views_tensors = [torch.FloatTensor(adj_view).to(device) for adj_view in adj_views_list] if config['use_multi_mask'] else None

    # ========================================================================
    # STEP 3: CREATE HYBRID MODEL
    # ========================================================================
    print(f"\n{'='*70}")
    print("STEP 3: CREATING MAGNN+LSTM HYBRID MODEL")
    print(f"{'='*70}")

    model = MAGNNWithLSTM(
        num_nodes=num_nodes,
        in_feat_dim=in_feat_dim,
        g_hidden_dim=config['g_hidden_dim'],
        g_heads=config['g_heads'],
        g_layers=config['g_layers'],
        lstm_hidden=config['lstm_hidden'],
        lstm_layers=config['lstm_layers'],
        dropout=config['dropout'],
        use_attention=config['use_attention'],
        use_multi_mask=config['use_multi_mask'],
        num_views=config['num_views']
    ).to(device)

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    print(f"\n✓ Model created:")
    print(f"   Total parameters: {total_params:,}")
    print(f"   Trainable parameters: {trainable_params:,}")
    print(f"   Architecture: MAGNN ({config['g_hidden_dim']}D) → LSTM ({config['lstm_hidden']}D)")

    # ========================================================================
    # STEP 4: TRAINING
    # ========================================================================
    print(f"\n{'='*70}")
    print("STEP 4: TRAINING HYBRID MODEL")
    print(f"{'='*70}")

    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=config['learning_rate'],
                                 weight_decay=config['weight_decay'])
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min',
                                                           factor=0.5, patience=5)

    best_val_loss = float('inf')
    patience_counter = 0
    history = {
        'train_loss': [],
        'val_loss': [],
        'train_mae': [],
        'val_mae': []
    }

    print(f"\n🚀 Starting training for {config['epochs']} epochs...")
    print(f"   Early stopping patience: {config['patience']}")

    for epoch in range(config['epochs']):
        # Train
        train_loss, train_preds, train_trues = train_one_epoch(
            model, train_loader, criterion, optimizer, device, adj_tensor, adj_views_tensors
        )

        # Validate (only if validation data exists)
        if val_loader is not None:
            val_loss, val_preds, val_trues = evaluate(
                model, val_loader, criterion, device, adj_tensor, adj_views_tensors
            )
            # Compute metrics
            train_metrics = compute_metrics(train_preds, train_trues, scale=1.0)
            val_metrics = compute_metrics(val_preds, val_trues, scale=1.0)

            history['train_loss'].append(train_loss)
            history['val_loss'].append(val_loss)
            history['train_mae'].append(train_metrics['MAE'])
            history['val_mae'].append(val_metrics['MAE'])

            # Learning rate scheduling
            scheduler.step(val_loss)

            # Print progress
            if (epoch + 1) % 5 == 0 or epoch == 0:
                print(f"\nEpoch [{epoch+1}/{config['epochs']}]")
                print(f"   Train Loss: {train_loss:.4f} | MAE: {train_metrics['MAE']:.2f}s")
                print(f"   Val Loss:   {val_loss:.4f} | MAE: {val_metrics['MAE']:.2f}s")

            # Save best model
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                patience_counter = 0

                # Save checkpoint
                checkpoint_path = os.path.join(OUTPUTS_DIR, 'best_model.pt')
                torch.save({
                    'epoch': epoch,
                    'model_state_dict': model.state_dict(),
                    'optimizer_state_dict': optimizer.state_dict(),
                    'val_loss': val_loss,
                    'config': config,
                    'segment_list': segment_list
                }, checkpoint_path)
                print(f"   💾 Best model saved (Val Loss: {val_loss:.4f})")
            else:
                patience_counter += 1
                if patience_counter >= config['patience']:
                    print(f"\n⏹️  Early stopping triggered at epoch {epoch+1}")
                    break
        else:
            # No validation data - use training loss for monitoring
            train_metrics = compute_metrics(train_preds, train_trues, scale=1.0)

            history['train_loss'].append(train_loss)
            history['train_mae'].append(train_metrics['MAE'])
            # Add dummy validation values for consistency
            history['val_loss'].append(train_loss)
            history['val_mae'].append(train_metrics['MAE'])

            # Learning rate scheduling based on training loss
            scheduler.step(train_loss)

            # Print progress
            if (epoch + 1) % 5 == 0 or epoch == 0:
                print(f"\nEpoch [{epoch+1}/{config['epochs']}]")
                print(f"   Train Loss: {train_loss:.4f} | MAE: {train_metrics['MAE']:.2f}s")
                print(f"   (No validation data available)")

            # Save best model based on training loss
            if train_loss < best_val_loss:
                best_val_loss = train_loss
                patience_counter = 0

                # Save checkpoint
                checkpoint_path = os.path.join(OUTPUTS_DIR, 'best_model.pt')
                torch.save({
                    'epoch': epoch,
                    'model_state_dict': model.state_dict(),
                    'optimizer_state_dict': optimizer.state_dict(),
                    'val_loss': train_loss,
                    'config': config,
                    'segment_list': segment_list
                }, checkpoint_path)
                print(f"   💾 Best model saved (Train Loss: {train_loss:.4f})")

    # ========================================================================
    # STEP 5: TEST EVALUATION
    # ========================================================================
    print(f"\n{'='*70}")
    print("STEP 5: EVALUATING ON TEST SET")
    print(f"{'='*70}")

    # Load best model
    checkpoint = torch.load(os.path.join(OUTPUTS_DIR, 'best_model.pt'))
    model.load_state_dict(checkpoint['model_state_dict'])
    print(f"✓ Loaded best model from epoch {checkpoint['epoch']+1}")

    # Evaluate on test set
    test_loss, test_preds, test_trues = evaluate(
        model, test_loader, criterion, device, adj_tensor, adj_views_tensors
    )

    test_metrics = compute_metrics(test_preds, test_trues, scale=1.0)

    print(f"\n📊 TEST SET RESULTS:")
    print(f"{'='*70}")
    for metric, value in test_metrics.items():
        print(f"   {metric:10s}: {value:.4f}")
    print(f"{'='*70}")

    # ========================================================================
    # STEP 6: SAVE RESULTS
    # ========================================================================
    print(f"\n{'='*70}")
    print("STEP 6: SAVING RESULTS")
    print(f"{'='*70}")

    # Save test metrics
    test_metrics_path = os.path.join(OUTPUTS_DIR, 'test_metrics.json')
    with open(test_metrics_path, 'w') as f:
        json.dump(test_metrics, f, indent=2)
    print(f"✓ Test metrics saved: {test_metrics_path}")

    # Save training history
    history_path = os.path.join(OUTPUTS_DIR, 'training_history.json')
    with open(history_path, 'w') as f:
        json.dump(history, f, indent=2)
    print(f"✓ Training history saved: {history_path}")

    # Save configuration
    config_path = os.path.join(OUTPUTS_DIR, 'config.json')
    with open(config_path, 'w') as f:
        json.dump(config, f, indent=2)
    print(f"✓ Configuration saved: {config_path}")

    # Save predictions
    predictions_df = pd.DataFrame({
        'y_true': test_trues,
        'y_pred': test_preds,
        'error': test_preds - test_trues,
        'abs_error': np.abs(test_preds - test_trues)
    })
    predictions_path = os.path.join(OUTPUTS_DIR, 'test_predictions.csv')
    predictions_df.to_csv(predictions_path, index=False)
    print(f"✓ Predictions saved: {predictions_path}")

    # ========================================================================
    # STEP 7: VISUALIZATIONS
    # ========================================================================
    print(f"\n{'='*70}")
    print("STEP 7: GENERATING VISUALIZATIONS")
    print(f"{'='*70}")

    # Plot training curves
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Loss curve
    axes[0].plot(history['train_loss'], label='Train Loss', linewidth=2)
    axes[0].plot(history['val_loss'], label='Val Loss', linewidth=2)
    axes[0].set_xlabel('Epoch', fontweight='bold')
    axes[0].set_ylabel('Loss (MSE)', fontweight='bold')
    axes[0].set_title('Training & Validation Loss', fontweight='bold', fontsize=12)
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    # MAE curve
    axes[1].plot(history['train_mae'], label='Train MAE', linewidth=2)
    axes[1].plot(history['val_mae'], label='Val MAE', linewidth=2)
    axes[1].set_xlabel('Epoch', fontweight='bold')
    axes[1].set_ylabel('MAE (seconds)', fontweight='bold')
    axes[1].set_title('Training & Validation MAE', fontweight='bold', fontsize=12)
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    curves_path = os.path.join(OUTPUTS_DIR, 'training_curves.png')
    plt.savefig(curves_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"✓ Training curves saved: {curves_path}")

    # Plot predictions vs actual
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    # Scatter plot
    axes[0].scatter(test_trues, test_preds, alpha=0.5, s=10)
    axes[0].plot([test_trues.min(), test_trues.max()],
                 [test_trues.min(), test_trues.max()],
                 'r--', linewidth=2, label='Perfect prediction')
    axes[0].set_xlabel('Actual Dwell Time (s)', fontweight='bold')
    axes[0].set_ylabel('Predicted Dwell Time (s)', fontweight='bold')
    axes[0].set_title('Predictions vs Actual', fontweight='bold', fontsize=12)
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    # Error distribution
    errors = test_preds - test_trues
    axes[1].hist(errors, bins=50, edgecolor='black', alpha=0.7)
    axes[1].axvline(x=0, color='r', linestyle='--', linewidth=2, label='Zero error')
    axes[1].set_xlabel('Prediction Error (s)', fontweight='bold')
    axes[1].set_ylabel('Frequency', fontweight='bold')
    axes[1].set_title('Error Distribution', fontweight='bold', fontsize=12)
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    pred_path = os.path.join(OUTPUTS_DIR, 'predictions_analysis.png')
    plt.savefig(pred_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"✓ Predictions analysis saved: {pred_path}")

    # ========================================================================
    # FINAL SUMMARY
    # ========================================================================
    print(f"\n{'='*70}")
    print("✅ TRAINING COMPLETE")
    print(f"{'='*70}")
    print(f"\n📁 All outputs saved to: {OUTPUTS_DIR}")
    print(f"\n📋 Generated files:")
    print(f"   • best_model.pt - Best model checkpoint")
    print(f"   • test_metrics.json - Test set performance metrics")
    print(f"   • training_history.json - Training/validation history")
    print(f"   • config.json - Model configuration")
    print(f"   • test_predictions.csv - Predictions and errors")
    print(f"   • training_curves.png - Loss and MAE curves")
    print(f"   • predictions_analysis.png - Prediction quality visualizations")

    print(f"\n🎯 Final Test Performance:")
    print(f"   MAE:  {test_metrics['MAE']:.2f} seconds")
    print(f"   RMSE: {test_metrics['RMSE']:.2f} seconds")
    print(f"   R²:   {test_metrics['R2']:.4f}")
    print(f"{'='*70}\n")


if __name__ == "__main__":
    main()

import os
import sys
import time
import json
import argparse
from typing import Dict, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

# Make src importable when running as a script
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(CURRENT_DIR)
if CURRENT_DIR not in sys.path:
    sys.path.append(CURRENT_DIR)

from data_pipeline import DataPipeline, Config as DPConfig
from graph_utils import load_adjacency, build_gman_adjacency_from_csv, build_mtmag_spatio_functional_adjacency_from_csv
from model import HybridMAGNNLSTM, MAGNNEncoder, MAGNNRegressor


class TemporalLSTMBaseline(nn.Module):
    def __init__(self, in_dim: int, hidden: int = 64, layers: int = 1, dropout: float = 0.1):
        super().__init__()
        self.lstm = nn.LSTM(input_size=in_dim, hidden_size=hidden, num_layers=layers, batch_first=True,
                            dropout=dropout if layers > 1 else 0.0)
        self.head = nn.Sequential(
            nn.Linear(hidden, hidden), nn.ReLU(), nn.Dropout(dropout), nn.Linear(hidden, 1)
        )

    def forward(self, x_seq: torch.Tensor, node_idx: torch.Tensor) -> torch.Tensor:
        # x_seq: [B, T, N, F]; use only target node features per timestep
        B, T, N, F = x_seq.shape
        idx = node_idx.view(B, 1, 1, 1).expand(-1, T, 1, F)  # [B,T,1,F]
        x_node = x_seq.gather(dim=2, index=idx).squeeze(2)  # [B, T, F]
        out, _ = self.lstm(x_node)
        last = out[:, -1, :]
        y = self.head(last).squeeze(-1)
        return y


class GraphOnlyBaseline(nn.Module):
    def __init__(self, in_dim: int, g_hidden: int = 64, heads: int = 4, layers: int = 2, dropout: float = 0.1):
        super().__init__()
        self.encoder = MAGNNEncoder(in_dim, g_hidden, heads, layers, dropout)
        self.head = nn.Sequential(nn.Linear(g_hidden, g_hidden), nn.ReLU(), nn.Dropout(dropout), nn.Linear(g_hidden, 1))

    def forward(self, x_seq: torch.Tensor, node_idx: torch.Tensor, adj: torch.Tensor) -> torch.Tensor:
        # Use last timestep only for prediction
        B, T, N, F = x_seq.shape
        xt = x_seq[:, -1, :, :]
        H = self.encoder(xt, adj)  # [B, N, G]
        idx = node_idx.view(B, 1, 1).expand(-1, 1, H.size(-1))
        h_node = H.gather(dim=1, index=idx).squeeze(1)
        y = self.head(h_node).squeeze(-1)
        return y


def metrics(pred: np.ndarray, true: np.ndarray) -> Dict[str, float]:
    """
    Compute comprehensive regression metrics including R², MAPE, etc.
    Handles edge cases to prevent invalid MAPE values.
    """
    eps = 1e-8
    err = pred - true

    # Basic metrics
    mse = float(np.mean(err ** 2))
    rmse = float(np.sqrt(mse))
    mae = float(np.mean(np.abs(err)))

    # R² (coefficient of determination)
    ss_res = np.sum(err ** 2)  # Residual sum of squares
    ss_tot = np.sum((true - np.mean(true)) ** 2)  # Total sum of squares
    r2 = float(1 - (ss_res / (ss_tot + eps)))

    # MAPE - filter out very small true values to avoid extreme percentages
    # Only compute MAPE for samples where true value is significant
    mask = np.abs(true) > 0.01  # Threshold to avoid division by tiny numbers
    if mask.sum() > 0:
        mape = float(np.mean(np.abs(err[mask]) / (np.abs(true[mask]) + eps))) * 100.0
        # Cap MAPE at reasonable value (e.g., 1000%) to detect data issues
        if mape > 1000.0:
            print(f"  ⚠️  Warning: MAPE={mape:.2f}% is very high. Check if data is normalized.")
            print(f"      True value range: [{true.min():.6f}, {true.max():.6f}]")
            print(f"      Pred value range: [{pred.min():.6f}, {pred.max():.6f}]")
    else:
        mape = float('nan')  # Cannot compute MAPE if all true values are near zero

    # SMAPE (Symmetric MAPE) - more robust
    smape = float(np.mean(2 * np.abs(err) / (np.abs(pred) + np.abs(true) + eps))) * 100.0

    return {
        "MSE": mse,
        "RMSE": rmse,
        "MAE": mae,
        "R2": r2,
        "MAPE%": mape,
        "SMAPE%": smape
    }


def train_epoch(model, loader, optimizer, device, criterion, adj=None, instance_weights=None):
    model.train()
    total_loss = 0.0
    n = 0
    for step, batch in enumerate(loader):
        X = batch['X_seq'].to(device)
        y = batch['y'].to(device)
        node_idx = batch['node_idx'].to(device)
        optimizer.zero_grad()
        if isinstance(model, (HybridMAGNNLSTM, MAGNNRegressor, GraphOnlyBaseline)):
            pred = model(X, node_idx, adj)
        else:
            pred = model(X, node_idx)
        loss_vec = criterion(pred, y)
        if instance_weights is not None:
            # instance_weights aligned to dataset ordering, but we only have batch; pass sample weights in batch
            w = instance_weights[n:n + y.shape[0]].to(device)
            loss = (loss_vec * w).mean()
        else:
            loss = loss_vec.mean()
        loss.backward()
        optimizer.step()
        total_loss += float(loss.item()) * y.shape[0]
        n += y.shape[0]
    return total_loss / max(n, 1)


def evaluate(model, loader, device, adj=None, pipeline=None) -> Tuple[float, Dict[str, float]]:
    """
    Evaluate model and compute metrics.

    Args:
        model: The model to evaluate
        loader: DataLoader with evaluation data
        device: Device to run on
        adj: Adjacency matrix (if needed)
        pipeline: DataPipeline object for denormalization (if targets were normalized)

    Returns:
        RMSE and dict of all metrics (in original scale - seconds)
    """
    model.eval()
    preds = []
    trues = []
    with torch.no_grad():
        for batch in loader:
            X = batch['X_seq'].to(device)
            y = batch['y'].to(device)
            node_idx = batch['node_idx'].to(device)
            if isinstance(model, (HybridMAGNNLSTM, MAGNNRegressor, GraphOnlyBaseline)):
                p = model(X, node_idx, adj)
            else:
                p = model(X, node_idx)
            preds.append(p.cpu().numpy())
            trues.append(y.cpu().numpy())
    pred = np.concatenate(preds)
    true = np.concatenate(trues)

    # CRITICAL: Denormalize predictions and targets back to seconds for meaningful metrics
    if pipeline is not None:
        pred = pipeline.denormalize(pred)
        true = pipeline.denormalize(true)

    m = metrics(pred, true)
    return float(m['RMSE']), m


def compute_instance_weights(lstm_model, gnn_model, loader, device, adj) -> torch.Tensor:
    # Compute instance weights based on teacher errors: w = 0.5*(exp(-e_lstm) + exp(-e_gnn)) normalized
    lstm_model.eval(); gnn_model.eval()
    errs = []
    with torch.no_grad():
        for batch in loader:
            X = batch['X_seq'].to(device)
            y = batch['y'].to(device)
            node_idx = batch['node_idx'].to(device)
            p1 = lstm_model(X, node_idx)
            p2 = gnn_model(X, node_idx, adj)
            e1 = (p1 - y).abs()
            e2 = (p2 - y).abs()
            w = 0.5 * torch.exp(-e1) + 0.5 * torch.exp(-e2)
            errs.append(w.cpu())
    w_all = torch.cat(errs, dim=0)
    # Normalize to mean 1 for stability
    w_all = w_all / (w_all.mean() + 1e-8)
    return w_all


def main():
    parser = argparse.ArgumentParser(description="Train and evaluate Hybrid MAGNN+LSTM model")
    # Data paths: prefer conventional data/raw directory
    parser.add_argument('--data_dir', default=os.path.join(ROOT, 'data', 'raw'), help='Base directory for datasets')
    parser.add_argument('--train_csv', default=None, help='Path to training CSV; defaults to data_dir/train.csv')
    parser.add_argument('--val_csv', default=None, help='Path to validation CSV; defaults to data_dir/val.csv if exists')
    parser.add_argument('--test_csv', default=None, help='Path to test CSV; defaults to data_dir/test.csv if exists')
    parser.add_argument('--social_csv', default=None, help='Path to social/graph edges CSV; defaults to data_dir/social_edges.csv if exists')
    parser.add_argument('--gman_csv', default=None, help='Path to CSV used to build GMAN adjacency; defaults to train_csv')
    parser.add_argument('--graph_mode', choices=['auto','social','gman','identity','mtmag'], default='auto', help='Graph construction mode')
    parser.add_argument('--graph_epsilon', type=float, default=0.1, help='GMAN epsilon threshold')
    parser.add_argument('--graph_undirected', action='store_true', help='Make GMAN graph undirected (default directed)')
    parser.add_argument('--out_dir', default=os.path.join(ROOT, 'outputs'))
    # Columns
    parser.add_argument('--time_col', default=None)
    parser.add_argument('--station_col', default=None)
    parser.add_argument('--target_col', default=None)
    # Hyperparameters
    parser.add_argument('--seq_len', type=int, default=12)
    parser.add_argument('--pred_horizon', type=int, default=1)
    parser.add_argument('--batch_size', type=int, default=64)
    parser.add_argument('--epochs_baseline', type=int, default=5)
    parser.add_argument('--epochs_hybrid', type=int, default=20)
    parser.add_argument('--lr', type=float, default=1e-3)
    parser.add_argument('--weight_decay', type=float, default=1e-5)
    parser.add_argument('--g_hidden', type=int, default=64)
    parser.add_argument('--g_heads', type=int, default=4)
    parser.add_argument('--g_layers', type=int, default=2)
    parser.add_argument('--lstm_hidden', type=int, default=64)
    parser.add_argument('--lstm_layers', type=int, default=1)
    parser.add_argument('--dropout', type=float, default=0.1)
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--early_stop_patience', type=int, default=5)
    parser.add_argument('--wavelet', default='db4')
    parser.add_argument('--wavelet_level', type=int, default=1)
    parser.add_argument('--max_rows', type=int, default=None, help='Limit number of rows read from CSVs for faster runs')
    parser.add_argument('--mtmag_alpha', type=float, default=0.5, help='Alpha weight for MTMAG spatio-functional fusion (0..1)')

    args = parser.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    # MEMORY PROTECTION: Auto-limit rows for large files to prevent crashes
    if args.max_rows is None:
        train_csv_check = args.train_csv or os.path.join(args.data_dir, 'train.csv')
        if os.path.exists(train_csv_check):
            file_size_mb = os.path.getsize(train_csv_check) / (1024 * 1024)
            if file_size_mb > 500:  # If train file > 500MB
                args.max_rows = 50000  # Limit to 50k rows
                print(f"\n⚠️  WARNING: Large dataset detected ({file_size_mb:.0f}MB)")
                print(f"⚠️  Automatically limiting to {args.max_rows} rows to prevent memory crash")
                print(f"⚠️  Use --max_rows to override this limit\n")

    # Resolve default dataset paths under data_dir if not explicitly provided
    data_dir = args.data_dir
    default_train = os.path.join(data_dir, 'train.csv')
    default_val = os.path.join(data_dir, 'val.csv')
    default_test = os.path.join(data_dir, 'test.csv')
    default_holdout = os.path.join(data_dir, 'holdout.csv')
    default_social = os.path.join(data_dir, 'social_edges.csv')

    train_csv = args.train_csv or default_train
    val_csv = args.val_csv or (default_val if os.path.exists(default_val) else None)
    test_csv = args.test_csv or (default_test if os.path.exists(default_test) else None)
    social_csv = args.social_csv or (default_social if os.path.exists(default_social) else None)
    gman_csv = args.gman_csv or train_csv

    # Data pipeline
    dp_cfg = DPConfig(time_col=args.time_col, station_col=args.station_col, target_col=args.target_col,
                      wavelet=args.wavelet, wavelet_level=args.wavelet_level,
                      seq_len=args.seq_len, pred_horizon=args.pred_horizon, batch_size=args.batch_size,
                      max_rows=args.max_rows)
    pipeline = DataPipeline(dp_cfg)
    train_ds, val_ds, meta = pipeline.fit_transform(train_csv, val_csv)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False) if val_ds else None

    # Graph adjacency
    stations = meta['stations']
    A_np: np.ndarray
    if args.graph_mode == 'gman':
        A_np = build_gman_adjacency_from_csv(gman_csv, stations, epsilon=args.graph_epsilon,
                                             directed=(not args.graph_undirected), max_rows=args.max_rows)
    elif args.graph_mode == 'mtmag':
        # MTMAG-style spatio-functional fusion
        W, ctx_df, feat_names = build_mtmag_spatio_functional_adjacency_from_csv(gman_csv, stations,
                                                                               alpha=args.mtmag_alpha,
                                                                               epsilon=args.graph_epsilon,
                                                                               normalize='sym',
                                                                               max_rows=args.max_rows)
        A_np = W
    elif args.graph_mode == 'social':
        A_np = load_adjacency(social_csv, stations) if social_csv else np.eye(len(stations), dtype=np.float32)
    elif args.graph_mode == 'identity':
        A_np = np.eye(len(stations), dtype=np.float32)
    else:  # auto
        if social_csv:
            A_np = load_adjacency(social_csv, stations)
        else:
            A_np = build_gman_adjacency_from_csv(gman_csv, stations, epsilon=args.graph_epsilon,
                                                 directed=(not args.graph_undirected), max_rows=args.max_rows)
    A = torch.from_numpy(A_np).to(torch.float32).to(args.device)

    # Print adjacency matrix statistics
    print("\n" + "="*70)
    print("ADJACENCY MATRIX STATISTICS")
    print("="*70)
    print(f"Shape: {A_np.shape}")
    print(f"Density: {(A_np > 0).sum() / A_np.size * 100:.2f}%")
    print(f"Non-zero edges: {(A_np > 0).sum()}")
    print(f"Min weight: {A_np.min():.6f}")
    print(f"Max weight: {A_np.max():.6f}")
    print(f"Mean weight: {A_np.mean():.6f}")
    print(f"Median weight: {np.median(A_np.ravel()):.6f}")
    print(f"\nAdjacency matrix (first 5x5 corner):")
    print(A_np[:5, :5])
    print("="*70 + "\n")

    in_dim = len(meta['feature_cols'])
    N = len(stations)

    device = torch.device(args.device)

    # Baselines
    lstm_base = TemporalLSTMBaseline(in_dim, args.lstm_hidden, args.lstm_layers, args.dropout).to(device)
    gnn_base = GraphOnlyBaseline(in_dim, args.g_hidden, args.g_heads, args.g_layers, args.dropout).to(device)

    criterion = nn.L1Loss(reduction='none')  # per-sample absolute error for robust training and weighting

    opt1 = torch.optim.Adam(lstm_base.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    opt2 = torch.optim.Adam(gnn_base.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    for epoch in range(1, args.epochs_baseline + 1):
        tr_loss1 = train_epoch(lstm_base, train_loader, opt1, device, criterion)
        tr_loss2 = train_epoch(gnn_base, train_loader, opt2, device, criterion, adj=A)
        if val_loader:
            _, m1 = evaluate(lstm_base, val_loader, device)
            _, m2 = evaluate(gnn_base, val_loader, device, adj=A)
            print(f"[Baseline][Epoch {epoch}] LSTM Val {m1} | GNN Val {m2}")
        else:
            print(f"[Baseline][Epoch {epoch}] LSTM TrainLoss {tr_loss1:.4f} | GNN TrainLoss {tr_loss2:.4f}")

    # Instance-based transfer weights computed on train set in fixed order
    train_loader_eval = DataLoader(train_ds, batch_size=args.batch_size, shuffle=False)
    inst_w = compute_instance_weights(lstm_base, gnn_base, train_loader_eval, device, A)

    # Hybrid
    hybrid = HybridMAGNNLSTM(num_nodes=N, in_feat_dim=in_dim, g_hidden_dim=args.g_hidden, g_heads=args.g_heads,
                             g_layers=args.g_layers, lstm_hidden=args.lstm_hidden, lstm_layers=args.lstm_layers,
                             dropout=args.dropout).to(device)
    opt_h = torch.optim.Adam(hybrid.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    best_metric = float('inf')
    best_state = None
    patience = args.early_stop_patience
    wait = 0

    # Create DataLoader without shuffle to align with inst_w indexing when applying weights sequentially
    train_loader_ws = DataLoader(train_ds, batch_size=args.batch_size, shuffle=False)

    for epoch in range(1, args.epochs_hybrid + 1):
        # Training with instance weights
        hybrid.train()
        total_loss = 0.0
        n_seen = 0
        offset = 0
        batch_preds = []
        batch_actuals = []

        for batch_idx, batch in enumerate(train_loader_ws):
            X = batch['X_seq'].to(device)
            y = batch['y'].to(device)
            node_idx = batch['node_idx'].to(device)
            opt_h.zero_grad()
            pred = hybrid(X, node_idx, A)
            loss_vec = criterion(pred, y)
            w = inst_w[offset:offset + y.shape[0]].to(device)
            offset += y.shape[0]
            loss = (loss_vec * w).mean()
            loss.backward()
            opt_h.step()
            total_loss += float(loss.item()) * y.shape[0]
            n_seen += y.shape[0]

            # Store first batch predictions for printing
            if batch_idx == 0:
                batch_preds = pred.detach().cpu().numpy()
                batch_actuals = y.cpu().numpy()

        tr_loss = total_loss / max(n_seen, 1)

        # Print prediction samples from first batch
        print(f"\n[Hybrid][Epoch {epoch}] Prediction vs Actual (first 10 samples):")
        print(f"{'Index':<8} {'Predicted':<15} {'Actual':<15} {'Error':<15} {'% Error':<10}")
        print("-" * 70)
        for i in range(min(10, len(batch_preds))):
            pred_val = batch_preds[i]
            actual_val = batch_actuals[i]
            error = pred_val - actual_val
            pct_error = (abs(error) / (abs(actual_val) + 1e-8)) * 100
            print(f"{i:<8} {pred_val:<15.6f} {actual_val:<15.6f} {error:<15.6f} {pct_error:<10.2f}%")

        # Validate
        if val_loader:
            rmse, m = evaluate(hybrid, val_loader, device, adj=A, pipeline=pipeline)
            print(f"\n[Hybrid][Epoch {epoch}] TrainLoss {tr_loss:.4f} | Val {m}")
            if rmse < best_metric:
                best_metric = rmse
                best_state = { 'model': hybrid.state_dict(), 'meta': meta, 'metrics': m }
                wait = 0
            else:
                wait += 1
                if wait >= patience:
                    print("Early stopping triggered.")
                    break
        else:
            print(f"\n[Hybrid][Epoch {epoch}] TrainLoss {tr_loss:.4f}")

    # Save best
    if best_state is None:
        best_state = { 'model': hybrid.state_dict(), 'meta': meta, 'metrics': {} }
    save_path = os.path.join(args.out_dir, 'hybrid_magnn_lstm.pt')
    torch.save(best_state, save_path)

    # Evaluate on test set if exists
    test_metrics = None
    if test_csv and os.path.exists(test_csv):
        test_ds = pipeline.transform_only(test_csv)
        if len(test_ds) > 0:  # Only evaluate if we have samples
            test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False)
            # load best
            hybrid.load_state_dict(best_state['model'])
            rmse, m = evaluate(hybrid, test_loader, device, adj=A, pipeline=pipeline)
            test_metrics = m
            print(f"[Test] {m}")
            with open(os.path.join(args.out_dir, 'test_metrics.json'), 'w') as f:
                json.dump(m, f, indent=2)
        else:
            print("⚠️  Skipping test evaluation - no samples available")

    # Optional evaluate on holdout
    holdout_csv = os.path.join(data_dir, 'holdout.csv')
    if os.path.exists(holdout_csv):
        hold_ds = pipeline.transform_only(holdout_csv)
        if len(hold_ds) > 0:  # Only evaluate if we have samples
            hold_loader = DataLoader(hold_ds, batch_size=args.batch_size, shuffle=False)
            rmse, m = evaluate(hybrid, hold_loader, device, adj=A, pipeline=pipeline)
            print(f"[Holdout] {m}")
            with open(os.path.join(args.out_dir, 'holdout_metrics.json'), 'w') as f:
                json.dump(m, f, indent=2)
        else:
            print("⚠️  Skipping holdout evaluation - no samples available")

    # Save training summary
    summary = {
        'meta': meta,
        'best_val_rmse': best_metric if val_loader else None,
        'test_metrics': test_metrics
    }
    with open(os.path.join(args.out_dir, 'summary.json'), 'w') as f:
        json.dump(summary, f, indent=2)


if __name__ == '__main__':
    main()

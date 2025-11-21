# NOTE: This file was augmented for robust evaluation (station augmentation + flexible sequences)
import os
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader


class Config:
    def __init__(self,
                 time_col: Optional[str] = None,
                 station_col: Optional[str] = None,
                 target_col: Optional[str] = None,
                 drop_cols: Optional[List[str]] = None,
                 seq_len: int = 12,
                 pred_horizon: int = 1,
                 batch_size: int = 32,
                 num_workers: int = 0,
                 max_rows: Optional[int] = None,
                 # NEW: fallback minimum sequence length for sparse eval sets
                 min_fallback_seq_len: int = 3,
                 # NEW: enable automatic station union across provided extra CSVs
                 augment_stations: bool = True):
        self.time_col = time_col
        self.station_col = station_col
        self.target_col = target_col
        self.drop_cols = drop_cols or []
        self.seq_len = seq_len
        self.pred_horizon = pred_horizon
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.max_rows = max_rows
        self.min_fallback_seq_len = min_fallback_seq_len
        self.augment_stations = augment_stations


def _infer_columns(df: pd.DataFrame, cfg: Config) -> Tuple[str, str, str]:
    cols = [c.lower() for c in df.columns]
    def find(cands):
        for c in cands:
            for col in df.columns:
                if col.lower() == c:
                    return col
        return None
    time_col = cfg.time_col or find(['timestamp', 'time', 'datetime', 'date'])
    station_col = cfg.station_col or find(['station_id', 'station', 'node', 'stop_id', 'originstopid'])

    # PRIORITY: Find non-normalized travel time column (in seconds)
    # Prioritize columns that explicitly mention 'sec' or are likely to be in raw seconds
    target_col = cfg.target_col or find([
        'travel_time_sec',      # Explicit seconds column (best)
        'traveltime_sec',
        'duration_sec',
        'travel_time_seconds',
        'travel_time',          # Generic (may be normalized)
        'duration',
        'tt',
        'target',
        'delay'
    ])

    if time_col is None or station_col is None or target_col is None:
        raise ValueError(f"Could not infer required columns. Found columns: {list(df.columns)}."
                         f" Specify time_col, station_col, target_col in config.")

    # VALIDATION: Check if target values are in reasonable range for seconds
    sample_values = df[target_col].dropna().head(100)
    if len(sample_values) > 0:
        mean_val = sample_values.mean()
        max_val = sample_values.max()

        if max_val < 1.0:
            print(f"ℹ️  INFO: Target column '{target_col}' contains normalized values (max={max_val:.4f})")
            print(f"   → Pipeline will scale by 86400 to convert to seconds")
            print(f"   → Then normalize to mean=0, std=1 for stable training")
        elif mean_val > 10 and max_val > 50:
            print(f"✓ Target column '{target_col}' appears to be in SECONDS")
            print(f"   Range: [{sample_values.min():.1f}, {max_val:.1f}] seconds (mean: {mean_val:.1f}s)")

    return time_col, station_col, target_col


class PanelDataset(Dataset):
    def __init__(self,
                 X_seq: np.ndarray,  # [num_samples, seq_len, N, F]
                 y: np.ndarray,      # [num_samples]
                 node_idx: np.ndarray):  # [num_samples]
        self.X_seq = torch.from_numpy(X_seq).float()
        self.y = torch.from_numpy(y).float().view(-1)
        self.node_idx = torch.from_numpy(node_idx).long().view(-1)

    def __len__(self):
        return self.X_seq.shape[0]

    def __getitem__(self, idx):
        return {
            'X_seq': self.X_seq[idx],
            'y': self.y[idx],
            'node_idx': self.node_idx[idx]
        }


class DataPipeline:
    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.station_to_idx: Dict[str, int] = {}
        self.idx_to_station: List[str] = []
        self.feature_cols: List[str] = []
        self.time_col: Optional[str] = None
        self.station_col: Optional[str] = None
        self.target_col: Optional[str] = None
        self.dest_col: Optional[str] = None
        # New: target scaling factor (1.0 means already in seconds)
        self.target_scale: float = 1.0
        # New: target normalization statistics (for training stability)
        self.target_mean: float = 0.0
        self.target_std: float = 1.0
        self.normalize_targets: bool = True  # Enable normalization for better training

    def _load_csv(self, path: str) -> pd.DataFrame:
        if not os.path.exists(path):
            raise FileNotFoundError(f"CSV not found: {path}")
        df = pd.read_csv(path, nrows=self.cfg.max_rows, low_memory=False)
        return df

    def _clean(self, df: pd.DataFrame) -> pd.DataFrame:
        # Only drop exact duplicates - no other preprocessing
        df = df.drop_duplicates()
        return df

    def _fit_station_index(self, df_all: pd.DataFrame):
        # Build node set as union of origin (station_col) and destination (if present)
        stations_origin = df_all[self.station_col].dropna().astype(str).str.strip().unique().tolist()
        stations_set = set(stations_origin)
        if self.dest_col and self.dest_col in df_all.columns:
            stations_dest = df_all[self.dest_col].dropna().astype(str).str.strip().unique().tolist()
            stations_set.update(stations_dest)
        stations = sorted(stations_set)
        self.station_to_idx = {s: i for i, s in enumerate(stations)}
        self.idx_to_station = stations

    # NEW: Augment station index with extra CSVs (validation/test) before panelization
    def _augment_station_index(self, extra_csvs: List[str]):
        if not extra_csvs:
            return
        added: int = 0
        for path in extra_csvs:
            if not path or not os.path.exists(path):
                continue
            try:
                df_extra = pd.read_csv(path, nrows=self.cfg.max_rows, low_memory=False)
            except Exception:
                continue
            if self.station_col not in df_extra.columns:
                continue
            extra_stations = df_extra[self.station_col].dropna().astype(str).unique().tolist()
            for s in extra_stations:
                if s not in self.station_to_idx:
                    self.station_to_idx[s] = len(self.station_to_idx)
                    added += 1
        if added > 0:
            # Rebuild idx_to_station list preserving insertion order
            self.idx_to_station = [None] * len(self.station_to_idx)
            for station, idx in self.station_to_idx.items():
                self.idx_to_station[idx] = station
            print(f"   ✓ Augmented station index with {added} new stations from extra datasets (total={len(self.idx_to_station)})")
        else:
            print(f"   ℹ️ No new stations found in extra datasets for augmentation")

    def _panelize(self, df: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray, List[pd.Timestamp]]:
        # Create 3D tensor [T, N, F] and target [T, N] - VECTORIZED VERSION
        df = df.copy()
        df[self.station_col] = df[self.station_col].astype(str).str.strip()
        # Convert time to pandas datetime
        df[self.time_col] = pd.to_datetime(df[self.time_col], errors='coerce')
        if df[self.time_col].isna().any():
            raise ValueError("Invalid timestamps detected; please check time_col format")

        # Build indices
        times = sorted(df[self.time_col].unique().tolist())
        N = len(self.idx_to_station)
        F = len(self.feature_cols)
        T = len(times)

        print(f"   Building tensor: T={T} timesteps, N={N} nodes, F={F} features")

        # Initialize tensors
        X = np.zeros((T, N, F), dtype=np.float32)
        # IMPORTANT: Use NaN to mark missing targets instead of 0.0
        Y = np.full((T, N), np.nan, dtype=np.float32)

        # Create lookup dictionaries
        time_to_idx = {t: i for i, t in enumerate(times)}

        # Add index columns to dataframe (VECTORIZED)
        df['_time_idx'] = df[self.time_col].map(time_to_idx)
        df['_node_idx'] = df[self.station_col].astype(str).map(self.station_to_idx)

        # Filter out rows with unknown stations
        df = df[df['_node_idx'].notna()].copy()
        df['_node_idx'] = df['_node_idx'].astype(int)
        df['_time_idx'] = df['_time_idx'].astype(int)

        print(f"   Processing {len(df):,} records...")

        # Use numpy indexing (MUCH faster than iterrows)
        time_indices = df['_time_idx'].values
        node_indices = df['_node_idx'].values
        feature_values = df[self.feature_cols].values.astype(np.float32)
        target_values = df[self.target_col].values.astype(np.float32)

        # Assign values directly (vectorized)
        X[time_indices, node_indices, :] = feature_values
        # Scale targets to desired units
        Y[time_indices, node_indices] = target_values * self.target_scale

        # Coverage diagnostics
        filled = np.isfinite(Y).sum()
        total = Y.size
        print(f"   ✓ Tensor built successfully (targets filled: {filled}/{total}, {filled/total*100:.1f}%)")
        return X, Y, times

    def _build_sequences(self, X: np.ndarray, Y: np.ndarray, seq_len: int, pred_horizon: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        # Build samples for each node and time index - OPTIMIZED VERSION
        T, N, F = X.shape
        print(f"   Building sequences: seq_len={seq_len}, pred_horizon={pred_horizon}")
        print(f"   Scanning {N} nodes × {T-seq_len-pred_horizon+1} timesteps...")

        samples_X, samples_y, samples_node = [], [], []
        valid_samples = 0

        for n in range(N):
            node_samples = 0
            for t in range(seq_len, T - pred_horizon + 1):
                x_seq = X[t - seq_len:t, :, :]  # include all nodes for MAGNN
                y = Y[t + pred_horizon - 1, n]
                # Skip if target missing
                if np.isnan(y):
                    continue
                # Skip if sequence contains NaNs (should not, as X zeros mark missing features)
                if np.isnan(x_seq).any():
                    continue
                samples_X.append(x_seq)
                samples_y.append(y)
                samples_node.append(n)
                node_samples += 1
                valid_samples += 1

            # Progress indicator every 50 nodes
            if (n + 1) % 50 == 0 or (n + 1) == N:
                print(f"   Progress: {n+1}/{N} nodes processed, {valid_samples:,} samples collected", end='\r')

        print(f"\n   ✓ Created {valid_samples:,} sequence samples")

        if not samples_X:
            raise ValueError("No training samples could be constructed. Check data coverage and columns.")
        return np.stack(samples_X), np.array(samples_y), np.array(samples_node)

    # NEW: Flexible sequence builder with automatic fallback shortening for sparse evaluation sets
    def _build_sequences_flexible(self, X: np.ndarray, Y: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, int]:
        target_len = self.cfg.seq_len
        horizon = self.cfg.pred_horizon
        seq_len_try = target_len
        last_error: Optional[str] = None
        while seq_len_try >= self.cfg.min_fallback_seq_len:
            try:
                X_seq, y, node_idx = self._build_sequences(X, Y, seq_len_try, horizon)
                if len(X_seq) > 0:
                    if seq_len_try != target_len:
                        print(f"   ✓ Fallback sequence length applied: {seq_len_try} (original {target_len})")
                    return X_seq, y, node_idx, seq_len_try
                else:
                    last_error = f"Zero sequences at seq_len={seq_len_try}"
            except ValueError as e:
                last_error = str(e)
            seq_len_try -= 1
        msg = last_error or "Insufficient coverage for any sequence length"
        raise ValueError(f"Flexible sequence building failed: {msg}")

    def fit(self, train_csv: str, extra_station_csvs: Optional[List[str]] = None) -> Dict:
        """Fit pipeline on training data; optionally augment station index with extra CSVs for evaluation overlap."""
        print(f"\n📚 FITTING PIPELINE ON TRAINING DATA")
        print(f"="*70)

        # Load and clean training data
        df_train = self._clean(self._load_csv(train_csv))
        print(f"   Loaded {len(df_train):,} training rows")

        self.time_col, self.station_col, self.target_col = _infer_columns(df_train, self.cfg)

        # Assert target column exists
        if self.target_col not in df_train.columns:
            raise ValueError(f"Target column '{self.target_col}' not found in training data. Available columns: {list(df_train.columns)}")

        print(f"   ✓ Target column: '{self.target_col}'")

        # Detect target units and set scaling factor
        sample_values = df_train[self.target_col].dropna().astype(float)
        sample_values = sample_values[np.isfinite(sample_values)]
        if len(sample_values) > 0:
            max_val = sample_values.head(10000).max()
            mean_val = sample_values.head(10000).mean()

            is_likely_fractional_days = False
            if ('sec' in self.target_col.lower() or 'time' in self.target_col.lower()) and max_val < 1.0:
                is_likely_fractional_days = True
                print(f"🔍 DETECTED fractional-day encoding for seconds column")
            elif max_val < 1.0:
                is_likely_fractional_days = True
                print(f"🔍 DETECTED fractional-day range (max < 1.0)")

            if is_likely_fractional_days:
                self.target_scale = 86400.0
                print(f"✅ Converting fractional days → seconds (×86400)")
            else:
                self.target_scale = 1.0
                print(f"✅ Target already in seconds (no scaling)")
        else:
            self.target_scale = 1.0
            print("⚠️ Could not infer target units; defaulting to seconds")

        # Try to infer destination stop id column
        def find(cands):
            for c in cands:
                for col in df_train.columns:
                    if col.lower() == c:
                        return col
            return None
        self.dest_col = find(['destinationstopid', 'destination_stop_id', 'to_stop_id', 'to', 'destination'])

        # Identify feature columns
        numeric_cols = df_train.select_dtypes(include=[np.number]).columns.tolist()
        drop = set([self.time_col, self.target_col] + (self.cfg.drop_cols or []))
        feature_cols = [c for c in numeric_cols if c not in drop]
        if self.station_col in feature_cols:
            feature_cols.remove(self.station_col)

        if len(feature_cols) == 0:
            raise ValueError("No feature columns found for training")

        self.feature_cols = feature_cols
        print(f"   ✓ Found {len(self.feature_cols)} feature columns")

        # Build station index from training data only
        self._fit_station_index(df_train)
        print(f"   ✓ Indexed {len(self.idx_to_station)} stations")

        # Optional augmentation
        if self.cfg.augment_stations and extra_station_csvs:
            self._augment_station_index(extra_station_csvs)

        # Panelize to get normalization statistics
        X_train, Y_train, _ = self._panelize(df_train)
        try:
            X_seq_tr, y_tr, node_tr, used_seq_len = self._build_sequences_flexible(X_train, Y_train)
        except ValueError as e:
            raise ValueError(f"Training sequence construction failed: {e}")
        print(f"   Sequence length used for training: {used_seq_len}")

        # Fit normalization on training targets
        if self.normalize_targets and len(y_tr) > 0:
            self.target_mean = float(np.mean(y_tr))
            self.target_std = float(np.std(y_tr))
            if self.target_std < 1e-6:
                print(f"⚠️ Target std too small ({self.target_std:.6f}); disabling normalization")
                self.normalize_targets = False
                self.target_std = 1.0
            else:
                print(f"📊 Target stats: mean={self.target_mean:.2f}s std={self.target_std:.2f}s")
                y_tr = (y_tr - self.target_mean) / self.target_std

        train_ds = PanelDataset(X_seq_tr, y_tr, node_tr)

        meta = {
            'stations': self.idx_to_station,
            'feature_cols': self.feature_cols,
            'time_col': self.time_col,
            'station_col': self.station_col,
            'target_col': self.target_col,
            'dest_col': self.dest_col,
            'target_scale': self.target_scale,
            'target_mean': self.target_mean,
            'target_std': self.target_std,
            'normalize_targets': self.normalize_targets,
            'target_units': 'seconds'
        }

        print(f"\n✓ PIPELINE FITTED (stations={len(self.idx_to_station)}, features={len(self.feature_cols)})")
        print(f"="*70)

        return meta

    def transform(self, csv_path: str, dataset_name: str = "data") -> 'PanelDataset':
        """
        Transform data using the fitted pipeline.

        Args:
            csv_path: Path to CSV file
            dataset_name: Name for logging (e.g., "train", "val", "test")

        Returns:
            PanelDataset
        """
        if not self.station_to_idx:
            raise RuntimeError("Call fit() first before transform()")

        print(f"\n🔄 TRANSFORMING {dataset_name.upper()} DATA")
        print(f"="*70)

        df = self._clean(self._load_csv(csv_path))
        print(f"   Loaded {len(df):,} rows")

        # Assert target column exists BEFORE filtering
        if self.target_col not in df.columns:
            raise ValueError(f"Target column '{self.target_col}' not found in {dataset_name} data. "
                           f"Available columns: {list(df.columns)[:10]}...")

        print(f"   ✓ Target column '{self.target_col}' present")

        # DEBUG: Print row counts per station BEFORE filtering
        df[self.station_col] = df[self.station_col].astype(str)
        station_counts_before = df[self.station_col].value_counts()
        print(f"\n   📈 Top stations BEFORE filtering:")
        for station, count in station_counts_before.head(5).items():
            print(f"      {station}: {count}")

        # Filter to known stations
        known_stations = set(str(k) for k in self.station_to_idx.keys())
        df_filtered = df[df[self.station_col].isin(known_stations)]

        print(f"   Retained {len(df_filtered):,} rows after station filtering ({len(df_filtered)/max(1,len(df))*100:.1f}%)")

        # Check if we have any data left
        if len(df_filtered) == 0:
            print("⚠️ No overlapping stations; returning empty dataset")
            return PanelDataset(
                np.empty((0, self.cfg.seq_len, len(self.station_to_idx), len(self.feature_cols))),
                np.empty(0),
                np.empty(0, dtype=np.int64)
            )

        # Panelize and build sequences
        try:
            X, Y, _ = self._panelize(df_filtered)
            # Flexible sequence building for evaluation sets
            X_seq, y, node_idx, used_seq_len = self._build_sequences_flexible(X, Y)
            if used_seq_len != self.cfg.seq_len:
                print(f"   ⚡ Used fallback sequence length {used_seq_len} for {dataset_name} (original {self.cfg.seq_len})")
        except ValueError as e:
            print(f"⚠️ {dataset_name} sequence building failed: {e}")
            return PanelDataset(
                np.empty((0, self.cfg.seq_len, len(self.station_to_idx), len(self.feature_cols))),
                np.empty(0),
                np.empty(0, dtype=np.int64)
            )

        if len(X_seq) == 0:
            print(f"⚠️ No sequences produced for {dataset_name}")
            return PanelDataset(
                np.empty((0, self.cfg.seq_len, len(self.station_to_idx), len(self.feature_cols))),
                np.empty(0),
                np.empty(0, dtype=np.int64)
            )

        # Normalize using training stats
        if self.normalize_targets:
            y = (y - self.target_mean) / self.target_std
            print(f"   ✓ Applied target normalization ({dataset_name})")

        print(f"   ✓ {dataset_name} transformation complete: samples={len(X_seq):,}")
        return PanelDataset(X_seq, y, node_idx)

    def fit_transform(self, train_csv: str, val_csv: Optional[str] = None) -> Tuple['PanelDataset', Optional['PanelDataset'], Dict]:
        """
        DEPRECATED: Use fit() and transform() separately for clearer control.
        This method is kept for backward compatibility.
        """
        # Load and clean training data
        df_train = self._clean(self._load_csv(train_csv))
        self.time_col, self.station_col, self.target_col = _infer_columns(df_train, self.cfg)

        # Detect target units and set scaling factor
        sample_values = df_train[self.target_col].dropna().astype(float)
        sample_values = sample_values[np.isfinite(sample_values)]
        if len(sample_values) > 0:
            max_val = sample_values.head(10000).max()
            mean_val = sample_values.head(10000).mean()

            # CRITICAL FIX: Columns named *_sec are often stored as fractional days in datasets
            # Check both the column name AND the value range
            is_likely_fractional_days = False

            # Check 1: Column name suggests seconds but values are < 1 (fractional days)
            if ('sec' in self.target_col.lower() or 'time' in self.target_col.lower()) and max_val < 1.0:
                is_likely_fractional_days = True
                print(f"🔍 DETECTED: Column '{self.target_col}' has '_sec' in name but values < 1.0")
                print(f"   → This is a common pattern: column labeled 'seconds' stored as fractional days")

            # Check 2: Even without 'sec' in name, if max < 1, assume fractional days
            elif max_val < 1.0:
                is_likely_fractional_days = True
                print(f"🔍 DETECTED: Values in '{self.target_col}' are < 1.0 (max={max_val:.6f})")

            # Apply scaling
            if is_likely_fractional_days:
                self.target_scale = 86400.0
                scaled_max = max_val * 86400.0
                scaled_mean = mean_val * 86400.0
                print(f"✅ Converting from FRACTIONAL DAYS → SECONDS (scale × 86400)")
                print(f"   Original range: [{sample_values.min():.6f}, {max_val:.6f}] days")
                print(f"   Converted range: [{sample_values.min()*86400:.2f}, {scaled_max:.2f}] seconds")
                print(f"   Mean: {scaled_mean:.2f} seconds (~{scaled_mean/60:.1f} minutes)")
            else:
                self.target_scale = 1.0
                print(f"✅ Target '{self.target_col}' is already in SECONDS (no scaling needed)")
                print(f"   Range: [{sample_values.min():.1f}, {max_val:.1f}] seconds")
                print(f"   Mean: {mean_val:.2f} seconds (~{mean_val/60:.1f} minutes)")
        else:
            self.target_scale = 1.0
            print(f"⚠️  Could not sample target values to infer units. Defaulting target_scale=1.0")

        # Try to infer destination stop id column for node set union
        def find(cands):
            for c in cands:
                for col in df_train.columns:
                    if col.lower() == c:
                        return col
            return None
        self.dest_col = find(['destinationstopid', 'destination_stop_id', 'to_stop_id', 'to', 'destination'])

        # Identify feature columns (all numeric except time and target)
        numeric_cols = df_train.select_dtypes(include=[np.number]).columns.tolist()
        drop = set([self.time_col, self.target_col] + (self.cfg.drop_cols or []))
        feature_cols = [c for c in numeric_cols if c not in drop]
        if self.station_col in feature_cols:
            feature_cols.remove(self.station_col)

        if len(feature_cols) == 0:
            raise ValueError("No feature columns found. Please check your data or specify columns to exclude.")

        self.feature_cols = feature_cols

        # Build station index from training data only (data is already split)
        self._fit_station_index(df_train)

        # Panelize and build sequences for training data
        X_train, Y_train, _ = self._panelize(df_train)
        X_seq_tr, y_tr, node_tr = self._build_sequences(X_train, Y_train, self.cfg.seq_len, self.cfg.pred_horizon)

        # FIT NORMALIZATION on training targets (for training stability)
        if self.normalize_targets and len(y_tr) > 0:
            self.target_mean = float(np.mean(y_tr))
            self.target_std = float(np.std(y_tr))
            if self.target_std < 1e-6:  # Avoid division by zero
                print(f"⚠️  Warning: Target std is very small ({self.target_std:.6f}), disabling normalization")
                self.normalize_targets = False
                self.target_std = 1.0
            else:
                print(f"📊 Target normalization statistics (AFTER scaling to seconds):")
                print(f"   Raw range: [{y_tr.min():.2f}, {y_tr.max():.2f}] seconds")
                print(f"   Mean: {self.target_mean:.2f} seconds, Std: {self.target_std:.2f} seconds")
                # Normalize training targets
                y_tr_normalized = (y_tr - self.target_mean) / self.target_std
                print(f"   Normalized range: [{y_tr_normalized.min():.4f}, {y_tr_normalized.max():.4f}]")
                print(f"   ✓ Targets will be normalized for training (mean=0, std=1)")
                y_tr = y_tr_normalized

        train_ds = PanelDataset(X_seq_tr, y_tr, node_tr)

        # Process validation data if provided
        val_ds = None
        if val_csv and os.path.exists(val_csv):
            print(f"\n📂 Loading validation data...")
            df_val = self._clean(self._load_csv(val_csv))

            # CRITICAL FIX: Apply the same preprocessing to validation data
            # Check if we need to add trip totals (if those columns exist in training features)
            if 'total_travel_time_sec' in self.feature_cols or 'total_distance_km' in self.feature_cols:
                print(f"   🔧 Applying preprocessing to validation data (matching training)...")
                # Import add_trip_totals if it's defined in the calling script
                # For now, we'll apply the logic inline
                df_val = df_val.copy()
                if 'travel_time_sec' in df_val.columns and 'distance_m' in df_val.columns:
                    df_val['travel_time_sec'] = df_val['travel_time_sec'].astype(float)
                    df_val['distance_m'] = df_val['distance_m'].astype(float)
                    df_val['timestamp'] = pd.to_datetime(df_val['timestamp'])
                    df_val['date'] = df_val['timestamp'].dt.date

                    df_val['trip_key'] = (
                        df_val['trip_id'].astype(str) + '_' +
                        df_val['date'].astype(str) + '_' +
                        df_val['originStopName'].astype(str) + '_' +
                        df_val['destinationStopName'].astype(str)
                    )

                    trip_totals = df_val.groupby('trip_key').agg(
                        total_travel_time_sec=('travel_time_sec', 'sum'),
                        total_distance_km=('distance_m', 'sum')
                    ).reset_index()

                    df_val = df_val.merge(trip_totals, on='trip_key', how='left')
                    print(f"   ✓ Validation preprocessing complete")

            # Filter to known stations from training set
            df_val = df_val[df_val[self.station_col].astype(str).isin(self.station_to_idx.keys())]
            if len(df_val) > 0:
                try:
                    X_val, Y_val, _ = self._panelize(df_val)
                    X_seq_v, y_v, node_v = self._build_sequences(X_val, Y_val, self.cfg.seq_len, self.cfg.pred_horizon)
                    if len(X_seq_v) > 0:
                        # Normalize validation targets using TRAINING statistics
                        if self.normalize_targets:
                            y_v = (y_v - self.target_mean) / self.target_std
                        val_ds = PanelDataset(X_seq_v, y_v, node_v)
                    else:
                        print(f"⚠️  Validation set produced zero sequence samples after filtering; proceeding without val.")
                except ValueError as e:
                    print(f"⚠️  Validation preprocessing warning: {e}. Proceeding without val.")
                except KeyError as e:
                    print(f"⚠️  Validation preprocessing error: {e}")
                    print(f"   Missing columns - validation data may need same preprocessing as training")
                    print(f"   Proceeding without validation data")

        meta = {
            'stations': self.idx_to_station,
            'feature_cols': self.feature_cols,
            'time_col': self.time_col,
            'station_col': self.station_col,
            'target_col': self.target_col,
            'dest_col': self.dest_col,
            'target_scale': self.target_scale,
            'target_mean': self.target_mean,
            'target_std': self.target_std,
            'normalize_targets': self.normalize_targets,
            'target_units': 'seconds' if self.target_scale != 1.0 else 'seconds'
        }
        return train_ds, val_ds, meta

    def transform_only(self, csv_path: str) -> 'PanelDataset':
        # For test/holdout using fitted pipeline
        if not self.station_to_idx:
            raise RuntimeError("Call fit_transform first before transform_only")

        df = self._clean(self._load_csv(csv_path))

        # Filter to known stations only - ENSURE TYPE CONSISTENCY
        # Convert both to strings for comparison to avoid int/str mismatch
        df[self.station_col] = df[self.station_col].astype(str)
        known_stations = set(str(k) for k in self.station_to_idx.keys())
        df = df[df[self.station_col].isin(known_stations)]

        # Check if we have any data left after filtering
        if len(df) == 0:
            print(f"⚠️  Warning: No samples in {csv_path} after filtering to known stations")
            print(f"⚠️  Known stations: {sorted(list(known_stations))[:10]}...")
            print(f"⚠️  CSV stations sample: {df[self.station_col].unique()[:10].tolist() if len(df) > 0 else 'None - DataFrame empty before filtering'}")
            print(f"⚠️  Returning empty dataset - skipping evaluation")
            return PanelDataset(
                np.empty((0, self.cfg.seq_len, len(self.station_to_idx), len(self.feature_cols))),
                np.empty(0),
                np.empty(0, dtype=np.int64)
            )

        # Panelize and build sequences
        try:
            X, Y, _ = self._panelize(df)
            X_seq, y, node_idx = self._build_sequences(X, Y, self.cfg.seq_len, self.cfg.pred_horizon)
        except ValueError as e:
            print(f"⚠️  Warning: {e}")
            print(f"⚠️  Dataset may be too small or fragmented - returning empty dataset for evaluation")
            return PanelDataset(
                np.empty((0, self.cfg.seq_len, len(self.station_to_idx), len(self.feature_cols))),
                np.empty(0),
                np.empty(0, dtype=np.int64)
            )

        # Check if sequence building produced any samples
        if len(X_seq) == 0:
            print(f"⚠️  Warning: No sequences could be built from {csv_path}")
            print(f"⚠️  Dataset may be too small or fragmented - skipping evaluation")
            return PanelDataset(
                np.empty((0, self.cfg.seq_len, len(self.station_to_idx), len(self.feature_cols))),
                np.empty(0),
                np.empty(0, dtype=np.int64)
            )

        # Normalize test targets using TRAINING statistics (for fair evaluation)
        if self.normalize_targets:
            y = (y - self.target_mean) / self.target_std

        return PanelDataset(X_seq, y, node_idx)

    def make_loaders(self, train_ds: 'PanelDataset', val_ds: Optional['PanelDataset'] = None) -> Tuple[DataLoader, Optional[DataLoader]]:
        train_loader = DataLoader(train_ds, batch_size=self.cfg.batch_size, shuffle=True, num_workers=self.cfg.num_workers)
        val_loader = None
        if val_ds is not None:
            val_loader = DataLoader(val_ds, batch_size=self.cfg.batch_size, shuffle=False, num_workers=self.cfg.num_workers)
        return train_loader, val_loader

    def denormalize(self, values: np.ndarray) -> np.ndarray:
        """
        Convert normalized predictions back to original scale (seconds).
        Use this for evaluation metrics to report in meaningful units.

        Args:
            values: Normalized predictions (mean=0, std=1)

        Returns:
            Values in seconds (already scaled from fractional days if needed)
        """
        if self.normalize_targets:
            return values * self.target_std + self.target_mean
        return values

    def normalize(self, values: np.ndarray) -> np.ndarray:
        """
        Normalize values using fitted statistics.
        Used for test/holdout data.

        Args:
            values: Values in seconds

        Returns:
            Normalized values (mean=0, std=1)
        """
        if self.normalize_targets:
            return (values - self.target_mean) / self.target_std
        return values

    def get_scaling_info(self) -> Dict:
        """
        Get information about how targets are scaled and normalized.
        Useful for understanding model inputs/outputs.

        Returns:
            Dictionary with scaling information
        """
        return {
            'original_units': 'fractional_days' if self.target_scale == 86400.0 else 'seconds',
            'model_input_units': 'normalized (mean=0, std=1)' if self.normalize_targets else 'seconds',
            'model_output_units': 'normalized (mean=0, std=1)' if self.normalize_targets else 'seconds',
            'metrics_units': 'seconds',
            'target_scale': self.target_scale,
            'target_mean_seconds': self.target_mean,
            'target_std_seconds': self.target_std,
            'normalize_targets': self.normalize_targets,
            'denormalize_instructions': 'Call pipeline.denormalize(predictions) to get seconds'
        }

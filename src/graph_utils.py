import os
from typing import List, Optional, Tuple, Dict

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch  # added for curved shortcut arcs


def _infer_edge_columns(df: pd.DataFrame) -> Tuple[Optional[str], Optional[str], Optional[str]]:
    cols = [c.lower() for c in df.columns]
    # candidates for source/destination
    src_cands = ['src', 'source', 'from', 'from_station', 'station_from', 'u']
    dst_cands = ['dst', 'destination', 'to', 'to_station', 'station_to', 'v']
    w_cands = ['weight', 'w', 'score', 'delay_weight', 'cost', 'capacity']
    def find(cands):
        for c in cands:
            for col in df.columns:
                if col.lower() == c:
                    return col
        return None
    src = find(src_cands)
    dst = find(dst_cands)
    w = find(w_cands)
    return src, dst, w


def load_adjacency(social_csv_path: str, station_list: List[str]) -> np.ndarray:
    """
    Build adjacency (N x N) from social_function.csv (or similar).
    If file/columns missing, fallback to identity adjacency.
    The function normalizes weights to [0,1] and ensures self-loops.
    """
    N = len(station_list)
    if not os.path.exists(social_csv_path):
        # Identity
        A = np.eye(N, dtype=np.float32)
        return A
    df = pd.read_csv(social_csv_path)
    if df.empty or df.shape[1] < 2:
        return np.eye(N, dtype=np.float32)
    src_col, dst_col, w_col = _infer_edge_columns(df)
    if src_col is None or dst_col is None:
        return np.eye(N, dtype=np.float32)
    # Try to map station ids/names robustly by string match
    station_to_idx = {str(s): i for i, s in enumerate(station_list)}
    A = np.zeros((N, N), dtype=np.float32)
    for _, row in df.iterrows():
        s = str(row[src_col])
        d = str(row[dst_col])
        i = station_to_idx.get(s)
        j = station_to_idx.get(d)
        if i is None or j is None:
            continue
        w = float(row[w_col]) if (w_col is not None and pd.notna(row[w_col])) else 1.0
        if w < 0:
            w = 0.0
        A[i, j] += w
        A[j, i] += w  # assume undirected influence; adjust if needed
    # Normalize and add self loops
    if A.max() > 0:
        A = A / (A.max() + 1e-8)
    np.fill_diagonal(A, 1.0)
    # Row-normalize for stability
    row_sum = A.sum(axis=1, keepdims=True) + 1e-8
    A = A / row_sum
    return A.astype(np.float32)


# --- GMAN-based graph construction from trip data ---

def _infer_trip_columns(df: pd.DataFrame) -> Tuple[Optional[str], Optional[str], Optional[str], Optional[str], Optional[str], Optional[str]]:
    """Infer origin/destination ID and lat/lon column names from dataset.
    Returns: origin_id, dest_id, origin_lat, origin_lon, dest_lat, dest_lon
    """
    def find(cands):
        for c in cands:
            for col in df.columns:
                if col.lower() == c:
                    return col
        return None
    origin_id = find(['originstopid', 'origin_stop_id', 'from_stop_id', 'from', 'origin'])
    dest_id = find(['destinationstopid', 'destination_stop_id', 'to_stop_id', 'to', 'destination'])
    origin_lat = find(['originlat', 'origin_lat', 'from_lat', 'lat_from'])
    origin_lon = find(['originlon', 'origin_lon', 'from_lon', 'lng_from', 'long_from', 'longitude_from'])
    dest_lat = find(['destinationlat', 'destination_lat', 'to_lat', 'lat_to'])
    dest_lon = find(['destinationlon', 'destination_lon', 'to_lon', 'lng_to', 'long_to', 'longitude_to'])
    return origin_id, dest_id, origin_lat, origin_lon, dest_lat, dest_lon


def _haversine_meters(lat1: np.ndarray, lon1: np.ndarray, lat2: np.ndarray, lon2: np.ndarray) -> np.ndarray:
    R = 6371000.0  # meters
    lat1_rad = np.radians(lat1)
    lon1_rad = np.radians(lon1)
    lat2_rad = np.radians(lat2)
    lon2_rad = np.radians(lon2)
    dlat = lat2_rad - lat1_rad
    dlon = lon2_rad - lon1_rad
    a = np.sin(dlat / 2.0) ** 2 + np.cos(lat1_rad) * np.cos(lat2_rad) * np.sin(dlon / 2.0) ** 2
    c = 2 * np.arctan2(np.sqrt(a), np.sqrt(1 - a) + 1e-12)
    d = R * c
    return d


def build_gman_adjacency_from_csv(csv_path: str,
                                   station_list: List[str],
                                   epsilon: float = 0.1,
                                   directed: bool = True,
                                   max_rows: Optional[int] = None) -> np.ndarray:
    """
    Construct weighted adjacency using GMAN's exponential distance decay from a trip dataset.
    - Nodes are provided by station_list (order preserved)
    - Edges are formed from origin->destination pairs
    - Edge weights: w_ij = exp(-(d_ij^2)/(sigma^2)), thresholded by epsilon
    - Distances d_ij computed via haversine from origin(lat,lon) to destination(lat,lon)
    """
    N = len(station_list)
    if not os.path.exists(csv_path) or N == 0:
        return np.eye(N, dtype=np.float32)
    df = pd.read_csv(csv_path, nrows=max_rows, low_memory=False)
    if df.empty:
        return np.eye(N, dtype=np.float32)
    origin_id, dest_id, o_lat, o_lon, d_lat, d_lon = _infer_trip_columns(df)
    required = [origin_id, dest_id, o_lat, o_lon, d_lat, d_lon]
    if any(c is None for c in required):
        # Cannot construct; fallback to identity
        print(f"⚠️  Missing required columns for GMAN graph construction")
        print(f"   Found columns: {list(df.columns)}")
        print(f"   Need: origin_id, dest_id, origin_lat, origin_lon, dest_lat, dest_lon")
        return np.eye(N, dtype=np.float32)

    # DEBUG: Print station list and CSV sample
    print(f"\n🔍 GRAPH CONSTRUCTION DEBUG:")
    print(f"   Station list (first 10): {station_list[:10]}")
    print(f"   Station list type: {type(station_list[0]) if station_list else 'empty'}")
    print(f"   Total stations: {len(station_list)}")
    print(f"\n   CSV columns found: {origin_id}, {dest_id}")
    print(f"   CSV sample origin IDs: {df[origin_id].unique()[:10].tolist()}")
    print(f"   CSV sample dest IDs: {df[dest_id].unique()[:10].tolist()}")
    print(f"   CSV origin ID type: {type(df[origin_id].iloc[0])}")

    # Filter to known stations
    station_set = set(str(s) for s in station_list)
    print(f"\n   Station set (first 10): {list(station_set)[:10]}")

    df_before = len(df)
    df = df[df[origin_id].astype(str).isin(station_set) & df[dest_id].astype(str).isin(station_set)].copy()
    df_after = len(df)
    print(f"   Rows before filtering: {df_before}")
    print(f"   Rows after filtering to known stations: {df_after}")
    print(f"   Rows dropped: {df_before - df_after}")

    if df_after == 0:
        print(f"\n❌ PROBLEM DETECTED: All rows filtered out!")
        print(f"   This means station IDs in CSV don't match station_list")
        print(f"   Checking a few examples:")
        sample_df = pd.read_csv(csv_path, nrows=5)
        for idx, row in sample_df.iterrows():
            orig = str(row[origin_id])
            dest = str(row[dest_id])
            print(f"     Row {idx}: origin='{orig}' (in list: {orig in station_set}), dest='{dest}' (in list: {dest in station_set})")
        return np.eye(N, dtype=np.float32)

    # Drop rows with missing coordinates
    df = df.dropna(subset=[o_lat, o_lon, d_lat, d_lon])
    if df.empty:
        print(f"   All rows have missing coordinates")
        return np.eye(N, dtype=np.float32)
    # Ensure numeric lat/lon
    df[o_lat] = pd.to_numeric(df[o_lat], errors='coerce')
    df[o_lon] = pd.to_numeric(df[o_lon], errors='coerce')
    df[d_lat] = pd.to_numeric(df[d_lat], errors='coerce')
    df[d_lon] = pd.to_numeric(df[d_lon], errors='coerce')
    df = df.dropna(subset=[o_lat, o_lon, d_lat, d_lon])
    if df.empty:
        return np.eye(N, dtype=np.float32)
    # Compute per-row distances
    dists = _haversine_meters(df[o_lat].values, df[o_lon].values, df[d_lat].values, df[d_lon].values)
    df['_dist_m'] = dists
    # Aggregate per origin-destination pair
    grp = df.groupby([origin_id, dest_id])['_dist_m'].median().reset_index()
    if grp.empty:
        return np.eye(N, dtype=np.float32)

    print(f"   Unique origin-destination pairs: {len(grp)}")

    # Compute sigma and weights
    sigma = float(grp['_dist_m'].std())
    if not np.isfinite(sigma) or sigma <= 1e-6:
        sigma = float(max(grp['_dist_m'].mean(), 1.0))
    grp['weight'] = np.exp(- (grp['_dist_m'] ** 2) / (sigma ** 2))

    print(f"   Weights before epsilon threshold: min={grp['weight'].min():.6f}, max={grp['weight'].max():.6f}")

    grp = grp[grp['weight'] >= float(epsilon)]

    print(f"   Pairs after epsilon={epsilon} threshold: {len(grp)}")

    # Build adjacency
    idx_map = {str(s): i for i, s in enumerate(station_list)}
    A = np.zeros((N, N), dtype=np.float32)
    edges_added = 0

    print(f"\n   🔧 Station ID mapping sample:")
    print(f"      idx_map keys (first 5): {list(idx_map.keys())[:5]}")

    for _, row in grp.iterrows():
        # Convert to string consistently to match station_list format
        orig_str = str(int(row[origin_id])) if pd.notna(row[origin_id]) else None
        dest_str = str(int(row[dest_id])) if pd.notna(row[dest_id]) else None

        i = idx_map.get(orig_str)
        j = idx_map.get(dest_str)

        if i is None or j is None:
            # Debug first mismatch
            if edges_added == 0:
                print(f"      First mismatch: orig='{orig_str}' (in map: {orig_str in idx_map}), dest='{dest_str}' (in map: {dest_str in idx_map})")
            continue
        w = float(row['weight'])
        if directed:
            A[i, j] = max(A[i, j], w)
        else:
            A[i, j] = max(A[i, j], w)
            A[j, i] = max(A[j, i], w)
        edges_added += 1

    print(f"   Edges added to adjacency matrix: {edges_added}")
    print(f"   Non-zero entries before normalization: {(A > 0).sum()}")

    # If undirected requested, symmetrize fully
    if not directed:
        A = np.maximum(A, A.T)
    # Add self-loops and row normalize
    np.fill_diagonal(A, 1.0)
    row_sum = A.sum(axis=1, keepdims=True) + 1e-8
    A = A / row_sum

    print(f"   Final non-zero entries: {(A > 0).sum()}")
    print(f"   Final edge count (excluding diagonal): {(A > 0).sum() - N}\n")

    return A.astype(np.float32)


# -------------- New: Segment extraction, contextual vectors, and multi-view adjacency --------------

def _infer_time_col(df: pd.DataFrame) -> Optional[str]:
    for c in ['timestamp', 'time', 'datetime', 'date', 'created_at']:
        for col in df.columns:
            if col.lower() == c:
                return col
    return None


def extract_segments_with_coords(df: pd.DataFrame) -> Tuple[pd.DataFrame, str]:
    """
    Create a 'segment_id' column as f"{origin}->{dest}" and compute segment midpoints (lat, lon).
    Returns the modified DataFrame and the name of the created id column.
    Required columns (inferred): originStopID, destinationStopID, originLat, originLon, destinationLat, destinationLon
    """
    origin_id, dest_id, o_lat, o_lon, d_lat, d_lon = _infer_trip_columns(df)
    required = [origin_id, dest_id, o_lat, o_lon, d_lat, d_lon]
    if any(c is None for c in required):
        raise ValueError("Missing origin/destination id or coordinate columns; cannot build segments.")
    dfx = df.copy()
    dfx['segment_id'] = dfx[origin_id].astype(str) + '->' + dfx[dest_id].astype(str)
    # ensure numeric and non-null coordinates
    for c in [o_lat, o_lon, d_lat, d_lon]:
        dfx[c] = pd.to_numeric(dfx[c], errors='coerce')
    dfx = dfx.dropna(subset=[o_lat, o_lon, d_lat, d_lon])
    dfx['_mid_lat'] = (dfx[o_lat] + dfx[d_lat]) / 2.0
    dfx['_mid_lon'] = (dfx[o_lon] + dfx[d_lon]) / 2.0
    return dfx, 'segment_id'


def aggregate_contextual_features(df: pd.DataFrame) -> Tuple[pd.DataFrame, List[str]]:
    """
    Aggregate a contextual vector per segment as specified.
    Produces numeric features only; categorical mode_congestionLevel is encoded via codes.
    Returns (context_df indexed by segment_id, feature_names)
    """
    dfx = df.copy()
    seg_col = 'segment_id'
    if seg_col not in dfx.columns:
        dfx, _ = extract_segments_with_coords(dfx)
    # Rename some candidate columns to a standard set if present
    rename_map = {}
    if 'precipitation' in dfx.columns and 'total_precipitation' not in dfx.columns:
        rename_map['precipitation'] = 'total_precipitation'
    dfx = dfx.rename(columns=rename_map)
    # Cast numeric candidates safely
    num_cols = [c for c in ['distance_m', 'dwellTime_sec', 'speed_kph', 'is_peak_hour',
                            'temperature_2m', 'total_precipitation', 'arrivalDelay', 'windspeed_10m',
                            'is_delayed'] if c in dfx.columns]
    for c in num_cols:
        dfx[c] = pd.to_numeric(dfx[c], errors='coerce')
    # congestion level handling (categorical mode)
    cong_col = 'congestionLevel' if 'congestionLevel' in dfx.columns else None
    agg_dict: Dict[str, Tuple[str, str]] = {}
    feats: Dict[str, pd.Series] = {}
    grp = dfx.groupby(seg_col)
    # distance_km
    if 'distance_m' in dfx.columns:
        feats['distance_km'] = grp['distance_m'].mean() / 1000.0
    if 'dwellTime_sec' in dfx.columns:
        feats['avg_dwellTime_sec'] = grp['dwellTime_sec'].mean()
    if 'speed_kph' in dfx.columns:
        feats['avg_speed_kph'] = grp['speed_kph'].mean()
    if cong_col:
        # mode then convert to code per mode ordering
        mode_series = grp[cong_col].agg(lambda x: x.mode().iat[0] if not x.mode().empty else np.nan)
        # consistent category mapping
        cats = pd.Categorical(mode_series.dropna().astype(str))
        codes_map = {cat: i for i, cat in enumerate(cats.categories)}
        mode_code = mode_series.astype(str).map(codes_map).astype(float)
        feats['mode_congestionLevel_code'] = mode_code
    if 'is_peak_hour' in dfx.columns:
        feats['is_peak_hour_ratio'] = grp['is_peak_hour'].mean()
    if 'temperature_2m' in dfx.columns:
        feats['avg_temperature_2m'] = grp['temperature_2m'].mean()
    if 'total_precipitation' in dfx.columns:
        feats['total_precipitation'] = grp['total_precipitation'].sum()
    if 'arrivalDelay' in dfx.columns:
        feats['avg_arrivalDelay'] = grp['arrivalDelay'].mean()
    if 'windspeed_10m' in dfx.columns:
        feats['avg_windspeed_10m'] = grp['windspeed_10m'].mean()
    if 'is_delayed' in dfx.columns:
        feats['is_delayed_ratio'] = grp['is_delayed'].mean()
    # Combine into DataFrame
    if not feats:
        raise ValueError("No contextual features could be aggregated. Check dataset column names.")
    ctx_df = pd.DataFrame(feats)
    # Fill any NaNs with column medians
    ctx_df = ctx_df.fillna(ctx_df.median(numeric_only=True))
    ctx_df = ctx_df.replace([np.inf, -np.inf], np.nan).fillna(0.0)
    feature_names = list(ctx_df.columns)
    return ctx_df, feature_names


def build_spatial_adjacency_from_segments(df: pd.DataFrame,
                                          segment_list: List[str],
                                          sigma_km: Optional[float] = None,
                                          epsilon: float = 0.1,
                                          normalize: str = 'sym') -> np.ndarray:
    """
    Build distance-based adjacency A for segments using haversine distance between segment midpoints.
    - sigma_km: if None, set to mean pairwise distance (km) across sampled pairs.
    - epsilon: threshold on weight w_ij = exp(-d^2/sigma^2)
    - normalize: 'row' or 'sym'
    """
    if 'segment_id' not in df.columns or '_mid_lat' not in df.columns or '_mid_lon' not in df.columns:
        df, _ = extract_segments_with_coords(df)
    # filter to provided segments and drop missing coords
    seg_set = set(segment_list)
    dfx = df[df['segment_id'].astype(str).isin(seg_set)].copy()
    dfx = dfx.dropna(subset=['_mid_lat', '_mid_lon'])
    # representative midpoint per segment (median is robust)
    cent = dfx.groupby('segment_id').agg(lat=('_mid_lat', 'median'), lon=('_mid_lon', 'median'))
    # ensure ordering matches segment_list
    cent = cent.reindex(segment_list)
    lat = cent['lat'].values.astype(float)
    lon = cent['lon'].values.astype(float)
    N = len(segment_list)
    # compute pairwise distances (km)
    dists = _haversine_meters(lat[:, None], lon[:, None], lat[None, :], lon[None, :]) / 1000.0
    # choose sigma
    if sigma_km is None:
        # use mean of upper triangle excluding zeros
        tri = dists[np.triu_indices(N, k=1)]
        tri = tri[np.isfinite(tri)]
        sigma_km = float(tri.mean()) if tri.size > 0 else 1.0
        if not np.isfinite(sigma_km) or sigma_km <= 1e-6:
            sigma_km = 1.0
    # weights
    W = np.exp(- (dists ** 2) / (sigma_km ** 2))
    # threshold
    W[W < float(epsilon)] = 0.0
    # normalize BEFORE setting self-loops
    if normalize == 'row':
        row_sum = W.sum(axis=1, keepdims=True) + 1e-8
        W = W / row_sum
    else:  # symmetric
        deg = np.sum(W, axis=1) + 1e-8
        D_inv_sqrt = np.diag(1.0 / np.sqrt(deg))
        W = D_inv_sqrt @ W @ D_inv_sqrt
    # set self-loops AFTER normalization
    np.fill_diagonal(W, 1.0)
    return W.astype(np.float32)


def build_contextual_adjacency_from_vectors(ctx_df: pd.DataFrame,
                                             segment_list: List[str],
                                             sigma: Optional[float] = None,
                                             epsilon: float = 0.1,
                                             normalize: str = 'sym') -> np.ndarray:
    """
    Build functional adjacency B using cosine distance between contextual vectors.
    - ctx_df: DataFrame indexed by segment_id, columns are numeric features
    - sigma: bandwidth for Gaussian over cosine distance; default = mean cosine distance
    """
    ctx = ctx_df.reindex(segment_list).values.astype(float)
    # standardize features per column for fair cosine distances
    mu = np.nanmean(ctx, axis=0, keepdims=True)
    sigma_col = np.nanstd(ctx, axis=0, keepdims=True) + 1e-8
    X = (ctx - mu) / sigma_col
    # normalize rows to unit norm
    norms = np.linalg.norm(X, axis=1, keepdims=True) + 1e-8
    Xn = X / norms
    # cosine similarity and distance
    S = Xn @ Xn.T
    S = np.clip(S, -1.0, 1.0)
    D = 1.0 - S
    # choose sigma as mean distance of upper triangle
    N = X.shape[0]
    if sigma is None:
        tri = D[np.triu_indices(N, k=1)]
        tri = tri[np.isfinite(tri)]
        sigma = float(tri.mean()) if tri.size > 0 else 1.0
        if not np.isfinite(sigma) or sigma <= 1e-6:
            sigma = 1.0
    W = np.exp(- (D ** 2) / (sigma ** 2))
    W[W < float(epsilon)] = 0.0
    # normalize BEFORE setting self-loops
    if normalize == 'row':
        row_sum = W.sum(axis=1, keepdims=True) + 1e-8
        W = W / row_sum
    else:
        deg = np.sum(W, axis=1) + 1e-8
        D_inv_sqrt = np.diag(1.0 / np.sqrt(deg))
        W = D_inv_sqrt @ W @ D_inv_sqrt
    # set self-loops AFTER normalization
    np.fill_diagonal(W, 1.0)
    return W.astype(np.float32)


def build_optional_third_view(ctx_df: pd.DataFrame,
                              segment_list: List[str],
                              sigma: Optional[float] = None,
                              epsilon: float = 0.1,
                              normalize: str = 'sym') -> Optional[np.ndarray]:
    """
    Optional third adjacency based on dwell time difference.
    w_ij = exp(-|avg_dwell_i - avg_dwell_j|^2 / sigma^2)
    Returns None if avg_dwellTime_sec is unavailable.
    """
    if 'avg_dwellTime_sec' not in ctx_df.columns:
        return None
    v = ctx_df.reindex(segment_list)['avg_dwellTime_sec'].values.astype(float)
    diff = np.abs(v[:, None] - v[None, :])
    if sigma is None:
        tri = diff[np.triu_indices(len(v), k=1)]
        tri = tri[np.isfinite(tri)]
        sigma = float(tri.mean()) if tri.size > 0 else 1.0
        if not np.isfinite(sigma) or sigma <= 1e-6:
            sigma = 1.0
    W = np.exp(- (diff ** 2) / (sigma ** 2))
    W[W < float(epsilon)] = 0.0
    # normalize BEFORE setting self-loops
    if normalize == 'row':
        row_sum = W.sum(axis=1, keepdims=True) + 1e-8
        W = W / row_sum
    else:
        deg = np.sum(W, axis=1) + 1e-8
        D_inv_sqrt = np.diag(1.0 / np.sqrt(deg))
        W = D_inv_sqrt @ W @ D_inv_sqrt
    # set self-loops AFTER normalization
    np.fill_diagonal(W, 1.0)
    return W.astype(np.float32)


def build_multi_view_from_csv(csv_path: str,
                              segment_list: List[str],
                              epsilon_A: float = 0.1,
                              epsilon_B: float = 0.1,
                              normalize: str = 'sym',
                              max_rows: Optional[int] = None) -> Tuple[np.ndarray, np.ndarray, Optional[np.ndarray], pd.DataFrame, List[str]]:
    """
    High-level helper to compute:
      - Contextual vectors per segment (ctx_df)
      - Spatial adjacency A (distance-based)
      - Functional adjacency B (cosine-based)
      - Optional third view C based on dwell time differences
    Returns (A, B, C, ctx_df, ctx_feature_names)
    """
    if not os.path.exists(csv_path):
        N = len(segment_list)
        eye = np.eye(N, dtype=np.float32)
        # empty context
        ctx_df = pd.DataFrame(index=segment_list)
        return eye, eye, None, ctx_df, []
    df = pd.read_csv(csv_path, nrows=max_rows, low_memory=False)
    if df.empty:
        N = len(segment_list)
        eye = np.eye(N, dtype=np.float32)
        ctx_df = pd.DataFrame(index=segment_list)
        return eye, eye, None, ctx_df, []
    df, _ = extract_segments_with_coords(df)
    # Contextual aggregation
    ctx_df, feature_names = aggregate_contextual_features(df)
    # Build A and B
    A = build_spatial_adjacency_from_segments(df, segment_list, sigma_km=None, epsilon=epsilon_A, normalize=normalize)
    B = build_contextual_adjacency_from_vectors(ctx_df, segment_list, sigma=None, epsilon=epsilon_B, normalize=normalize)
    C = build_optional_third_view(ctx_df, segment_list, sigma=None, epsilon=max(epsilon_A, epsilon_B), normalize=normalize)
    return A, B, C, ctx_df, feature_names


def build_mtmag_spatio_functional_adjacency_from_csv(csv_path: str,
                                                    segment_list: List[str],
                                                    alpha: float = 0.5,
                                                    epsilon: float = 0.1,
                                                    normalize: str = 'sym',
                                                    max_rows: Optional[int] = None) -> Tuple[np.ndarray, pd.DataFrame, List[str]]:
    """
    Build an MTMAG-style spatio-functional adjacency by combining the spatial adjacency (A)
    and the functional/contextual adjacency (B) produced from the dataset.

    The combination strategy used here is a weighted convex combination of similarity matrices:
      W = alpha * A + (1 - alpha) * B

    - csv_path: path to trip CSV (same format expected by other builders)
    - segment_list: ordered list of segment ids (string) to index the adjacency
    - alpha: weight for the spatial view in [0,1]. alpha=1 -> only spatial, alpha=0 -> only functional
    - epsilon: threshold to sparsify small weights (values < epsilon set to 0)
    - normalize: 'row' or 'sym' normalization applied after fusion
    - max_rows: optional limit for fast sampling

    Returns (W, ctx_df, feature_names)
    """
    # Get multi-view components (A, B, C, ctx_df)
    try:
        A, B, C, ctx_df, feature_names = build_multi_view_from_csv(csv_path, segment_list,
                                                                   epsilon_A=epsilon, epsilon_B=epsilon,
                                                                   normalize=normalize, max_rows=max_rows)
    except Exception:
        # Fall back to identity adjacency and empty context
        N = len(segment_list)
        W = np.eye(N, dtype=np.float32)
        ctx_df = pd.DataFrame(index=segment_list)
        return W, ctx_df, []

    # Ensure matrices are same shape
    N = len(segment_list)
    if A.shape != (N, N):
        A = np.eye(N, dtype=np.float32)
    if B.shape != (N, N):
        B = np.eye(N, dtype=np.float32)

    # Convex combination of similarity matrices
    alpha = float(alpha)
    if alpha < 0.0:
        alpha = 0.0
    if alpha > 1.0:
        alpha = 1.0
    W = alpha * A + (1.0 - alpha) * B

    # Sparsify small weights and enforce self-loops
    W[W < float(epsilon)] = 0.0
    np.fill_diagonal(W, 1.0)

    # Normalize
    if normalize == 'row':
        row_sum = W.sum(axis=1, keepdims=True) + 1e-8
        W = W / row_sum
    else:
        deg = np.sum(W, axis=1)
        D_inv_sqrt = np.diag(1.0 / np.sqrt(deg + 1e-8))
        W = D_inv_sqrt @ W @ D_inv_sqrt

    return W.astype(np.float32), ctx_df, feature_names


def visualize_segment_nodes(csv_path: str,
                            output_dir: str,
                            max_rows: Optional[int] = 100000,
                            show_connections: bool = True) -> None:
    """
    Visualize segment nodes extracted from the data.
    Shows origin stops, destination stops, segment midpoints, and optionally connections.

    Args:
        csv_path: Path to train.csv file
        output_dir: Directory to save output visualizations
        max_rows: Maximum number of rows to process
        show_connections: Whether to draw lines connecting origin->midpoint->destination
    """
    os.makedirs(output_dir, exist_ok=True)

    print("="*70)
    print("SEGMENT NODE VISUALIZATION")
    print("="*70)

    # Read data
    print(f"\n📂 Loading data from: {csv_path}")
    print(f"   Reading up to {max_rows:,} rows...")

    df = pd.read_csv(csv_path, nrows=max_rows, low_memory=False)
    print(f"   ✓ Loaded {len(df):,} rows")

    # Extract segments with coordinates
    print(f"\n🔧 Extracting segments with coordinates...")
    df_segments, seg_col = extract_segments_with_coords(df)

    print(f"   ✓ Created segment_id column")
    print(f"   ✓ Computed segment midpoints (_mid_lat, _mid_lon)")

    # Get unique segments
    unique_segments = df_segments.groupby('segment_id').first().reset_index()
    n_segments = len(unique_segments)

    print(f"\n📊 Segment Statistics:")
    print(f"   Total observations: {len(df_segments):,}")
    print(f"   Unique segments: {n_segments:,}")

    # Get coordinate column names
    origin_id, dest_id, o_lat, o_lon, d_lat, d_lon = _infer_trip_columns(df)

    # Get unique stops
    origin_stops = unique_segments[[o_lat, o_lon, origin_id]].drop_duplicates()
    dest_stops = unique_segments[[d_lat, d_lon, dest_id]].drop_duplicates()

    print(f"   Unique origin stops: {len(origin_stops):,}")
    print(f"   Unique destination stops: {len(dest_stops):,}")

    # Create visualizations
    print(f"\n🎨 Creating segment node visualizations...")

    # Figure 1: Overview with all components
    fig, axes = plt.subplots(2, 2, figsize=(20, 18))
    axes = axes.flatten()

    # Plot 1: Segment midpoints only
    ax = axes[0]
    scatter = ax.scatter(unique_segments['_mid_lon'], unique_segments['_mid_lat'],
                        c=range(n_segments), cmap='viridis', s=50, alpha=0.7,
                        edgecolors='black', linewidth=0.5)
    ax.set_xlabel('Longitude', fontsize=12, fontweight='bold')
    ax.set_ylabel('Latitude', fontsize=12, fontweight='bold')
    ax.set_title(f'Segment Midpoints\n({n_segments:,} unique segments)',
                fontsize=14, fontweight='bold')
    ax.grid(True, alpha=0.3)
    ax.set_aspect('equal', adjustable='box')
    plt.colorbar(scatter, ax=ax, label='Segment Index')

    # Plot 2: Origin and Destination stops
    ax = axes[1]
    ax.scatter(origin_stops[o_lon], origin_stops[o_lat],
              s=120, c='green', marker='o', edgecolors='darkgreen',
              linewidth=2, alpha=0.8, label=f'Origin stops ({len(origin_stops)})', zorder=10)
    ax.scatter(dest_stops[d_lon], dest_stops[d_lat],
              s=120, c='red', marker='s', edgecolors='darkred',
              linewidth=2, alpha=0.8, label=f'Destination stops ({len(dest_stops)})', zorder=10)
    ax.set_xlabel('Longitude', fontsize=12, fontweight='bold')
    ax.set_ylabel('Latitude', fontsize=12, fontweight='bold')
    ax.set_title('Origin and Destination Stops', fontsize=14, fontweight='bold')
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=11, loc='best', framealpha=0.9)
    ax.set_aspect('equal', adjustable='box')

    # Plot 3: Complete segment network
    ax = axes[2]

    # Draw connections if requested (sample to avoid overcrowding)
    if show_connections:
        sample_size = min(500, n_segments)
        sample_segments = unique_segments.sample(n=sample_size, random_state=42)

        for _, seg in sample_segments.iterrows():
            # Draw line from origin to midpoint
            ax.plot([seg[o_lon], seg['_mid_lon']],
                   [seg[o_lat], seg['_mid_lat']],
                   'gray', alpha=0.2, linewidth=0.5, zorder=1)
            # Draw line from midpoint to destination
            ax.plot([seg['_mid_lon'], seg[d_lon]],
                   [seg['_mid_lat'], seg[d_lat]],
                   'gray', alpha=0.2, linewidth=0.5, zorder=1)

    # Plot stops
    ax.scatter(origin_stops[o_lon], origin_stops[o_lat],
              s=100, c='green', marker='o', edgecolors='darkgreen',
              linewidth=1.5, alpha=0.9, label='Origin stops', zorder=10)
    ax.scatter(dest_stops[d_lon], dest_stops[d_lat],
              s=100, c='red', marker='s', edgecolors='darkred',
              linewidth=1.5, alpha=0.9, label='Destination stops', zorder=10)
    ax.scatter(unique_segments['_mid_lon'], unique_segments['_mid_lat'],
              s=30, c='blue', marker='D', edgecolors='navy',
              linewidth=0.5, alpha=0.6, label='Segment midpoints', zorder=5)

    ax.set_xlabel('Longitude', fontsize=12, fontweight='bold')
    ax.set_ylabel('Latitude', fontsize=12, fontweight='bold')
    title = f'Complete Segment Network\n({n_segments:,} segments'
    if show_connections:
        title += f', showing {min(500, n_segments)} connections)'
    else:
        title += ')'
    ax.set_title(title, fontsize=14, fontweight='bold')
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=10, loc='best', framealpha=0.9)
    ax.set_aspect('equal', adjustable='box')

    # Plot 4: Segment density heatmap
    ax = axes[3]

    # Create 2D histogram of segment midpoints
    n_bins = 50
    heatmap, xedges, yedges = np.histogram2d(
        unique_segments['_mid_lon'], unique_segments['_mid_lat'],
        bins=n_bins
    )

    heatmap_log = np.log1p(heatmap)
    extent = [xedges[0], xedges[-1], yedges[0], yedges[-1]]
    im = ax.imshow(heatmap_log.T, extent=extent, origin='lower',
                   cmap='hot', aspect='auto', interpolation='bilinear')

    # Overlay stops
    ax.scatter(origin_stops[o_lon], origin_stops[o_lat],
              s=80, c='cyan', marker='o', edgecolors='white',
              linewidth=2, alpha=0.9, label='Origin stops', zorder=10)
    ax.scatter(dest_stops[d_lon], dest_stops[d_lat],
              s=80, c='lime', marker='s', edgecolors='white',
              linewidth=2, alpha=0.9, label='Destination stops', zorder=10)

    ax.set_xlabel('Longitude', fontsize=12, fontweight='bold')
    ax.set_ylabel('Latitude', fontsize=12, fontweight='bold')
    ax.set_title('Segment Density Heatmap\n(Brighter = More Segments)',
                fontsize=14, fontweight='bold')
    ax.legend(fontsize=10, loc='best', framealpha=0.9)
    ax.grid(True, alpha=0.3, color='white', linewidth=0.5)

    cbar = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label('Segment Density (log scale)', fontsize=11)

    plt.tight_layout()
    overview_path = os.path.join(output_dir, 'segment_nodes_overview.png')
    plt.savefig(overview_path, dpi=300, bbox_inches='tight')
    print(f"   ✓ Saved overview: {overview_path}")
    plt.close()

    # Figure 2: Detailed segment network map
    print(f"\n🎨 Creating detailed segment network map...")

    fig, ax = plt.subplots(1, 1, figsize=(20, 16))

    # Set professional map-like background
    ax.set_facecolor('#f0f0f0')  # Light gray background like a map
    fig.patch.set_facecolor('white')

    # Draw all connections with transparency
    if show_connections and n_segments <= 2000: # Only if not too many
        print(f"   Drawing {n_segments:,} segment connections...")
        for idx, seg in unique_segments.iterrows():
            # Origin to midpoint
            ax.plot([seg[o_lon], seg['_mid_lon']],
                   [seg[o_lat], seg['_mid_lat']],
                   color='#2c3e50', alpha=0.2, linewidth=1.2, zorder=2, solid_capstyle='round')
            # Midpoint to destination
            ax.plot([seg['_mid_lon'], seg[d_lon]],
                   [seg['_mid_lat'], seg[d_lat]],
                   color='#3498db', alpha=0.2, linewidth=1.2, zorder=2, solid_capstyle='round')
    elif show_connections:
        # Sample for large datasets
        sample_size = 2000
        sample_segments = unique_segments.sample(n=sample_size, random_state=42)
        print(f"   Drawing sample of {sample_size:,} segment connections...")
        for _, seg in sample_segments.iterrows():
            ax.plot([seg[o_lon], seg['_mid_lon']],
                   [seg[o_lat], seg['_mid_lat']],
                   color='#2c3e50', alpha=0.2, linewidth=1.2, zorder=2, solid_capstyle='round')
            ax.plot([seg['_mid_lon'], seg[d_lon]],
                   [seg['_mid_lat'], seg[d_lat]],
                   color='#3498db', alpha=0.2, linewidth=1.2, zorder=2, solid_capstyle='round')

    # Plot nodes with enhanced styling
    ax.scatter(unique_segments['_mid_lon'], unique_segments['_mid_lat'],
              s=50, c='#3498db', marker='D', edgecolors='#2c3e50', alpha=0.8,
              linewidth=0.8, label=f'Segment midpoints ({n_segments:,})', zorder=5)

    ax.scatter(origin_stops[o_lon], origin_stops[o_lat],
              s=250, c='#27ae60', marker='o', edgecolors='#145a32',
              linewidth=3, alpha=0.95, label=f'Origin stops ({len(origin_stops):,})', zorder=10)

    ax.scatter(dest_stops[d_lon], dest_stops[d_lat],
              s=250, c='#e74c3c', marker='s', edgecolors='#7b241c',
              linewidth=3, alpha=0.95, label=f'Destination stops ({len(dest_stops):,})', zorder=10)

    # Add professional grid with geographical styling
    ax.grid(True, alpha=0.4, linestyle='--', linewidth=0.8, color='#34495e', zorder=1)

    # Add minor grid for better geographical reference
    ax.minorticks_on()
    ax.grid(True, which='minor', alpha=0.15, linestyle=':', linewidth=0.5, color='#7f8c8d', zorder=1)

    # Enhanced axis labels with degree symbols
    ax.set_xlabel('Longitude (°E)', fontsize=14, fontweight='bold', color='#2c3e50')
    ax.set_ylabel('Latitude (°S)', fontsize=14, fontweight='bold', color='#2c3e50')

    # Professional title with subtitle
    ax.set_title('Transit Network Segment Map\n' +
                f'{n_segments:,} route segments connecting {len(origin_stops):,} origin stops to {len(dest_stops):,} destination stops',
                fontsize=16, fontweight='bold', pad=20, color='#2c3e50')

    # Enhanced legend moved OUTSIDE to the right
    # IMPORTANT: We must assign this to the variable 'legend'
    legend = ax.legend(fontsize=13,
                       loc='upper left',
                       bbox_to_anchor=(1.02, 1.0),
                       framealpha=0.97,
                       edgecolor='#2c3e50', fancybox=True, shadow=True,
                       title='Network Elements', title_fontsize=14,
                       borderaxespad=0)

    # Now this line will work because 'legend' is defined above
    legend.get_title().set_fontweight('bold')
    legend.get_frame().set_linewidth(2)
    legend.get_title().set_fontweight('bold')
    legend.get_frame().set_linewidth(2)

    # Set aspect ratio to equal for accurate geographical representation
    ax.set_aspect('equal', adjustable='box')

    # Add scale information as text annotation
    lat_range = unique_segments['_mid_lat'].max() - unique_segments['_mid_lat'].min()
    lon_range = unique_segments['_mid_lon'].max() - unique_segments['_mid_lon'].min()
    lat_km = lat_range * 111
    lon_km = lon_range * 111 * np.cos(np.radians(unique_segments['_mid_lat'].mean()))

    # Add coverage information box
    textstr = f'Network Coverage:\nN-S: {lat_km:.1f} km\nE-W: {lon_km:.1f} km'
    props = dict(boxstyle='round,pad=0.8', facecolor='white', edgecolor='#2c3e50',
                alpha=0.95, linewidth=2)
    ax.text(1.02, 0.0, textstr, transform=ax.transAxes, fontsize=11,
            verticalalignment='bottom', bbox=props, fontweight='bold', color='#2c3e50')

    plt.tight_layout()
    detailed_path = os.path.join(output_dir, 'segment_network_detailed.png')
    plt.savefig(detailed_path, dpi=300, bbox_inches='tight', facecolor='white')
    print(f"   ✓ Saved detailed map: {detailed_path}")
    plt.close()

    # Print detailed statistics
    print(f"\n📊 Detailed Segment Node Statistics:")
    print(f"="*70)

    print(f"\n🔷 Segment Midpoints:")
    print(f"   Count: {n_segments:,}")
    print(f"   Latitude range: [{unique_segments['_mid_lat'].min():.6f}, {unique_segments['_mid_lat'].max():.6f}]")
    print(f"   Longitude range: [{unique_segments['_mid_lon'].min():.6f}, {unique_segments['_mid_lon'].max():.6f}]")

    print(f"\n🟢 Origin Stops:")
    print(f"   Count: {len(origin_stops):,}")
    print(f"   Latitude range: [{origin_stops[o_lat].min():.6f}, {origin_stops[o_lat].max():.6f}]")
    print(f"   Longitude range: [{origin_stops[o_lon].min():.6f}, {origin_stops[o_lon].max():.6f}]")

    print(f"\n🔴 Destination Stops:")
    print(f"   Count: {len(dest_stops):,}")
    print(f"   Latitude range: [{dest_stops[d_lat].min():.6f}, {dest_stops[d_lat].max():.6f}]")
    print(f"   Longitude range: [{dest_stops[d_lon].min():.6f}, {dest_stops[d_lon].max():.6f}]")

    # Calculate some interesting metrics
    all_lats = pd.concat([
        origin_stops[o_lat],
        dest_stops[d_lat],
        unique_segments['_mid_lat']
    ])
    all_lons = pd.concat([
        origin_stops[o_lon],
        dest_stops[d_lon],
        unique_segments['_mid_lon']
    ])

    lat_km = (all_lats.max() - all_lats.min()) * 111
    lon_km = (all_lons.max() - all_lons.min()) * 111 * np.cos(np.radians(all_lats.mean()))

    print(f"\n🗺️  Network Coverage:")
    print(f"   N-S span: {lat_km:.2f} km")
    print(f"   E-W span: {lon_km:.2f} km")
    print(f"   Total area: {lat_km * lon_km:.2f} km²")

    # Average segments per stop
    segments_per_origin = df_segments.groupby(origin_id)['segment_id'].nunique()
    segments_per_dest = df_segments.groupby(dest_id)['segment_id'].nunique()

    print(f"\n📈 Connectivity Metrics:")
    print(f"   Avg segments per origin stop: {segments_per_origin.mean():.2f}")
    print(f"   Max segments from origin: {segments_per_origin.max()}")
    print(f"   Avg segments per destination: {segments_per_dest.mean():.2f}")
    print(f"   Max segments to destination: {segments_per_dest.max()}")

    print(f"\n✅ Segment node visualization complete!")
    print(f"\n📁 Output files:")
    print(f"   • {overview_path}")
    print(f"   • {detailed_path}")


def visualize_contextual_features(
    ctx_df,
    segment_list,
    output_dir='outputs/coordinate_visualizations',
    top_n=20
):
    """
    Visualize aggregated contextual features for segments.

    Args:
        ctx_df: DataFrame with contextual features (indexed by segment)
        segment_list: List of segment IDs
        output_dir: Directory to save visualizations
        top_n: Number of top segments to show in detailed plots
    """
    import seaborn as sns

    os.makedirs(output_dir, exist_ok=True)

    # Feature columns to visualize
    feature_cols = [
        'distance_km', 'avg_dwellTime_sec', 'avg_speed_kph',
        'mode_congestionLevel_code', 'is_peak_hour_ratio',
        'avg_temperature_2m', 'total_precipitation'
    ]

    # Optional features (if present)
    optional_cols = ['avg_arrivalDelay', 'avg_windspeed_10m', 'is_delayed_ratio']
    for col in optional_cols:
        if col in ctx_df.columns:
            feature_cols.append(col)

    # Filter to available features
    available_features = [col for col in feature_cols if col in ctx_df.columns]

    print(f"\n=== STEP 2 VALIDATION: Contextual Features ===")
    print(f"✓ Total segments: {len(segment_list)}")
    print(f"✓ Available features: {len(available_features)}")
    print(f"✓ Features: {', '.join(available_features)}")

    # 1. Feature Distribution Histograms
    fig, axes = plt.subplots(3, 3, figsize=(15, 12))
    axes = axes.flatten()

    for idx, feature in enumerate(available_features[:9]):
        ax = axes[idx]
        data = ctx_df[feature].dropna()

        ax.hist(data, bins=50, alpha=0.7, edgecolor='black')
        ax.set_title(f'{feature}\n(μ={data.mean():.2f}, σ={data.std():.2f})')
        ax.set_xlabel('Value')
        ax.set_ylabel('Frequency')
        ax.grid(True, alpha=0.3)

    # Hide unused subplots
    for idx in range(len(available_features), 9):
        axes[idx].axis('off')

    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'feature_distributions.png'), dpi=300, bbox_inches='tight')
    print(f"✓ Saved: feature_distributions.png")
    plt.close()

    # 2. Feature Correlation Heatmap
    fig, ax = plt.subplots(figsize=(10, 8))
    corr_matrix = ctx_df[available_features].corr()

    sns.heatmap(corr_matrix, annot=True, fmt='.2f', cmap='coolwarm',
                center=0, square=True, linewidths=1, ax=ax,
                cbar_kws={'label': 'Correlation Coefficient'})
    ax.set_title('Feature Correlation Matrix', fontsize=14, weight='bold')

    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'feature_correlations.png'), dpi=300, bbox_inches='tight')
    print(f"✓ Saved: feature_correlations.png")
    plt.close()

    # 3. Top Segments by Feature (Parallel Coordinates)
    fig, ax = plt.subplots(figsize=(14, 6))

    # Normalize features to [0, 1] for comparison
    normalized_df = ctx_df[available_features].copy()
    for col in available_features:
        min_val = normalized_df[col].min()
        max_val = normalized_df[col].max()
        if max_val > min_val:
            normalized_df[col] = (normalized_df[col] - min_val) / (max_val - min_val)

    # Plot top N segments
    for idx in range(min(top_n, len(segment_list))):
        seg = segment_list[idx]
        values = normalized_df.loc[seg, available_features].values
        ax.plot(range(len(available_features)), values, alpha=0.6, marker='o', markersize=4)

    ax.set_xticks(range(len(available_features)))
    ax.set_xticklabels(available_features, rotation=45, ha='right')
    ax.set_ylabel('Normalized Value [0, 1]')
    ax.set_title(f'Feature Profiles (Top {min(top_n, len(segment_list))} Segments)', fontsize=14, weight='bold')
    ax.grid(True, alpha=0.3)
    ax.set_ylim(-0.05, 1.05)

    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'feature_profiles.png'), dpi=300, bbox_inches='tight')
    print(f"✓ Saved: feature_profiles.png")
    plt.close()

    # 4. Feature Summary Statistics
    summary_stats = ctx_df[available_features].describe()

    fig, ax = plt.subplots(figsize=(12, 6))
    ax.axis('off')

    table = ax.table(cellText=summary_stats.round(2).values,
                     rowLabels=summary_stats.index,
                     colLabels=summary_stats.columns,
                     cellLoc='center',
                     loc='center')

    table.auto_set_font_size(False)
    table.set_fontsize(9)
    table.scale(1, 2)

    # Color header
    for i in range(len(available_features)):
        table[(0, i)].set_facecolor('#4CAF50')
        table[(0, i)].set_text_props(weight='bold', color='white')

    ax.set_title('Feature Summary Statistics', fontsize=14, weight='bold', pad=20)

    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'feature_summary.png'), dpi=300, bbox_inches='tight')
    print(f"✓ Saved: feature_summary.png")
    plt.close()

    # 5. Missing Values Check
    missing_counts = ctx_df[available_features].isna().sum()
    if missing_counts.sum() > 0:
        print(f"\n⚠️  Missing values detected:")
        for feat, count in missing_counts[missing_counts > 0].items():
            print(f"  - {feat}: {count} ({100*count/len(ctx_df):.1f}%)")
    else:
        print(f"\n✓ No missing values in contextual features")

    print(f"\n✓ All visualizations saved to: {output_dir}")


def visualize_spatial_adjacency(
    A: np.ndarray,
    segment_list: List[str],
    df_segments: pd.DataFrame,
    output_dir: str,
    top_n: int = 20
) -> None:
    """
    Visualize the spatial adjacency matrix A built from segment midpoint distances.
    Uses Haversine distance between segment midpoints with Gaussian kernel decay.

    Args:
        A: Spatial adjacency matrix (N x N)
        segment_list: List of segment IDs
        df_segments: DataFrame with segment coordinates (_mid_lat, _mid_lon)
        output_dir: Directory to save visualizations
        top_n: Number of top segments to show in detailed plots
    """
    import seaborn as sns

    os.makedirs(output_dir, exist_ok=True)

    N = len(segment_list)

    print(f"\n{'='*70}")
    print("SPATIAL ADJACENCY MATRIX VISUALIZATION")
    print(f"{'='*70}")
    print(f"Matrix shape: {A.shape}")
    print(f"Segments: {N:,}")

    # Get segment coordinates for reference
    seg_coords = df_segments.groupby('segment_id').agg(
        lat=('_mid_lat', 'median'),
        lon=('_mid_lon', 'median')
    ).reindex(segment_list)

    # =========================================================================
    # Figure 1: Adjacency Matrix Heatmap
    # =========================================================================
    fig, axes = plt.subplots(1, 3, figsize=(20, 6))

    # Full matrix heatmap
    ax = axes[0]
    im = ax.imshow(A, cmap='viridis', aspect='auto', interpolation='nearest')
    ax.set_title(f'Full Spatial Adjacency Matrix\n({N:,} × {N:,})',
                 fontsize=12, fontweight='bold')
    ax.set_xlabel('Segment Index')
    ax.set_ylabel('Segment Index')
    plt.colorbar(im, ax=ax, label='Edge Weight')

    # Top-left corner zoom
    ax = axes[1]
    zoom_size = min(100, N)
    im = ax.imshow(A[:zoom_size, :zoom_size], cmap='viridis',
                   aspect='auto', interpolation='nearest')
    ax.set_title(f'Adjacency Detail (Top {zoom_size}×{zoom_size})',
                 fontsize=12, fontweight='bold')
    ax.set_xlabel('Segment Index')
    ax.set_ylabel('Segment Index')
    plt.colorbar(im, ax=ax, label='Edge Weight')

    # Sparsity pattern
    ax = axes[2]
    sparse_mask = (A > 0).astype(int)
    im = ax.imshow(sparse_mask, cmap='binary', aspect='auto', interpolation='nearest')
    ax.set_title(f'Sparsity Pattern\n(White = Non-zero)',
                 fontsize=12, fontweight='bold')
    ax.set_xlabel('Segment Index')
    ax.set_ylabel('Segment Index')

    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'spatial_adjacency_heatmap.png'),
                dpi=300, bbox_inches='tight')
    print(f"✓ Saved: spatial_adjacency_heatmap.png")
    plt.close()

    # =========================================================================
    # Figure 2: Adjacency Statistics
    # =========================================================================
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    axes = axes.flatten()

    # Edge weight distribution
    ax = axes[0]
    weights = A[np.triu_indices(N, k=1)]
    non_zero_weights = weights[weights > 0]

    ax.hist(non_zero_weights, bins=50, alpha=0.7, edgecolor='black', color='steelblue')
    ax.set_xlabel('Edge Weight', fontsize=11, fontweight='bold')
    ax.set_ylabel('Frequency', fontsize=11, fontweight='bold')
    ax.set_title(f'Edge Weight Distribution\n({len(non_zero_weights):,} non-zero edges)',
                 fontsize=12, fontweight='bold')
    ax.axvline(non_zero_weights.mean(), color='red', linestyle='--',
               linewidth=2, label=f'Mean = {non_zero_weights.mean():.4f}')
    ax.axvline(np.median(non_zero_weights), color='orange', linestyle='--',
               linewidth=2, label=f'Median = {np.median(non_zero_weights):.4f}')
    ax.legend()
    ax.grid(True, alpha=0.3)

    # Degree distribution
    ax = axes[1]
    degrees = (A > 0).sum(axis=1) - 1  # Exclude self-loops

    ax.hist(degrees, bins=30, alpha=0.7, edgecolor='black', color='coral')
    ax.set_xlabel('Node Degree', fontsize=11, fontweight='bold')
    ax.set_ylabel('Frequency', fontsize=11, fontweight='bold')
    ax.set_title(f'Degree Distribution\nMean = {degrees.mean():.2f}, Max = {degrees.max()}',
                 fontsize=12, fontweight='bold')
    ax.grid(True, alpha=0.3)

    # Cumulative degree distribution
    ax = axes[2]
    sorted_degrees = np.sort(degrees)[::-1]

    ax.plot(sorted_degrees, linewidth=2, color='green')
    ax.set_xlabel('Segment Rank', fontsize=11, fontweight='bold')
    ax.set_ylabel('Degree', fontsize=11, fontweight='bold')
    ax.set_title('Cumulative Degree Distribution\n(Sorted High to Low)',
                 fontsize=12, fontweight='bold')
    ax.grid(True, alpha=0.3)

    # Weight vs Distance scatter (sample)
    ax = axes[3]

    # Sample pairs for visualization
    sample_size = min(5000, N * (N - 1) // 2)
    indices = np.random.choice(len(weights), size=sample_size, replace=False)
    sample_weights = weights[indices]

    # Compute corresponding distances
    i_idx, j_idx = np.triu_indices(N, k=1)
    sample_i = i_idx[indices]
    sample_j = j_idx[indices]

    lats_i = seg_coords.iloc[sample_i]['lat'].values
    lons_i = seg_coords.iloc[sample_i]['lon'].values
    lats_j = seg_coords.iloc[sample_j]['lat'].values
    lons_j = seg_coords.iloc[sample_j]['lon'].values

    sample_dists = _haversine_meters(lats_i, lons_i, lats_j, lons_j) / 1000.0

    ax.scatter(sample_dists, sample_weights, alpha=0.3, s=10, color='purple')
    ax.set_xlabel('Distance (km)', fontsize=11, fontweight='bold')
    ax.set_ylabel('Edge Weight', fontsize=11, fontweight='bold')
    ax.set_title(f'Weight vs Distance\n(Gaussian Kernel Decay, n={sample_size:,})',
                 fontsize=12, fontweight='bold')
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'spatial_adjacency_statistics.png'),
                dpi=300, bbox_inches='tight')
    print(f"✓ Saved: spatial_adjacency_statistics.png")
    plt.close()

    # =========================================================================
    # Figure 3: Geographic Network Visualization
    # =========================================================================
    fig, ax = plt.subplots(figsize=(16, 12))

    # Draw edges with transparency based on weight
    print(f"\n🎨 Drawing spatial network edges...")

    # Sample edges to avoid overcrowding
    edge_sample_size = min(2000, int((A > 0).sum() / 2))

    edge_list = []
    for i in range(N):
        for j in range(i+1, N):
            if A[i, j] > 0:
                edge_list.append((i, j, A[i, j]))

    if len(edge_list) > edge_sample_size:
        edge_list = sorted(edge_list, key=lambda x: x[2], reverse=True)[:edge_sample_size]

    print(f"   Drawing {len(edge_list):,} strongest edges...")

    for i, j, weight in edge_list:
        lat_i, lon_i = seg_coords.iloc[i]['lat'], seg_coords.iloc[i]['lon']
        lat_j, lon_j = seg_coords.iloc[j]['lat'], seg_coords.iloc[j]['lon']

        alpha = min(weight * 2, 0.6)  # Scale alpha by weight
        linewidth = 0.5 + weight * 2

        ax.plot([lon_i, lon_j], [lat_i, lat_j],
                'gray', alpha=alpha, linewidth=linewidth, zorder=1)

    # Draw nodes colored by degree
    degrees_vis = (A > 0).sum(axis=1) - 1  # corrected: use A instead of undefined final
    scatter = ax.scatter(seg_coords['lon'], seg_coords['lat'],
                        c=degrees_vis, cmap='hot', s=50,
                        edgecolors='black', linewidth=0.5,
                        alpha=0.8, zorder=10)

    ax.set_xlabel('Longitude', fontsize=12, fontweight='bold')
    ax.set_ylabel('Latitude', fontsize=12, fontweight='bold')
    ax.set_title(f'MAFM Geographic Network\n{sample:,} strongest edges', fontweight='bold')
    ax.grid(True, alpha=0.3)
    cbar = plt.colorbar(scatter, ax=ax, label='Node Degree', fraction=0.046, pad=0.04)

    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'mafm_geographic_network.png'), dpi=300, bbox_inches='tight')
    print('✓ Saved: mafm_geographic_network.png')
    plt.close()

    # Top segments (final degree)
    degs = degrees_vis  # define degs explicitly
    top_idx = np.argsort(degs)[-top_n:][::-1]
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    axes = axes.flatten()
    ax = axes[0]
    ax.scatter(seg_coords['lon'], seg_coords['lat'], s=25, c='lightgray', alpha=0.5)
    top_coords = seg_coords.iloc[top_idx]
    sc2 = ax.scatter(top_coords['lon'], top_coords['lat'], c=degs[top_idx], cmap='Reds', s=180, edgecolors='black', linewidth=2, alpha=0.9)
    for i in top_idx[:5]:
        lat, lon = seg_coords.iloc[i]['lat'], seg_coords.iloc[i]['lon']
        seg_id = segment_list[i]
        ax.annotate(f'{seg_id}\n(d={degs[i]})', xy=(lon, lat), xytext=(5, 5), textcoords='offset points', fontsize=8, fontweight='bold', bbox=dict(boxstyle='round,pad=0.3', facecolor='yellow', alpha=0.7))
    ax.set_title('Top Segments by Degree', fontweight='bold'); ax.set_xlabel('Longitude'); ax.set_ylabel('Latitude'); ax.grid(alpha=0.3); ax.set_aspect('equal','box')
    plt.colorbar(sc2, ax=ax, label='Degree')

    ax = axes[1]
    top_final = final[np.ix_(top_idx, top_idx)]
    im = ax.imshow(top_final, cmap='plasma', aspect='auto', interpolation='nearest')
    ax.set_title('Final Adjacency (Top Segments)', fontweight='bold'); ax.set_xlabel('Idx'); ax.set_ylabel('Idx')
    plt.colorbar(im, ax=ax, label='Weight')

    ax = axes[2]
    x = np.arange(len(top_idx))
    colors = plt.cm.Reds(np.linspace(0.4, 0.9, len(top_idx)))
    ax.barh(x, degs[top_idx], color=colors, edgecolor='black')
    ax.set_yticks(x); ax.set_yticklabels([segment_list[i] for i in top_idx], fontsize=9)
    ax.set_xlabel('Degree'); ax.set_title('Top Segment Degree', fontweight='bold'); ax.grid(alpha=0.3, axis='x'); ax.invert_yaxis()

    ax = axes[3]
    contrib = np.zeros((len(top_idx), len(aspect_names)))
    for a, name in enumerate(aspect_names):
        S = aspect_matrices[name]
        for t, idx in enumerate(top_idx):
            contrib[t, a] = (S[idx, :] > 0.1).sum() * alpha_weights[a]
    im = ax.imshow(contrib.T, cmap='YlOrRd', aspect='auto')
    ax.set_xticks(range(len(top_idx)))
    ax.set_xticklabels([segment_list[i][:10] for i in top_idx], rotation=45, ha='right', fontsize=8)
    ax.set_yticks(range(len(aspect_names)))
    ax.set_yticklabels(aspect_names, fontsize=9)
    ax.set_title('Weighted Aspect Contribution', fontweight='bold')
    plt.colorbar(im, ax=ax, label='Contribution Score')

    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'mafm_top_segments.png'), dpi=300, bbox_inches='tight')
    print('✓ Saved: mafm_top_segments.png')
    plt.close()

    # Summary
    nz_final = final[np.triu_indices(N, 1)]
    nz_final = nz_final[nz_final > 0]
    print('\n\ud83d\udcca MULTI-ASPECT FUSION SUMMARY')
    for i, name in enumerate(aspect_names):
        S = aspect_matrices[name]
        dens = (S > 0.1).sum()/(N*N)*100
        print(f'  {name}: \u03b1={alpha_weights[i]:.4f} mean={S.mean():.4f} dens(>0.1)={dens:.2f}%')
    print(f'  Final matrix: non-zero={(final>0).sum():,} density={(final>0).sum()/(N*N)*100:.2f}% mean_edge={nz_final.mean() if len(nz_final) else 0:.6f}')
    print('\u2705 Multi-aspect fusion visualization complete!')


# ===== Functional Adjacency Visualization and Multi-Aspect Fusion (Restored) =====

def visualize_functional_adjacency(B: np.ndarray,
                                   segment_list: List[str],
                                   ctx_df: pd.DataFrame,
                                   feature_names: List[str],
                                   output_dir: str,
                                   prefix: str = "functional",
                                   category_map: Optional[Dict[str, List[str]]] = None) -> None:
    """Visualize functional adjacency matrix B plus basic statistics and top connections.
    Args mirror earlier pipeline usage.
    """
    os.makedirs(output_dir, exist_ok=True)
    N = B.shape[0]
    print(f"\n{'='*70}\nFUNCTIONAL ADJACENCY VISUALIZATION\n{'='*70}")
    print(f"Matrix shape: {B.shape}; segments: {N}")

    # Heatmap
    fig, ax = plt.subplots(figsize=(10, 8))
    im = ax.imshow(B, cmap='viridis', aspect='auto', vmin=0, vmax=1)
    ax.set_title(f'Functional Adjacency ({N} segments)', fontweight='bold')
    ax.set_xlabel('Idx'); ax.set_ylabel('Idx')
    plt.colorbar(im, ax=ax, label='Similarity Weight')
    plt.tight_layout()
    hp = os.path.join(output_dir, f'{prefix}_adjacency_heatmap.png')
    plt.savefig(hp, dpi=300, bbox_inches='tight'); plt.close(); print(f"✓ Saved: {hp}")

    # Weight stats
    B_no_diag = B.copy(); np.fill_diagonal(B_no_diag, np.nan)
    flat = B_no_diag.flatten(); nz = flat[flat>0]; nz = nz[~np.isnan(nz)]
    fig, axes = plt.subplots(1, 2, figsize=(12,5))
    if len(nz):
        axes[0].hist(nz, bins=40, color='steelblue', edgecolor='black', alpha=0.75)
        axes[0].axvline(nz.mean(), color='red', linestyle='--', label=f'Mean {nz.mean():.3f}')
        axes[0].legend(); axes[0].set_title('Non-zero Weight Distribution', fontweight='bold')
    sparsity = (np.isnan(B_no_diag) | (B_no_diag==0)).sum()/(N*(N-1))
    axes[1].bar(['Non-zero','Zero'], [(1-sparsity)*100, sparsity*100], color=['green','lightgray'], edgecolor='black')
    axes[1].set_title(f'Sparsity {sparsity*100:.2f}%', fontweight='bold'); axes[1].set_ylabel('Percent')
    for i,v in enumerate([(1-sparsity)*100, sparsity*100]):
        axes[1].text(i, v+2, f'{v:.1f}%', ha='center', fontweight='bold')
    for ax in axes: ax.grid(alpha=0.3)
    plt.tight_layout()
    sp = os.path.join(output_dir, f'{prefix}_weight_analysis.png')
    plt.savefig(sp, dpi=300, bbox_inches='tight'); plt.close(); print(f"✓ Saved: {sp}")

    # Top connections
    triu = np.triu_indices(N, k=1); vals = B[triu]; top_k = min(20, len(vals))
    if top_k > 0:
        order = np.argsort(vals)[-top_k:][::-1]
        fig, ax = plt.subplots(figsize=(10,6))
        labels=[]; weights=[]
        for rank, idx in enumerate(order,1):
            i,j = triu[0][idx], triu[1][idx]
            labels.append(f"{segment_list[i][:12]} ↔ {segment_list[j][:12]}")
            weights.append(B[i,j])
        colors = plt.cm.RdYlGn(np.array(weights)/max(weights))
        bars = ax.barh(range(len(labels)), weights, color=colors, edgecolor='black')
        ax.set_yticks(range(len(labels))); ax.set_yticklabels(labels)
        ax.set_xlabel('Similarity'); ax.set_title('Top Functional Connections', fontweight='bold')
        ax.invert_yaxis(); ax.grid(alpha=0.3, axis='x')
        for y,w in enumerate(weights): ax.text(w+0.01, y, f'{w:.3f}', va='center', fontsize=8, fontweight='bold')
        plt.tight_layout()
        tp = os.path.join(output_dir, f'{prefix}_top_connections.png')
        plt.savefig(tp, dpi=300, bbox_inches='tight'); plt.close(); print(f"✓ Saved: {tp}")

    # Feature importance simple proxy (correlation of abs diff vs similarity)
    if ctx_df is not None and not ctx_df.empty and feature_names:
        ctx_mat = ctx_df.reindex(segment_list)[feature_names].values
        importance={}
        for f_idx,fname in enumerate(feature_names):
            v = ctx_mat[:,f_idx]; diff = np.abs(v[:,None]-v[None,:]); diff_flat=diff[triu]; sim_flat=B[triu]
            mask = np.isfinite(diff_flat) & np.isfinite(sim_flat)
            if mask.sum()>10 and diff_flat[mask].std()>1e-10 and sim_flat[mask].std()>1e-10:
                corr = np.corrcoef(diff_flat[mask], sim_flat[mask])[0,1]
                if np.isfinite(corr): importance[fname] = -corr
        if importance:
            sorted_items = sorted(importance.items(), key=lambda x: abs(x[1]), reverse=True)[:30]
            names, scores = zip(*sorted_items)
            def categorize(n:str)->str:
                low=n.lower()
                if category_map:
                    for cat,keys in category_map.items():
                        for k in keys:
                            if k.lower() in low: return cat
                    return 'Other Features' if 'Other Features' in category_map else 'Other'
                if any(k in low for k in ['temperature','precip','wind','humidity','weather']): return 'Weather'
                if any(k in low for k in ['hour','day','peak','time','timestamp']): return 'Time'
                if any(k in low for k in ['delay','speed','congestion','dwell','is_delayed']): return 'Traffic'
                if any(k in low for k in ['distance','segment','lat','lon']): return 'Spatial'
                return 'Other'
            cats=[categorize(n) for n in names]; unique=sorted(set(cats)); cmap=plt.get_cmap('tab10'); colmap={c:i for i,c in enumerate(unique)}
            fig, ax = plt.subplots(figsize=(10,6))
            colors=[colmap[c] for c in cats]
            ax.barh(range(len(names)), scores, color=colors, edgecolor='black'); ax.invert_yaxis()
            ax.set_yticks(range(len(names))); ax.set_yticklabels(names)
            ax.set_xlabel('Feature Influence (−corr diff vs sim)'); ax.set_title('Feature Importance (Functional)', fontweight='bold')
            ax.grid(alpha=0.3, axis='x')
            handles=[plt.Rectangle((0,0),1,1,color=colmap[c]) for c in unique]
            ax.legend(handles, unique, title='Categories', fontsize=8)
            for i,s in enumerate(scores): ax.text(s+(0.01 if s>0 else -0.01), i, f'{s:.3f}', va='center', ha='left' if s>0 else 'right', fontsize=8)
            plt.tight_layout(); ip=os.path.join(output_dir,f'{prefix}_feature_importance.png'); plt.savefig(ip,dpi=300,bbox_inches='tight'); plt.close(); print(f"✓ Saved: {ip}")
    print(f"\n✅ Functional adjacency visualization complete (output: {output_dir})\n")


def build_multi_aspect_fusion_matrix(
    aspect_features: List[np.ndarray],
    aspect_names: List[str],
    sigma_values: Optional[List[float]] = None,
    affinity_method: str = 'rbf',
    norm_method: str = 'softmax',
    fusion_method: str = 'scalar',
    pool_method: str = 'mean',
    lambda_gate: float = 0.5,
    epsilon: float = 0.05
) -> Tuple[np.ndarray, Dict[str, np.ndarray], List[float]]:
    """Build multi-aspect fusion matrix (restored).
    Returns final matrix, dict of aspect/fused/gated/final matrices, alpha weights.
    """
    if not aspect_features: raise ValueError('aspect_features empty')
    N = aspect_features[0].shape[0]
    if any(f.shape[0]!=N for f in aspect_features): raise ValueError('All aspect feature arrays must have same N')
    if sigma_values and len(sigma_values)!=len(aspect_features): raise ValueError('sigma_values length mismatch')
    normed={}
    for idx,(name,X) in enumerate(zip(aspect_names, aspect_features)):
        X=np.asarray(X,dtype=float); mu=np.nanmean(X,axis=0,keepdims=True); sd=np.nanstd(X,axis=0,keepdims=True)+1e-8; Xn=(X-mu)/sd
        if affinity_method=='cosine':
            norms=np.linalg.norm(Xn,axis=1,keepdims=True)+1e-8; Xu=Xn/norms; S=Xu@Xu.T; S=np.clip(S,-1,1); S=(S+1)/2
        else:
            diff=Xn[:,None,:]-Xn[None,:,:]; dist=np.linalg.norm(diff,axis=2)
            if not sigma_values or sigma_values[idx] is None:
                tri=dist[np.triu_indices(N,1)]; tri=tri[np.isfinite(tri)]; sigma=float(tri.mean()) if tri.size else 1.0
                if not np.isfinite(sigma) or sigma<=1e-6: sigma=1.0
            else: sigma=float(sigma_values[idx])
            S=np.exp(-(dist**2)/(sigma**2))
        np.fill_diagonal(S,1.0)
        if norm_method=='softmax':
            e=np.exp(S); row=e/(e.sum(axis=1,keepdims=True)+1e-8); Sn=(row+row.T)/2
        else:
            deg=S.sum(axis=1)+1e-8; D=np.diag(1/np.sqrt(deg)); Sn=D@S@D
        np.fill_diagonal(Sn,1.0); normed[name]=Sn.astype(np.float32)
    if fusion_method=='scalar':
        mask=~np.eye(N,dtype=bool); stats=[]
        for name in aspect_names:
            vals=normed[name][mask]; stats.append(np.median(vals) if pool_method=='median' else vals.mean())
        stats=np.array(stats); alpha=np.exp(stats)/(np.exp(stats).sum()+1e-8)
        fused=sum(alpha[i]*normed[aspect_names[i]] for i in range(len(aspect_names)))
    else:
        stack=np.stack([normed[n] for n in aspect_names],axis=0); estack=np.exp(stack); w=estack/(estack.sum(axis=0,keepdims=True)+1e-8); fused=(w*stack).sum(axis=0); mask=~np.eye(N,dtype=bool); alpha=[w[a][mask].mean() for a in range(len(aspect_names))]; alpha=np.array(alpha)
    mean_aspect=sum(normed[n] for n in aspect_names)/len(aspect_names)
    gated=lambda_gate*fused+(1-lambda_gate)*mean_aspect
    final=gated.copy(); final[final<epsilon]=0.0; np.fill_diagonal(final,1.0)
    deg=final.sum(axis=1)+1e-8; D=np.diag(1/np.sqrt(deg)); final=D@final@D; np.fill_diagonal(final,1.0)
    mats={n:normed[n] for n in aspect_names}; mats['fused']=fused.astype(np.float32); mats['gated']=gated.astype(np.float32); mats['final']=final.astype(np.float32)
    return final.astype(np.float32), mats, alpha.tolist()


def visualize_multi_aspect_fusion(aspect_matrices: Dict[str,np.ndarray],
                                   aspect_names: List[str],
                                   alpha_weights: List[float],
                                   segment_list: List[str],
                                   df_segments: pd.DataFrame,
                                   output_dir: str,
                                   top_n: int = 20) -> None:
    """Visualize per-aspect matrices, fusion pipeline, weights, and top segment analysis."""
    os.makedirs(output_dir, exist_ok=True)
    N=len(segment_list); final=aspect_matrices['final']; fused=aspect_matrices['fused']; gated=aspect_matrices['gated']
    # Aspect heatmaps
    fig, axes = plt.subplots(1, len(aspect_names), figsize=(5*len(aspect_names),4))
    if len(aspect_names)==1: axes=[axes]
    for ax,name in zip(axes, aspect_names):
        M=aspect_matrices[name]; im=ax.imshow(M,cmap='viridis',vmin=0,vmax=1,aspect='auto'); ax.set_title(f'Aspect: {name}',fontweight='bold'); ax.set_xlabel('Idx'); ax.set_ylabel('Idx'); plt.colorbar(im,ax=ax,fraction=0.046,pad=0.04)
    plt.tight_layout(); p=os.path.join(output_dir,'mafm_aspect_matrices.png'); plt.savefig(p,dpi=300,bbox_inches='tight'); plt.close(); print('✓ Saved: mafm_aspect_matrices.png')
    # Fusion pipeline
    fig, axes = plt.subplots(1,3,figsize=(15,4))
    for ax,M,title in [(axes[0],fused,'Fused'),(axes[1],gated,'Gated'),(axes[2],final,'Final')]:
        im=ax.imshow(M,cmap='plasma',vmin=0,vmax=1,aspect='auto'); ax.set_title(title,fontweight='bold'); ax.set_xlabel('Idx'); ax.set_ylabel('Idx'); plt.colorbar(im,ax=ax,fraction=0.046,pad=0.04)
    plt.tight_layout(); p=os.path.join(output_dir,'mafm_fusion_pipeline.png'); plt.savefig(p,dpi=300,bbox_inches='tight'); plt.close(); print('✓ Saved: mafm_fusion_pipeline.png')
    # Weights
    fig, ax = plt.subplots(figsize=(6,4)); ax.bar(range(len(alpha_weights)), alpha_weights, color=plt.cm.Set3(np.linspace(0,1,len(alpha_weights))), edgecolor='black')
    ax.set_xticks(range(len(alpha_weights))); ax.set_xticklabels(aspect_names); ax.set_ylabel('α'); ax.set_title('Aspect Weights', fontweight='bold');
    for i,w in enumerate(alpha_weights): ax.text(i,w+0.01,f'{w:.3f}',ha='center',fontsize=9,fontweight='bold')
    ax.set_ylim(0,max(1.05,max(alpha_weights)+0.05)); ax.grid(alpha=0.3,axis='y'); plt.tight_layout(); p=os.path.join(output_dir,'mafm_aspect_weights.png'); plt.savefig(p,dpi=300,bbox_inches='tight'); plt.close(); print('✓ Saved: mafm_aspect_weights.png')
    # Geographic network final
    seg_coords = df_segments.groupby('segment_id').agg(lat=('_mid_lat','median'), lon=('_mid_lon','median')).reindex(segment_list)
    fig, ax = plt.subplots(figsize=(10,8)); edges=[(i,j,final[i,j]) for i in range(N) for j in range(i+1,N) if final[i,j]>0]; sample=min(1500,len(edges)); edges=sorted(edges,key=lambda x:x[2],reverse=True)[:sample]
    for i,j,w in edges:
        li,lo=seg_coords.iloc[i]['lat'], seg_coords.iloc[i]['lon']; lj,lo2=seg_coords.iloc[j]['lat'], seg_coords.iloc[j]['lon']; ax.plot([lo,lo2],[li,lj],'gray',alpha=min(w*2,0.5),linewidth=0.4+w*1.5)
    degs=(final>0).sum(axis=1)-1; sc=ax.scatter(seg_coords['lon'], seg_coords['lat'], c=degs, cmap='hot', s=50, edgecolors='black', linewidth=0.5)
    plt.colorbar(sc, ax=ax, label='Degree'); ax.set_title(f'MAFM Geographic Network ({sample} edges)', fontweight='bold'); ax.set_xlabel('Lon'); ax.set_ylabel('Lat'); ax.grid(alpha=0.3); ax.set_aspect('equal','box'); plt.tight_layout(); p=os.path.join(output_dir,'mafm_geographic_network.png'); plt.savefig(p,dpi=300,bbox_inches='tight'); plt.close(); print('✓ Saved: mafm_geographic_network.png')
    # Top segment degree analysis
    top_idx=np.argsort(degs)[-top_n:][::-1]; fig, axes=plt.subplots(2,2,figsize=(14,10)); axes=axes.flatten(); ax=axes[0]; ax.scatter(seg_coords['lon'], seg_coords['lat'],s=20,c='lightgray'); top_coords=seg_coords.iloc[top_idx]; sc2=ax.scatter(top_coords['lon'], top_coords['lat'], c=degs[top_idx], cmap='Reds', s=160, edgecolors='black', linewidth=1.5)
    for i in top_idx[:5]: lat,lon=seg_coords.iloc[i]['lat'],seg_coords.iloc[i]['lon']; ax.annotate(f'{segment_list[i]}\n(d={degs[i]})', xy=(lon,lat), xytext=(5,5), textcoords='offset points', fontsize=7, fontweight='bold', bbox=dict(boxstyle='round,pad=0.3', facecolor='yellow', alpha=0.7))
    ax.set_title('Top Segments by Degree'); ax.set_xlabel('Lon'); ax.set_ylabel('Lat'); ax.grid(alpha=0.3); ax.set_aspect('equal','box'); plt.colorbar(sc2, ax=ax, label='Degree')
    ax=axes[1]; top_final=final[np.ix_(top_idx,top_idx)]; im=ax.imshow(top_final,cmap='plasma',aspect='auto'); ax.set_title('Final (Top Segments)'); ax.set_xlabel('Idx'); ax.set_ylabel('Idx'); plt.colorbar(im,ax=ax,label='Weight')
    ax=axes[2]; x=np.arange(len(top_idx)); colors=plt.cm.Reds(np.linspace(0.4,0.9,len(top_idx))); ax.barh(x,degs[top_idx],color=colors,edgecolor='black'); ax.set_yticks(x); ax.set_yticklabels([segment_list[i] for i in top_idx]); ax.set_xlabel('Degree'); ax.set_title('Top Segment Degree'); ax.grid(alpha=0.3,axis='x'); ax.invert_yaxis()
    ax=axes[3]; contrib=np.zeros((len(top_idx),len(aspect_names)));
    for a,name in enumerate(aspect_names): S=aspect_matrices[name];
    for t,idx in enumerate(top_idx): contrib[t,a]=(S[idx,:]>0.1).sum()*(alpha_weights[a] if a < len(alpha_weights) else 1.0)
    im=ax.imshow(contrib.T,cmap='YlOrRd',aspect='auto'); ax.set_xticks(range(len(top_idx))); ax.set_xticklabels([segment_list[i][:10] for i in top_idx],rotation=45,ha='right'); ax.set_yticks(range(len(aspect_names))); ax.set_yticklabels(aspect_names); ax.set_title('Weighted Aspect Contribution'); plt.colorbar(im,ax=ax,label='Score'); plt.tight_layout(); p=os.path.join(output_dir,'mafm_top_segments.png'); plt.savefig(p,dpi=300,bbox_inches='tight'); plt.close(); print('✓ Saved: mafm_top_segments.png')
    # Summary
    nz=final[np.triu_indices(N,1)]; nz=nz[nz>0]; print('\n📊 MULTI-ASPECT SUMMARY:');
    for i,name in enumerate(aspect_names): dens=(aspect_matrices[name]>0.1).sum()/(N*N)*100; print(f'  {name}: α={alpha_weights[i]:.4f} mean={aspect_matrices[name].mean():.4f} dens>0.1={dens:.2f}%')
    print(f'  Final: nnz={(final>0).sum()} density={(final>0).sum()/(N*N)*100:.2f}% mean_edge={(nz.mean() if len(nz) else 0):.4f}')
    print('✅ Multi-aspect fusion visualization complete.')

# --- NEW: Spatial vs Functional / Fused Shortcut Visualization ---

def visualize_multi_view_shortcuts(
    spatial_A: np.ndarray,
    functional_B: np.ndarray,
    fused_M: Optional[np.ndarray],
    segment_list: List[str],
    df_segments: pd.DataFrame,
    output_dir: str,
    top_k: int = 50,
    min_geo_distance_km: float = 2.0,
    spatial_epsilon: float = 0.05,
    functional_epsilon: float = 0.1,
    use_fused_for_color: bool = True,
    curvature_rad: float = 0.25,
    annotate_top: int = 3
) -> None:
    """Overlay physical spatial graph (gray) with top-k long-range functional 'shortcut' arcs.

    A standard spatial graph only connects geographic neighbors. Functional similarity can
    introduce non-local influences (teleportation tunnels). This plot makes that contrast explicit.

    Args:
        spatial_A: Spatial adjacency matrix (N x N) after normalization.
        functional_B: Functional/contextual adjacency matrix (N x N).
        fused_M: Optional fused multi-aspect matrix (N x N). If provided and use_fused_for_color=True,
                 arc color intensity derives from fused weights; otherwise from functional_B.
        segment_list: Ordered list of segment IDs.
        df_segments: DataFrame containing '_mid_lat' and '_mid_lon' per segment_id.
        output_dir: Directory for saving figure.
        top_k: Number of shortcut arcs to draw (after filtering).
        min_geo_distance_km: Minimum geographic distance (km) to consider an edge a shortcut.
        spatial_epsilon: Maximum spatial weight allowed for a shortcut (i.e., weak/absent physical link).
        functional_epsilon: Minimum functional (or fused) weight to consider.
        use_fused_for_color: If True and fused_M provided, color arcs by fused weight else functional.
        curvature_rad: Base curvature radius for arc3 connectionstyle; scaled per edge.
        annotate_top: Number of highest-weight arcs to annotate with explanatory text.
    """
    os.makedirs(output_dir, exist_ok=True)
    N = len(segment_list)
    if spatial_A.shape != (N, N) or functional_B.shape != (N, N):
        print('\u26a0\ufe0f Shape mismatch for adjacency matrices; skipping shortcut visualization.')
        return
    if '_mid_lat' not in df_segments.columns or '_mid_lon' not in df_segments.columns:
        print('\u26a0\ufe0f Missing midpoint coordinates in df_segments; skipping.')
        return

    seg_coords = df_segments.groupby('segment_id').agg(lat=('_mid_lat', 'median'), lon=('_mid_lon', 'median')).reindex(segment_list)
    lats = seg_coords['lat'].values
    lons = seg_coords['lon'].values

    # Compute geographic distances (km)
    # Reuse haversine via vectorized difference; fall back if helper unavailable.
    try:
        from math import radians, sin, cos, atan2, sqrt
        R = 6371.0
        lat_rad = np.radians(lats)
        lon_rad = np.radians(lons)
        d_lat = lat_rad[:, None] - lat_rad[None, :]
        d_lon = lon_rad[:, None] - lon_rad[None, :]
        a = np.sin(d_lat/2)**2 + np.cos(lat_rad)[:, None]*np.cos(lat_rad)[None, :]*np.sin(d_lon/2)**2
        c = 2*np.arctan2(np.sqrt(a), np.sqrt(1 - a) + 1e-12)
        dist_km = R * c
    except Exception:
        dist_km = np.zeros((N, N))

    # Candidate shortcut edges: far geographically & weak spatial connection & strong functional.
    mask_far = dist_km >= min_geo_distance_km
    mask_weak_spatial = spatial_A <= spatial_epsilon
    weight_source = fused_M if (use_fused_for_color and fused_M is not None and fused_M.shape == (N, N)) else functional_B
    mask_strong_functional = weight_source >= functional_epsilon
    candidate_mask = mask_far & mask_weak_spatial & mask_strong_functional & (~np.eye(N, dtype=bool))

    cand_indices = np.argwhere(candidate_mask)
    if cand_indices.size == 0:
        print(f'\n\u26a0\ufe0f No shortcut edges found under criteria (min_geo_distance_km={min_geo_distance_km}, spatial_epsilon={spatial_epsilon}, functional_epsilon={functional_epsilon}).')
        return

    # Rank candidates by functional (primary) then fused (secondary) weight.
    func_weights = functional_B[candidate_mask]
    fused_weights = weight_source[candidate_mask]
    order = np.lexsort((-fused_weights, -func_weights))  # sort descending both
    ranked_pairs = cand_indices[order][:top_k]

    # Normalize color weights
    color_weights = weight_source[ranked_pairs[:, 0], ranked_pairs[:, 1]]
    if color_weights.max() > 0:
        norm_colors = (color_weights - color_weights.min()) / (color_weights.max() - color_weights.min() + 1e-8)
    else:
        norm_colors = np.zeros_like(color_weights)

    # Prepare figure
    fig, ax = plt.subplots(figsize=(15, 11))

    # Base spatial network (gray straight segments for spatial edges above threshold)
    spatial_edges = np.argwhere((spatial_A > spatial_epsilon) & (~np.eye(N, dtype=bool)))
    # To avoid double plotting, only draw i<j
    for i, j in spatial_edges:
        if i >= j:
            continue
        ax.plot([lons[i], lons[j]], [lats[i], lats[j]], color='gray', linewidth=0.6, alpha=0.35, solid_capstyle='round')

    # Draw shortcut arcs
    cmap = plt.get_cmap('autumn_r')  # bright gold/red spectrum
    for idx, (i, j) in enumerate(ranked_pairs):
        w_func = functional_B[i, j]
        w_col = norm_colors[idx]
        color = cmap(w_col)
        # Arc curvature sign alternate for readability
        rad = curvature_rad * (1 if idx % 2 == 0 else -1)
        # Weight-based linewidth
        lw = 1.0 + 2.5 * (w_func / (func_weights.max() + 1e-8))
        arrow = FancyArrowPatch(
            (lons[i], lats[i]), (lons[j], lats[j]),
            connectionstyle=f'arc3,rad={rad}',
            arrowstyle='-|>',
            mutation_scale=10 + 10 * norm_colors[idx],
            linewidth=lw,
            color=color,
            alpha=0.85
        )
        ax.add_patch(arrow)

    # Scatter nodes
    ax.scatter(lons, lats, s=40, c='lightgray', edgecolors='black', linewidth=0.5, zorder=3)

    # Annotate top few arcs
    for ann_rank, (i, j) in enumerate(ranked_pairs[:annotate_top]):
        mid_lon = (lons[i] + lons[j]) / 2
        mid_lat = (lats[i] + lats[j]) / 2
        dist = dist_km[i, j]
        w_f = functional_B[i, j]
        explanation = (f"Shortcut #{ann_rank+1}\n"
                       f"{segment_list[i][:12]} → {segment_list[j][:12]}\n"
                       f"Geo Dist: {dist:.1f} km\nFunc w: {w_f:.3f}")
        ax.annotate(explanation,
                    xy=(mid_lon, mid_lat), xytext=(12, 12), textcoords='offset points',
                    fontsize=8, fontweight='bold', color='black',
                    bbox=dict(boxstyle='round,pad=0.3', facecolor='yellow', alpha=0.75))

    ax.set_title(
        f"Physical Track vs Functional Shortcuts\n"
        f"Gray = Physical (Spatial) | Arcs = Learned Non-local Similarity (Top {len(ranked_pairs)} of {cand_indices.shape[0]})",
        fontsize=14, fontweight='bold'
    )
    ax.set_xlabel('Longitude'); ax.set_ylabel('Latitude')
    ax.grid(alpha=0.3); ax.set_aspect('equal', 'box')

    # Legend proxies
    import matplotlib.lines as mlines
    phys_line = mlines.Line2D([], [], color='gray', linewidth=1.5, label='Physical Track (Spatial)')
    func_line = mlines.Line2D([], [], color=cmap(0.2), linewidth=2.5, label='Functional Shortcut (Arc)')
    ax.legend(handles=[phys_line, func_line], loc='upper right')

    # Colorbar for shortcut intensity
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(vmin=color_weights.min(), vmax=color_weights.max()))
    sm.set_array([])
    cbar = plt.colorbar(sm, ax=ax, fraction=0.035, pad=0.02)
    cbar.set_label('Shortcut Edge Weight (Functional/Fused)', fontsize=10)

    save_path = os.path.join(output_dir, 'fused_shortcuts_map.png')
    plt.tight_layout()
    plt.savefig(save_path, dpi=320, bbox_inches='tight')
    plt.close()

    # Summary printout
    avg_geo = dist_km[ranked_pairs[:,0], ranked_pairs[:,1]].mean()
    avg_func = functional_B[ranked_pairs[:,0], ranked_pairs[:,1]].mean()
    print(f"\n\u2705 Saved fused shortcut visualization: {save_path}")
    print(f"   Candidates considered: {cand_indices.shape[0]}")
    print(f"   Plotted top_k: {len(ranked_pairs)}")
    print(f"   Avg geographic distance (km): {avg_geo:.2f}")
    print(f"   Avg functional weight: {avg_func:.4f}")
    if fused_M is not None:
        avg_fused = fused_M[ranked_pairs[:,0], ranked_pairs[:,1]].mean()
        print(f"   Avg fused weight: {avg_fused:.4f}")
    print("   Interpretation: Curved red/gold arcs are non-local relationships your multi-view model captures,\n"
          "   enabling information flow across distant segments that lack direct physical connectivity.")

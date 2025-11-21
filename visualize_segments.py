#!/usr/bin/env python3
"""
Script to visualize segment nodes and contextual features extracted from train.csv data.
Shows origin stops, destination stops, segment midpoints, and feature analysis.
"""

import os
import sys

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

from graph_utils import (
    visualize_segment_nodes,
    extract_segments_with_coords,
    aggregate_contextual_features,
    visualize_contextual_features,
    build_spatial_adjacency_from_segments,
    visualize_spatial_adjacency,
    build_multi_view_from_csv,
    build_contextual_adjacency_from_vectors,
    visualize_functional_adjacency,  # added
    build_multi_aspect_fusion_matrix,  # added
    visualize_multi_aspect_fusion,  # added
    visualize_multi_view_shortcuts  # new import
)
import pandas as pd

if __name__ == '__main__':
    # Paths
    train_csv = 'data/raw/train.csv'
    output_dir = 'outputs/coordinate_visualizations'

    print("="*70)
    print("SEGMENT VISUALIZATION PIPELINE")
    print("="*70)
    print(f"Input: {train_csv}")
    print(f"Output: {output_dir}")

    # =========================================================================
    # STEP 1: Geometric Visualization (Nodes and Network)
    # =========================================================================
    print("\n" + "="*70)
    print("STEP 1: GEOMETRIC VISUALIZATION")
    print("="*70)

    visualize_segment_nodes(
        csv_path=train_csv,
        output_dir=output_dir,
        max_rows=100000,  # Process 100k rows for good coverage
        show_connections=True  # Show segment connections
    )

    # =========================================================================
    # STEP 2: Contextual Feature Visualization
    # =========================================================================
    print("\n" + "="*70)
    print("STEP 2: CONTEXTUAL FEATURE VISUALIZATION")
    print("="*70)

    # Load and extract segments
    print(f"\n📂 Loading data from: {train_csv}")
    df = pd.read_csv(train_csv, nrows=100000, low_memory=False)
    print(f"   ✓ Loaded {len(df):,} rows")

    # Extract segments with coordinates
    print(f"\n🔧 Extracting segments and computing features...")
    df_segments, seg_col = extract_segments_with_coords(df)

    # Get unique segment list
    segment_list = df_segments['segment_id'].unique().tolist()
    print(f"   ✓ Found {len(segment_list):,} unique segments")

    # Aggregate contextual features
    ctx_df, feature_names = aggregate_contextual_features(df_segments)
    print(f"   ✓ Aggregated {len(feature_names)} contextual features")
    print(f"   Features: {', '.join(feature_names)}")

    # Visualize contextual features
    visualize_contextual_features(
        ctx_df=ctx_df,
        segment_list=segment_list,
        output_dir=output_dir,
        top_n=20
    )

    # =========================================================================
    # STEP 3: Spatial Adjacency Visualization
    # =========================================================================
    print("\n" + "="*70)
    print("STEP 3: SPATIAL ADJACENCY VISUALIZATION")
    print("="*70)

    # Build spatial adjacency matrix A from segment midpoints
    print(f"\n🔧 Building spatial adjacency matrix A...")
    print(f"   Using Haversine distance between segment midpoints")
    print(f"   Gaussian kernel: w_ij = exp(-d_ij^2 / σ^2)")
    print(f"   Auto-computing σ from mean inter-segment distance")
    print(f"   Epsilon threshold: 0.1")
    print(f"   Symmetric normalization")

    A = build_spatial_adjacency_from_segments(
        df=df_segments,
        segment_list=segment_list,
        sigma_km=None,  # Auto-compute from data
        epsilon=0.1,
        normalize='sym'
    )

    print(f"   ✓ Built {A.shape[0]}×{A.shape[1]} adjacency matrix")
    print(f"   ✓ Density: {(A > 0).sum() / (A.shape[0] ** 2) * 100:.2f}%")

    # Visualize spatial adjacency
    visualize_spatial_adjacency(
        A=A,
        segment_list=segment_list,
        df_segments=df_segments,
        output_dir=output_dir,
        top_n=20
    )

    # =========================================================================
    # STEP 4: Functional Adjacency Visualization
    # =========================================================================
    print("\n" + "="*70)
    print("STEP 4: FUNCTIONAL ADJACENCY VISUALIZATION")
    print("="*70)

    # Build functional adjacency matrix B from contextual features
    print(f"\n🔧 Building functional adjacency matrix B...")
    print(f"   Using cosine similarity between contextual feature vectors")
    print(f"   Features: {', '.join(feature_names)}")
    print(f"   Gaussian kernel over cosine distance: w_ij = exp(-d_cosine^2 / σ^2)")
    print(f"   Auto-computing σ from mean cosine distance")
    print(f"   Epsilon threshold: 0.1")
    print(f"   Symmetric normalization")

    B = build_contextual_adjacency_from_vectors(
        ctx_df=ctx_df,
        segment_list=segment_list,
        sigma=None,  # Auto-compute from data
        epsilon=0.1,
        normalize='sym'
    )

    print(f"   ✓ Built {B.shape[0]}×{B.shape[1]} functional adjacency matrix")
    print(f"   ✓ Density: {(B > 0).sum() / (B.shape[0] ** 2) * 100:.2f}%")
    print(f"   ✓ Mean edge weight: {B[B > 0].mean():.6f}")

    # Define feature categories for importance visualization
    category_map = {
        # Weather-related features
        'Weather Features': ['temperature', 'temp', 'precip', 'rain', 'snow', 'wind', 'humidity', 'weather'],
        # Time/temporal-related features
        'Time Features': ['hour', 'day', 'weekday', 'weekend', 'is_peak', 'peak', 'timestamp', 'time', 'month'],
        # Traffic/operational state features
        'Traffic Features': ['delay', 'is_delayed', 'lateness', 'speed', 'congestion', 'dwell', 'headway', 'occupancy'],
        # Spatial/geometric descriptors
        'Spatial Features': ['distance', 'segment', 'lat', 'lon', 'geo', 'bearing', 'length'],
        # Catch-all for anything else
        'Other Features': []
    }

    # Visualize functional adjacency with category-colored bars and grouped sums
    visualize_functional_adjacency(
        B=B,
        segment_list=segment_list,
        ctx_df=ctx_df,
        feature_names=feature_names,
        output_dir=output_dir,
        prefix='functional',
        category_map=category_map
    )

    # =========================================================================
    # STEP 5: Multi-Aspect Fusion Matrix (MAFM) Visualization
    # =========================================================================
    print("\n" + "="*70)
    print("STEP 5: MULTI-ASPECT FUSION MATRIX (MAFM) VISUALIZATION")
    print("="*70)

    # Import MAFM functions
    from graph_utils import (
        build_multi_aspect_fusion_matrix,
        visualize_multi_aspect_fusion
    )

    # Prepare aspect features
    print(f"\n🔧 Preparing multi-aspect features...")

    # Get coordinates for spatial aspect
    seg_coords = df_segments.groupby('segment_id').agg(
        lat=('_mid_lat', 'median'),
        lon=('_mid_lon', 'median')
    ).reindex(segment_list)

    seg_coords_array = seg_coords[['lat', 'lon']].values

    # Get contextual features for functional aspect
    # Reuse the already computed B matrix and contextual features
    ctx_features = ctx_df[feature_names].values

    # Define aspects
    aspect_features = [
        seg_coords_array,  # Spatial aspect (lat, lon)
        ctx_features,      # Functional aspect (contextual features)
    ]

    aspect_names = ['Spatial', 'Functional']

    # Add temporal aspect if we have time-related features
    temporal_features = []
    if 'is_peak_hour_ratio' in feature_names:
        temporal_idx = [i for i, name in enumerate(feature_names) if 'peak' in name.lower() or 'time' in name.lower()]
        if temporal_idx:
            temporal_features = ctx_features[:, temporal_idx]
            aspect_features.append(temporal_features)
            aspect_names.append('Temporal')

    print(f"   ✓ Number of aspects: {len(aspect_features)}")
    print(f"   ✓ Aspect names: {aspect_names}")
    for i, (name, feats) in enumerate(zip(aspect_names, aspect_features)):
        print(f"   ✓ {name}: {feats.shape[1]} features, {feats.shape[0]} segments")

    # Build Multi-Aspect Fusion Matrix
    print(f"\n🔧 Building Multi-Aspect Fusion Matrix...")

    A_mafm, aspect_matrices, alpha_weights = build_multi_aspect_fusion_matrix(
        aspect_features=aspect_features,
        aspect_names=aspect_names,
        sigma_values=None,  # Auto-compute
        affinity_method='rbf',  # or 'cosine'
        norm_method='softmax',  # or 'symmetric'
        fusion_method='scalar',  # or 'elementwise'
        pool_method='mean',  # for scalar fusion
        lambda_gate=0.5,  # residual gating parameter
        epsilon=0.05  # sparsification threshold
    )

    # Visualize the MAFM outputs
    visualize_multi_aspect_fusion(
        aspect_matrices=aspect_matrices,
        aspect_names=aspect_names,
        alpha_weights=alpha_weights,
        segment_list=segment_list,
        df_segments=df_segments,
        output_dir=output_dir,
        top_n=20
    )

    # =========================================================================
    # STEP 6: Spatial vs Functional/Fused Shortcuts Visualization
    # =========================================================================
    print("\n" + "="*70)
    print("STEP 6: SHORTCUT (NON-LOCAL) EDGE VISUALIZATION")
    print("="*70)
    print("Creating overlay of physical track (gray) and top functional/fused non-local links (curved arcs)...")

    # Use previously built A (spatial), B (functional), and fused final matrix from MAFM
    fused_final = aspect_matrices.get('final') if aspect_matrices else None

    # Heuristic thresholds: spatial_epsilon slightly below spatial threshold used earlier; functional higher to focus on strong signals
    visualize_multi_view_shortcuts(
        spatial_A=A,
        functional_B=B,
        fused_M=fused_final,
        segment_list=segment_list,
        df_segments=df_segments,
        output_dir=output_dir,
        top_k=50,                # show top 50 shortcuts (adjust as needed)
        min_geo_distance_km=2.0,  # only consider edges spanning >= 2 km
        spatial_epsilon=0.05,     # treat spatial weights <= 0.05 as weak/non-local
        functional_epsilon=0.15,  # require reasonably strong functional/fused similarity
        use_fused_for_color=True,
        curvature_rad=0.25,
        annotate_top=3           # annotate top 3 shortcuts with details
    )

    print("\nAll visualizations complete. Outputs saved to:", output_dir)

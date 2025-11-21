import os
import sys
import glob
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.decomposition import PCA
from sklearn.preprocessing import MinMaxScaler
from scipy.stats import spearmanr

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))
from graph_utils import extract_segments_with_coords, aggregate_contextual_features

# Try importing UMAP, fallback to t-SNE if missing
try:
    import umap
    HAS_UMAP = True
except ImportError:
    HAS_UMAP = False
    try:
        from sklearn.manifold import TSNE
        HAS_TSNE = True
    except ImportError:
        HAS_TSNE = False
    if not HAS_UMAP:
        print("Note: UMAP not found. Will use t-SNE if available (slower but works).")


def load_data_and_segments():
    """Load the raw data to get coordinates for plotting."""
    train_path = 'data/raw/train.csv'
    if not os.path.exists(train_path):
        print("❌ Data file not found.")
        sys.exit(1)

    print("📂 Loading raw data for coordinates...")
    df = pd.read_csv(train_path, nrows=50000)  # Limit rows for speed
    df_seg, _ = extract_segments_with_coords(df)

    # Get unique segments with their coordinates and features
    # Group by segment_id and take the mean of numerical cols / first of coords
    numeric_cols = ['_mid_lat', '_mid_lon', 'speed_kph', 'dwellTime_sec', 'total_precipitation']

    # Ensure cols exist
    existing_cols = [c for c in numeric_cols if c in df_seg.columns]

    seg_info = df_seg.groupby('segment_id')[existing_cols].mean().reset_index()
    print(f"   ✓ Loaded {len(seg_info)} unique segments")
    return seg_info


def plot_rgb_embedding_map(seg_info, embeddings, title, output_path):
    """
    Projects embeddings to 3 dimensions (PCA) and maps them to RGB colors.
    Segments with similar colors have similar high-dimensional representations.
    """
    print(f"   🎨 Creating RGB embedding map...")

    # 1. Reduce to 3 dimensions using PCA
    pca = PCA(n_components=3)
    rgb_pca = pca.fit_transform(embeddings)

    # 2. Normalize to [0, 1] range for Color mapping
    scaler = MinMaxScaler()
    rgb_colors = scaler.fit_transform(rgb_pca)

    # 3. Plot with enhanced styling
    fig, ax = plt.subplots(figsize=(14, 12))
    ax.set_facecolor('#f0f0f0')

    # Plot segments as scatter points
    sc = ax.scatter(
        seg_info['_mid_lon'],
        seg_info['_mid_lat'],
        c=rgb_colors,
        s=80,
        alpha=0.85,
        edgecolors='black',
        linewidth=0.5
    )

    ax.set_title(f"{title}\n(Color encodes embedding similarity)",
                 fontsize=16, fontweight='bold', color='#2c3e50', pad=20)
    ax.set_xlabel("Longitude (°E)", fontsize=12, fontweight='bold')
    ax.set_ylabel("Latitude (°S)", fontsize=12, fontweight='bold')
    ax.set_aspect('equal')
    ax.grid(True, alpha=0.3, linestyle='--')

    # Create a better legend explanation
    explained_var = pca.explained_variance_ratio_
    info_text = f"Similar colors = Similar embeddings\n" \
                f"PC variance: {explained_var[0]:.2%}, {explained_var[1]:.2%}, {explained_var[2]:.2%}"
    ax.text(0.02, 0.98, info_text,
            transform=ax.transAxes,
            bbox=dict(boxstyle='round,pad=0.8', facecolor='white', alpha=0.95, edgecolor='#2c3e50'),
            fontsize=10, verticalalignment='top', fontweight='bold')

    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"   ✓ Saved RGB Map: {output_path}")


def plot_manifold_clusters(seg_info, embeddings, title, output_path):
    """
    Uses UMAP/t-SNE to project to 2D to show clustering structure.
    Points are colored by actual Latitude to show spatial coherence.
    """
    print(f"   🔍 Computing manifold projection...")

    if HAS_UMAP:
        reducer = umap.UMAP(n_neighbors=15, min_dist=0.1, random_state=42)
        proj_2d = reducer.fit_transform(embeddings)
        method_name = "UMAP"
    elif HAS_TSNE:
        from sklearn.manifold import TSNE
        reducer = TSNE(n_components=2, perplexity=min(30, len(embeddings)-1), random_state=42)
        proj_2d = reducer.fit_transform(embeddings)
        method_name = "t-SNE"
    else:
        print("   ⚠️  Neither UMAP nor t-SNE available. Using PCA instead.")
        from sklearn.decomposition import PCA
        reducer = PCA(n_components=2)
        proj_2d = reducer.fit_transform(embeddings)
        method_name = "PCA"

    fig, axes = plt.subplots(1, 2, figsize=(20, 8))

    # Plot 1: Colored by Latitude (North-South)
    sc1 = axes[0].scatter(proj_2d[:, 0], proj_2d[:, 1],
                          c=seg_info['_mid_lat'], cmap='coolwarm', s=25, alpha=0.7,
                          edgecolors='black', linewidth=0.3)
    axes[0].set_title(f"{method_name} colored by Latitude (Geography)",
                      fontsize=13, fontweight='bold')
    axes[0].set_xlabel(f'{method_name} Dimension 1', fontsize=11)
    axes[0].set_ylabel(f'{method_name} Dimension 2', fontsize=11)
    axes[0].grid(True, alpha=0.3)
    plt.colorbar(sc1, ax=axes[0], label='Latitude (°S)')

    # Plot 2: Colored by Speed (Function) if available
    if 'speed_kph' in seg_info.columns and seg_info['speed_kph'].notna().sum() > 0:
        sc2 = axes[1].scatter(proj_2d[:, 0], proj_2d[:, 1],
                              c=seg_info['speed_kph'], cmap='viridis', s=25, alpha=0.7,
                              edgecolors='black', linewidth=0.3)
        axes[1].set_title(f"{method_name} colored by Avg Speed (Function)",
                         fontsize=13, fontweight='bold')
        axes[1].set_xlabel(f'{method_name} Dimension 1', fontsize=11)
        axes[1].set_ylabel(f'{method_name} Dimension 2', fontsize=11)
        axes[1].grid(True, alpha=0.3)
        plt.colorbar(sc2, ax=axes[1], label='Speed (kph)')
    else:
        axes[1].text(0.5, 0.5, "Speed data unavailable",
                    ha='center', va='center', fontsize=14,
                    transform=axes[1].transAxes)
        axes[1].set_title(f"{method_name} Projection", fontsize=13, fontweight='bold')

    plt.suptitle(f"Manifold Projection: {title}", fontsize=16, fontweight='bold')
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"   ✓ Saved Cluster Plot: {output_path}")


def plot_correlation_analysis(seg_info, embeddings, title, output_path):
    """
    Analyzes what real-world features the embeddings capture.
    Shows correlation between embedding dimensions and actual features.
    """
    print(f"   📊 Computing correlation analysis...")

    # Features to analyze
    feature_cols = ['_mid_lat', '_mid_lon', 'speed_kph', 'dwellTime_sec', 'total_precipitation']
    available_features = [c for c in feature_cols if c in seg_info.columns and seg_info[c].notna().sum() > 10]

    if len(available_features) < 2:
        print(f"   ⚠️  Insufficient features for correlation analysis. Skipping.")
        return

    # Take first 10 embedding dimensions for visualization clarity
    n_dims = min(10, embeddings.shape[1])

    # Compute correlations
    correlations = []
    for i in range(n_dims):
        dim_corrs = []
        for feat in available_features:
            # Remove NaN pairs
            mask = seg_info[feat].notna()
            if mask.sum() > 10:
                corr, _ = spearmanr(embeddings[mask, i], seg_info[feat][mask])
                dim_corrs.append(corr)
            else:
                dim_corrs.append(0)
        correlations.append(dim_corrs)

    corr_matrix = np.array(correlations)

    # Create visualization
    fig, axes = plt.subplots(1, 2, figsize=(18, 6))

    # Heatmap
    sns.heatmap(corr_matrix.T,
                xticklabels=[f'Dim {i}' for i in range(n_dims)],
                yticklabels=[c.replace('_', ' ').title() for c in available_features],
                cmap='RdBu_r', center=0, vmin=-1, vmax=1,
                annot=True, fmt='.2f', ax=axes[0], cbar_kws={'label': 'Spearman ρ'})
    axes[0].set_title('Embedding-Feature Correlations', fontsize=13, fontweight='bold')
    axes[0].set_xlabel('Embedding Dimension', fontsize=11)

    # Feature importance (max absolute correlation per feature)
    feature_importance = np.abs(corr_matrix).max(axis=0)
    colors = plt.cm.viridis(np.linspace(0.3, 0.9, len(available_features)))
    axes[1].barh(range(len(available_features)), feature_importance, color=colors, edgecolor='black')
    axes[1].set_yticks(range(len(available_features)))
    axes[1].set_yticklabels([c.replace('_', ' ').title() for c in available_features])
    axes[1].set_xlabel('Max |Correlation|', fontsize=11, fontweight='bold')
    axes[1].set_title('Feature Capture Strength', fontsize=13, fontweight='bold')
    axes[1].grid(axis='x', alpha=0.3)
    axes[1].set_xlim(0, 1)

    # Add interpretation text
    top_feature = available_features[np.argmax(feature_importance)]
    info_text = f"Strongest signal: {top_feature.replace('_', ' ').title()}\n" \
                f"Correlation: {feature_importance.max():.3f}"
    axes[1].text(0.98, 0.02, info_text,
                transform=axes[1].transAxes,
                bbox=dict(boxstyle='round,pad=0.6', facecolor='yellow', alpha=0.7),
                fontsize=9, verticalalignment='bottom', horizontalalignment='right',
                fontweight='bold')

    plt.suptitle(f"What does '{title}' capture?", fontsize=15, fontweight='bold')
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"   ✓ Saved Correlation Analysis: {output_path}")


def create_side_by_side_comparison(output_dir):
    """
    Creates side-by-side comparison of different embedding types.
    This is the key visualization for thesis findings.
    """
    print(f"\n{'='*70}")
    print(f"📊 Creating Side-by-Side Comparison...")
    print(f"{'='*70}")

    # Look for spatial and functional embeddings
    spatial_rgb = os.path.join(output_dir, 'map_rgb_spatial_spectral.png')
    functional_rgb = os.path.join(output_dir, 'map_rgb_functional_spectral.png')

    comparison_types = [
        ('spatial_spectral', 'functional_spectral', 'Geographic vs. Behavioral'),
        ('spatial_spectral', 'multiview_weighted', 'Spatial-Only vs. Fused Multi-View'),
        ('functional_spectral', 'multiview_weighted', 'Functional-Only vs. Fused Multi-View'),
    ]

    for type1, type2, comparison_name in comparison_types:
        img1_path = os.path.join(output_dir, f'map_rgb_{type1}.png')
        img2_path = os.path.join(output_dir, f'map_rgb_{type2}.png')

        if os.path.exists(img1_path) and os.path.exists(img2_path):
            print(f"   Creating comparison: {comparison_name}")

            from PIL import Image
            img1 = Image.open(img1_path)
            img2 = Image.open(img2_path)

            # Create side-by-side
            total_width = img1.width + img2.width + 60  # padding
            max_height = max(img1.height, img2.height) + 120  # title space

            comparison = Image.new('RGB', (total_width, max_height), 'white')
            comparison.paste(img1, (30, 80))
            comparison.paste(img2, (img1.width + 30, 80))

            # Save
            output_path = os.path.join(output_dir, f'comparison_{type1}_vs_{type2}.png')
            comparison.save(output_path, dpi=(300, 300))
            print(f"   ✓ Saved: {output_path}")
        else:
            print(f"   ⚠️  Skipping {comparison_name} (images not found)")


def plot_embedding_statistics(embeddings_dict, output_dir):
    """
    Creates statistical comparison plots across different embedding types.
    """
    print(f"\n{'='*70}")
    print(f"📊 Creating Statistical Comparison...")
    print(f"{'='*70}")

    if len(embeddings_dict) < 2:
        print("   ⚠️  Need at least 2 embedding types for comparison")
        return

    fig, axes = plt.subplots(2, 2, figsize=(16, 12))

    # 1. Dimension-wise variance
    for name, emb in embeddings_dict.items():
        variances = np.var(emb, axis=0)
        axes[0, 0].plot(variances, marker='o', label=name, linewidth=2, markersize=4)
    axes[0, 0].set_xlabel('Dimension', fontweight='bold')
    axes[0, 0].set_ylabel('Variance', fontweight='bold')
    axes[0, 0].set_title('Variance per Dimension', fontweight='bold', fontsize=12)
    axes[0, 0].legend(fontsize=8)
    axes[0, 0].grid(True, alpha=0.3)

    # 2. Cumulative explained variance (PCA)
    for name, emb in embeddings_dict.items():
        pca = PCA()
        pca.fit(emb)
        cum_var = np.cumsum(pca.explained_variance_ratio_)
        axes[0, 1].plot(cum_var, marker='o', label=name, linewidth=2, markersize=4)
    axes[0, 1].axhline(y=0.95, color='r', linestyle='--', alpha=0.5, label='95% threshold')
    axes[0, 1].set_xlabel('Number of Components', fontweight='bold')
    axes[0, 1].set_ylabel('Cumulative Explained Variance', fontweight='bold')
    axes[0, 1].set_title('Information Density', fontweight='bold', fontsize=12)
    axes[0, 1].legend(fontsize=8)
    axes[0, 1].grid(True, alpha=0.3)

    # 3. Distribution of norms - use violin plot instead of histogram for small samples
    norm_data = []
    norm_labels = []
    for name, emb in embeddings_dict.items():
        norms = np.linalg.norm(emb, axis=1)
        norm_data.extend(norms)
        norm_labels.extend([name] * len(norms))

    if len(norm_data) > 0:
        df_norms = pd.DataFrame({'Embedding Type': norm_labels, 'L2 Norm': norm_data})
        import seaborn as sns
        sns.violinplot(data=df_norms, y='Embedding Type', x='L2 Norm', ax=axes[1, 0], orient='h')
        axes[1, 0].set_xlabel('L2 Norm', fontweight='bold')
        axes[1, 0].set_ylabel('Embedding Type', fontweight='bold')
        axes[1, 0].set_title('Embedding Magnitude Distribution', fontweight='bold', fontsize=12)
        axes[1, 0].grid(True, alpha=0.3, axis='x')

    # 4. Pairwise distances - use box plot instead of histogram
    dist_data = []
    dist_labels = []
    for name, emb in embeddings_dict.items():
        # Sample to avoid memory issues
        sample_size = min(500, len(emb))
        sample_idx = np.random.choice(len(emb), sample_size, replace=False)
        from scipy.spatial.distance import pdist
        distances = pdist(emb[sample_idx])
        dist_data.extend(distances)
        dist_labels.extend([name] * len(distances))

    if len(dist_data) > 0:
        df_dists = pd.DataFrame({'Embedding Type': dist_labels, 'Distance': dist_data})
        sns.violinplot(data=df_dists, y='Embedding Type', x='Distance', ax=axes[1, 1], orient='h')
        axes[1, 1].set_xlabel('Euclidean Distance', fontweight='bold')
        axes[1, 1].set_ylabel('Embedding Type', fontweight='bold')
        axes[1, 1].set_title('Pairwise Distance Distribution', fontweight='bold', fontsize=12)
        axes[1, 1].grid(True, alpha=0.3, axis='x')

    plt.suptitle('Embedding Statistics Comparison', fontsize=16, fontweight='bold', y=0.995)
    plt.tight_layout()

    output_path = os.path.join(output_dir, 'embedding_statistics_comparison.png')
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"   ✓ Saved: {output_path}")


def main():
    print("="*70)
    print("SPATIAL EMBEDDING VISUALIZATION")
    print("="*70)

    output_dir = 'outputs/spatial_embeddings/visualizations'
    os.makedirs(output_dir, exist_ok=True)

    # 1. Load Segment Data (Coordinates and features)
    seg_info = load_data_and_segments()

    # 2. Find all generated embeddings
    embedding_files = glob.glob('outputs/spatial_embeddings/*.npy')

    # Filter out adjacency matrices
    embedding_files = [f for f in embedding_files if 'adjacency' not in f and 'metadata' not in f]

    if not embedding_files:
        print("\n❌ No embedding files found.")
        print("   Please run: python src/generate_spatial_embeddings.py")
        print("   This will generate the embedding files needed for visualization.")
        return

    print(f"\n✓ Found {len(embedding_files)} embedding file(s) to visualize.\n")

    embeddings_dict = {}  # Store for comparison plots

    for fpath in embedding_files:
        fname = os.path.basename(fpath).replace('.npy', '')
        print(f"{'='*70}")
        print(f"📊 Visualizing: {fname}")
        print(f"{'='*70}")

        try:
            # Load Embeddings
            emb = np.load(fpath)
            print(f"   ✓ Loaded embeddings with shape: {emb.shape}")

            # Align data: The csv usually has the index, ensure alignment
            if len(emb) != len(seg_info):
                print(f"   ⚠️  Shape mismatch: Embeddings {len(emb)} vs Segments {len(seg_info)}")
                print(f"   Attempting to align via CSV index...")

                # Try to align via the saved CSV index if possible
                csv_path = fpath.replace('.npy', '.csv')
                if os.path.exists(csv_path):
                    df_emb = pd.read_csv(csv_path, index_col=0)
                    # Intersection of indices
                    common_idx = df_emb.index.intersection(seg_info['segment_id'])

                    if len(common_idx) == 0:
                        print(f"   ❌ No common segments found. Skipping.")
                        continue

                    emb = df_emb.loc[common_idx].values
                    seg_subset = seg_info.set_index('segment_id').loc[common_idx].reset_index()
                    print(f"   ✓ Aligned {len(common_idx)} common segments")
                else:
                    print(f"   ❌ CSV file not found. Skipping.")
                    continue
            else:
                seg_subset = seg_info

            # Store for comparison
            embeddings_dict[fname] = emb

            # 3. Generate Visualizations

            # A. RGB Map (The "Semantic Map")
            plot_rgb_embedding_map(
                seg_subset, emb,
                title=f"Semantic Map: {fname}",
                output_path=os.path.join(output_dir, f"map_rgb_{fname}.png")
            )

            # B. Manifold Clustering
            plot_manifold_clusters(
                seg_subset, emb,
                title=fname,
                output_path=os.path.join(output_dir, f"cluster_{fname}.png")
            )

            # C. Correlation Analysis (NEW)
            plot_correlation_analysis(
                seg_subset, emb,
                title=fname,
                output_path=os.path.join(output_dir, f"correlation_{fname}.png")
            )

            print(f"   ✅ Completed visualizations for {fname}\n")

        except Exception as e:
            print(f"   ❌ Error processing {fname}: {str(e)}")
            import traceback
            traceback.print_exc()
            continue

    # 4. Create Comparison Plots (NEW)
    if len(embeddings_dict) > 1:
        plot_embedding_statistics(embeddings_dict, output_dir)

        # Try to create side-by-side RGB comparisons
        try:
            create_side_by_side_comparison(output_dir)
        except ImportError:
            print("\n   ⚠️  PIL not available for side-by-side comparison. Install with: pip install Pillow")
        except Exception as e:
            print(f"\n   ⚠️  Could not create side-by-side comparison: {e}")

    # 5. Generate Summary Report (NEW)
    print(f"\n{'='*70}")
    print(f"📋 VISUALIZATION SUMMARY")
    print(f"{'='*70}")

    for fname, emb in embeddings_dict.items():
        print(f"\n{fname}:")
        print(f"  • Shape: {emb.shape}")
        print(f"  • Mean norm: {np.mean(np.linalg.norm(emb, axis=1)):.3f}")
        print(f"  • Std norm: {np.std(np.linalg.norm(emb, axis=1)):.3f}")

        pca = PCA(n_components=min(5, emb.shape[1]))
        pca.fit(emb)
        print(f"  • Top 5 PCA variance: {pca.explained_variance_ratio_[:5]}")
        print(f"  • Files generated:")
        print(f"    - map_rgb_{fname}.png")
        print(f"    - cluster_{fname}.png")
        print(f"    - correlation_{fname}.png")

    print(f"\n{'='*70}")
    print(f"✅ Done! Visualizations saved to {output_dir}")
    print(f"{'='*70}")
    print(f"\n📊 KEY VISUALIZATIONS FOR THESIS:")
    print(f"  1. comparison_*_vs_*.png - Side-by-side embedding comparisons")
    print(f"  2. embedding_statistics_comparison.png - Statistical properties")
    print(f"  3. correlation_*.png - Feature capture analysis")
    print(f"  4. cluster_*.png - Manifold structure (geography vs. behavior)")
    print(f"{'='*70}\n")


if __name__ == "__main__":
    main()


"""
Generate spatial embeddings from multi-aspect adjacency matrices.
Supports multiple embedding methods: spectral, node2vec-style, and graph neural network approaches.
"""
import os
import sys
import numpy as np
import pandas as pd
import tempfile
from scipy.linalg import eigh
from sklearn.decomposition import PCA
import pickle

# Add src to path
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(CURRENT_DIR)
SRC = os.path.join(ROOT, 'src')
if SRC not in sys.path:
    sys.path.insert(0, SRC)

from graph_utils import (
    extract_segments_with_coords,
    aggregate_contextual_features,
    build_multi_view_from_csv,
    build_mtmag_spatio_functional_adjacency_from_csv,
)


def spectral_embedding(adjacency_matrix, n_dims=16, method='laplacian'):
    """
    Generate spectral embeddings from adjacency matrix.

    Args:
        adjacency_matrix: NxN adjacency matrix
        n_dims: Embedding dimension
        method: 'laplacian' or 'adjacency'

    Returns:
        embeddings: Nx(n_dims) embedding matrix
    """
    N = adjacency_matrix.shape[0]

    if method == 'laplacian':
        # Compute normalized Laplacian: L = I - D^(-1/2) A D^(-1/2)
        D = np.diag(adjacency_matrix.sum(axis=1))
        D_inv_sqrt = np.diag(1.0 / np.sqrt(np.diag(D) + 1e-8))
        L = np.eye(N) - D_inv_sqrt @ adjacency_matrix @ D_inv_sqrt

        # Get smallest eigenvalues/eigenvectors
        eigenvalues, eigenvectors = eigh(L)
        embeddings = eigenvectors[:, :n_dims]

    elif method == 'adjacency':
        # Use adjacency matrix eigenvectors directly
        eigenvalues, eigenvectors = eigh(adjacency_matrix)
        # Use largest eigenvalues
        embeddings = eigenvectors[:, -n_dims:]

    else:
        raise ValueError(f"Unknown method: {method}")

    return embeddings


def random_walk_embedding(adjacency_matrix, n_dims=16, walk_length=10, num_walks=100):
    """
    Generate embeddings using random walk approach (simplified node2vec style).

    Args:
        adjacency_matrix: NxN adjacency matrix
        n_dims: Embedding dimension
        walk_length: Length of random walks
        num_walks: Number of walks per node

    Returns:
        embeddings: Nx(n_dims) embedding matrix
    """
    N = adjacency_matrix.shape[0]

    # Normalize adjacency to transition probabilities
    row_sums = adjacency_matrix.sum(axis=1, keepdims=True)
    transition_matrix = adjacency_matrix / (row_sums + 1e-8)

    # Generate random walks
    walks = []
    for start_node in range(N):
        for _ in range(num_walks):
            walk = [start_node]
            current = start_node

            for _ in range(walk_length - 1):
                probs = transition_matrix[current]
                if probs.sum() > 0:
                    next_node = np.random.choice(N, p=probs / probs.sum())
                    walk.append(next_node)
                    current = next_node
                else:
                    break

            walks.append(walk)

    # Create co-occurrence matrix
    cooccurrence = np.zeros((N, N))
    for walk in walks:
        for i, node_i in enumerate(walk):
            for j in range(i + 1, min(i + 5, len(walk))):  # Window size of 5
                node_j = walk[j]
                weight = 1.0 / (j - i)  # Decay with distance
                cooccurrence[node_i, node_j] += weight
                cooccurrence[node_j, node_i] += weight

    # Apply PCA to reduce dimensionality
    pca = PCA(n_components=n_dims)
    embeddings = pca.fit_transform(cooccurrence)

    return embeddings


def multi_view_embedding(A, B, n_dims=16, fusion='concat'):
    """
    Generate embeddings from multiple adjacency views.

    Args:
        A: Spatial adjacency matrix
        B: Functional adjacency matrix
        n_dims: Embedding dimension per view
        fusion: 'concat', 'add', or 'weighted'

    Returns:
        embeddings: Embedding matrix
    """
    # Get embeddings from each view
    emb_A = spectral_embedding(A, n_dims=n_dims, method='laplacian')
    emb_B = spectral_embedding(B, n_dims=n_dims, method='laplacian')

    if fusion == 'concat':
        # Concatenate both embeddings
        embeddings = np.concatenate([emb_A, emb_B], axis=1)

    elif fusion == 'add':
        # Simple addition
        embeddings = emb_A + emb_B

    elif fusion == 'weighted':
        # Weighted combination (0.5 each)
        embeddings = 0.5 * emb_A + 0.5 * emb_B

    else:
        raise ValueError(f"Unknown fusion method: {fusion}")

    return embeddings


def positional_encoding(n_nodes, d_model=16):
    """
    Generate positional encodings (Transformer-style).

    Args:
        n_nodes: Number of nodes
        d_model: Embedding dimension

    Returns:
        positional_embeddings: (n_nodes, d_model) matrix
    """
    position = np.arange(n_nodes)[:, np.newaxis]
    div_term = np.exp(np.arange(0, d_model, 2) * -(np.log(10000.0) / d_model))

    pe = np.zeros((n_nodes, d_model))
    pe[:, 0::2] = np.sin(position * div_term)
    pe[:, 1::2] = np.cos(position * div_term)

    return pe


def save_embeddings(embeddings, segment_list, output_path, method_name):
    """Save embeddings to file."""
    # Save as numpy array
    np.save(output_path + '.npy', embeddings)

    # Save as CSV with segment IDs
    df = pd.DataFrame(embeddings, index=segment_list)
    df.to_csv(output_path + '.csv')

    # Save metadata
    metadata = {
        'method': method_name,
        'n_nodes': len(segment_list),
        'embedding_dim': embeddings.shape[1],
        'segment_list': segment_list
    }
    with open(output_path + '_metadata.pkl', 'wb') as f:
        pickle.dump(metadata, f)

    print(f"    Saved embeddings to: {output_path}.[npy/csv]")


def load_real_data():
    """Load real data from train.csv."""
    train_path = os.path.join(ROOT, 'data', 'raw', 'train.csv')

    if not os.path.exists(train_path):
        return None

    try:
        df = pd.read_csv(train_path)
        if df.empty:
            return None
        return df
    except:
        return None


def main():
    """Generate spatial embeddings from adjacency matrices."""
    print("="*80)
    print("SPATIAL EMBEDDING GENERATION FROM MULTI-ASPECT GRAPHS")
    print("="*80)

    # Create output directory
    output_dir = os.path.join(ROOT, 'outputs', 'spatial_embeddings')
    os.makedirs(output_dir, exist_ok=True)
    print(f"\nOutput directory: {output_dir}")

    # Load data
    print("\n[1] Loading data...")
    df = load_real_data()

    if df is None:
        print("    ❌ Error: No data found at data/raw/train.csv")
        print("    Please ensure your data files are in place.")
        return

    print(f"    ✓ Loaded {len(df)} records from real data")
    data_type = "real"

    # Save to temp CSV
    with tempfile.NamedTemporaryFile(mode='w', suffix='.csv', delete=False) as f:
        csv_path = f.name
        df.to_csv(csv_path, index=False)

    try:
        # Extract segments and build adjacency matrices
        print("\n[2] Building adjacency matrices...")
        df_seg, _ = extract_segments_with_coords(df)
        ctx_df, _ = aggregate_contextual_features(df_seg)
        segment_list = ctx_df.index.tolist()

        A, B, C, _, _ = build_multi_view_from_csv(csv_path, segment_list, epsilon_A=0.05, epsilon_B=0.05)

        N = len(segment_list)
        print(f"    Number of segments: {N}")
        print(f"    Spatial adjacency (A): {A.shape}")
        print(f"    Functional adjacency (B): {B.shape}")

        # Generate embeddings using different methods
        print("\n[3] Generating spatial embeddings...")

        embedding_dim = 16  # Standard embedding dimension

        # Method 1: Spectral embedding from spatial adjacency
        print("  [3.1] Spectral embedding (Spatial)...")
        emb_spatial = spectral_embedding(A, n_dims=embedding_dim, method='laplacian')
        save_embeddings(emb_spatial, segment_list,
                       os.path.join(output_dir, f'{data_type}_spatial_spectral'),
                       'spectral_laplacian_spatial')
        print(f"        Shape: {emb_spatial.shape}")

        # Method 2: Spectral embedding from functional adjacency
        print("  [3.2] Spectral embedding (Functional)...")
        emb_functional = spectral_embedding(B, n_dims=embedding_dim, method='laplacian')
        save_embeddings(emb_functional, segment_list,
                       os.path.join(output_dir, f'{data_type}_functional_spectral'),
                       'spectral_laplacian_functional')
        print(f"        Shape: {emb_functional.shape}")

        # Method 3: Multi-view fusion (concatenated)
        print("  [3.3] Multi-view embedding (Concat)...")
        emb_concat = multi_view_embedding(A, B, n_dims=embedding_dim, fusion='concat')
        save_embeddings(emb_concat, segment_list,
                       os.path.join(output_dir, f'{data_type}_multiview_concat'),
                       'multiview_concat')
        print(f"        Shape: {emb_concat.shape}")

        # Method 4: Multi-view fusion (weighted)
        print("  [3.4] Multi-view embedding (Weighted)...")
        emb_weighted = multi_view_embedding(A, B, n_dims=embedding_dim, fusion='weighted')
        save_embeddings(emb_weighted, segment_list,
                       os.path.join(output_dir, f'{data_type}_multiview_weighted'),
                       'multiview_weighted')
        print(f"        Shape: {emb_weighted.shape}")

        # Method 5: Random walk embedding
        print("  [3.5] Random walk embedding (Spatial)...")
        emb_rw = random_walk_embedding(A, n_dims=embedding_dim, walk_length=10, num_walks=50)
        save_embeddings(emb_rw, segment_list,
                       os.path.join(output_dir, f'{data_type}_randomwalk'),
                       'random_walk')
        print(f"        Shape: {emb_rw.shape}")

        # Method 6: Positional encoding
        print("  [3.6] Positional encoding...")
        emb_pos = positional_encoding(N, d_model=embedding_dim)
        save_embeddings(emb_pos, segment_list,
                       os.path.join(output_dir, f'{data_type}_positional'),
                       'positional_encoding')
        print(f"        Shape: {emb_pos.shape}")

        # Method 7: MTMAG fusion embedding (alpha=0.5)
        print("  [3.7] MTMAG fusion embedding (α=0.5)...")
        W, _, _ = build_mtmag_spatio_functional_adjacency_from_csv(csv_path, segment_list, alpha=0.5, epsilon=0.05)
        emb_mtmag = spectral_embedding(W, n_dims=embedding_dim, method='laplacian')
        save_embeddings(emb_mtmag, segment_list,
                       os.path.join(output_dir, f'{data_type}_mtmag_alpha05'),
                       'mtmag_fusion_alpha05')
        print(f"        Shape: {emb_mtmag.shape}")

        # Save adjacency matrices for reference
        print("\n[4] Saving adjacency matrices...")
        np.save(os.path.join(output_dir, f'{data_type}_adjacency_spatial.npy'), A)
        np.save(os.path.join(output_dir, f'{data_type}_adjacency_functional.npy'), B)
        print(f"    Saved adjacency matrices")

        # Summary
        print("\n" + "="*80)
        print("SPATIAL EMBEDDING GENERATION COMPLETE!")
        print("="*80)
        print(f"\nGenerated {7} different embedding types:")
        print(f"  1. Spatial spectral embeddings          ({embedding_dim}D)")
        print(f"  2. Functional spectral embeddings       ({embedding_dim}D)")
        print(f"  3. Multi-view concatenated embeddings   ({embedding_dim*2}D)")
        print(f"  4. Multi-view weighted embeddings       ({embedding_dim}D)")
        print(f"  5. Random walk embeddings               ({embedding_dim}D)")
        print(f"  6. Positional encodings                 ({embedding_dim}D)")
        print(f"  7. MTMAG fusion embeddings              ({embedding_dim}D)")
        print(f"\nAll embeddings saved to: {output_dir}")
        print(f"\nEach embedding saved in 3 formats:")
        print(f"  • .npy (NumPy array for fast loading)")
        print(f"  • .csv (with segment IDs for inspection)")
        print(f"  • _metadata.pkl (embedding info)")

        print("\n" + "="*80)
        print("HOW TO USE THE EMBEDDINGS:")
        print("="*80)
        print("""
# Load embeddings in Python:
import numpy as np
import pandas as pd

# Option 1: Load as NumPy array
embeddings = np.load('outputs/spatial_embeddings/real_spatial_spectral.npy')

# Option 2: Load as DataFrame with segment IDs
df = pd.read_csv('outputs/spatial_embeddings/real_spatial_spectral.csv', index_col=0)

# Option 3: Load with metadata
import pickle
with open('outputs/spatial_embeddings/real_spatial_spectral_metadata.pkl', 'rb') as f:
    metadata = pickle.load(f)
    segment_list = metadata['segment_list']
    embedding_dim = metadata['embedding_dim']

# Use in your model:
# - Add to node features
# - Use as initial node representations
# - Concatenate with temporal features
# - Input to GNN layers
        """)

    finally:
        os.unlink(csv_path)


if __name__ == '__main__':
    try:
        main()
    except Exception as e:
        print(f"\n✗ Error: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)

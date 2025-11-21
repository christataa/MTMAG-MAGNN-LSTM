from typing import Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class GlobalTemporalAttention(nn.Module):
    """
    Global Temporal Attention Module
    =================================

    Captures long-range temporal dependencies by allowing each time step to attend
    to all other time steps in the sequence, learning which parts (near or far) are
    most relevant for prediction.

    Mathematical Formulation:
    -------------------------
    Given input sequence X = {h_1, h_2, ..., h_T} ∈ R^{T×d} where:
        - T is the number of time steps
        - d is the hidden dimension at each time step

    Step 1: Linear Projections
        Q = X W^Q  (Query)
        K = X W^K  (Key)
        V = X W^V  (Value)

    where W^Q, W^K, W^V ∈ R^{d×d} are learnable weight matrices.

    Step 2: Scaled Dot-Product Attention
        Attention(Q, K, V) = softmax(QK^T / √d_k) V

    The softmax normalizes attention scores so they sum to 1, producing weights
    that indicate the relative importance of each historical time step.

    Step 3: Output
        X̂ = {ĥ_1, ĥ_2, ..., ĥ_T}

    where each ĥ_t is a globally-informed representation incorporating information
    from all other time steps, capturing both local (short-term) and global
    (long-term) temporal patterns.

    Args:
        embed_dim: Dimension of the input embeddings (d)

    Input:
        x: [B, T, d] - Batch of temporal sequences (LSTM hidden states)

    Output:
        context: [B, T, d] - Globally-informed temporal embeddings
        attn_weights: [B, T, T] - Attention weights showing temporal dependencies
    """
    def __init__(self, embed_dim):
        super().__init__()
        # Learnable projection matrices W^Q, W^K, W^V
        self.Wq = nn.Linear(embed_dim, embed_dim)
        self.Wk = nn.Linear(embed_dim, embed_dim)
        self.Wv = nn.Linear(embed_dim, embed_dim)

        # Scaling factor for numerical stability: √d_k
        self.scale = np.sqrt(embed_dim)

    def forward(self, x):
        """
        Apply global temporal attention to the input sequence.

        Args:
            x: [B, T, H] - Batch of sequences (e.g., LSTM hidden states)
                B = batch size
                T = sequence length (time steps)
                H = hidden dimension

        Returns:
            context: [B, T, H] - Globally-informed representations
            attn_weights: [B, T, T] - Attention weights (shows which time steps
                                       attend to which other time steps)
        """
        # Step 1: Project input into Query, Key, Value spaces
        Q = self.Wq(x)  # [B, T, H]
        K = self.Wk(x)  # [B, T, H]
        V = self.Wv(x)  # [B, T, H]

        # Step 2: Compute attention scores (QK^T / √d_k)
        attn_scores = torch.matmul(Q, K.transpose(-2, -1)) / self.scale  # [B, T, T]

        # Step 3: Normalize with softmax to get attention weights
        attn_weights = F.softmax(attn_scores, dim=-1)  # [B, T, T]

        # Step 4: Apply attention weights to values
        context = torch.matmul(attn_weights, V)  # [B, T, H]

        return context, attn_weights


class LSTMWithGlobalAttention(nn.Module):
    """
    LSTM with Global Temporal Attention
    ====================================

    Combines LSTM's ability to capture local short-term temporal patterns with
    global temporal attention to model long-range dependencies.

    Architecture Flow:
    ------------------
    1. LSTM Processing:
       Input sequence X ∈ R^{B×T×F} → LSTM → Hidden states h = {h_1, ..., h_T} ∈ R^{B×T×H}

    2. Global Temporal Attention:
       The LSTM hidden states are fed into the GlobalTemporalAttention module:
       - Each h_t attends to all other time steps
       - Produces globally-informed representations X̂ = {ĥ_1, ..., ĥ_T}
       - Each ĥ_t incorporates both local (from LSTM) and global (from attention) information

    3. Final Representation:
       - Extract the last time step: ĥ_T (contains full temporal context)
       - Apply final linear transformation for downstream tasks

    This architecture captures:
    - Local patterns: LSTM captures sequential dependencies and short-term trends
    - Global patterns: Attention identifies relevant historical events (near or far)
    - Combined: The model learns which parts of history matter most for prediction

    Args:
        input_dim: Dimension of input features (F)
        hidden_dim: Dimension of LSTM hidden states (H)
        num_layers: Number of LSTM layers
        dropout: Dropout rate (applied between LSTM layers if num_layers > 1)

    Input:
        x: [B, T, F] - Batch of sequences
           B = batch size
           T = sequence length (number of time steps)
           F = feature dimension

    Output:
        output: [B, H] - Final hidden state after attention and projection
        global_embed: [B, H] - Context vector from last timestep (globally-informed)
        weights: [B, T, T] - Attention weights matrix showing temporal dependencies
    """
    def __init__(self, input_dim, hidden_dim, num_layers=1, dropout=0.0):
        super().__init__()

        # LSTM: Captures local sequential patterns
        self.lstm = nn.LSTM(input_dim, hidden_dim, num_layers, batch_first=True,
                           dropout=dropout if num_layers > 1 else 0.0)

        # Global Temporal Attention: Captures long-range dependencies
        self.attn = GlobalTemporalAttention(hidden_dim)

        # Final projection layer
        self.fc = nn.Linear(hidden_dim, hidden_dim)

    def forward(self, x):
        """
        Forward pass through LSTM + Global Attention.

        Args:
            x: [B, T, F] - Input sequence
                B = batch size
                T = sequence length (time steps)
                F = feature dimension

        Returns:
            output: [B, H] - Final hidden state after attention
            global_embed: [B, H] - Globally-informed context vector from last timestep
            weights: [B, T, T] - Attention weight matrix
                weights[b, i, j] = how much time step i attends to time step j

        Processing Steps:
        -----------------
        1. LSTM processes sequence to get hidden states at each time step
        2. Global attention computes weighted combination of all hidden states
        3. Extract final time step from attended sequence
        4. Apply linear transformation
        """
        # Step 1: LSTM processes the sequence
        # Captures local temporal patterns and sequential dependencies
        lstm_out, _ = self.lstm(x)  # [B, T, H]

        # Step 2: Global Temporal Attention
        # Each time step attends to all other time steps
        # context[t] = weighted sum of all hidden states based on relevance
        context, weights = self.attn(lstm_out)  # [B, T, H], [B, T, T]

        # Step 3: Extract globally-informed representation at final time step
        # This embedding contains information from all past time steps
        global_embed = context[:, -1, :]  # [B, H]

        # Step 4: Final transformation
        output = self.fc(global_embed)  # [B, H]

        return output, global_embed, weights


class MultiHeadGraphAttention(nn.Module):
    def __init__(self, in_dim: int, hidden_dim: int, num_heads: int, dropout: float = 0.1):
        super().__init__()
        assert hidden_dim % num_heads == 0, "hidden_dim must be divisible by num_heads"
        self.in_dim = in_dim
        self.hidden_dim = hidden_dim
        self.num_heads = num_heads
        self.head_dim = hidden_dim // num_heads
        self.q_lin = nn.Linear(in_dim, hidden_dim, bias=False)
        self.k_lin = nn.Linear(in_dim, hidden_dim, bias=False)
        self.v_lin = nn.Linear(in_dim, hidden_dim, bias=False)
        self.dropout = nn.Dropout(dropout)
        self.out_lin = nn.Linear(hidden_dim, hidden_dim)
        self.leakyrelu = nn.LeakyReLU(0.2)

        # GRADIENT FIX: Initialize weights with smaller scale
        self._reset_parameters()

    def _reset_parameters(self):
        """Initialize parameters to prevent exploding gradients"""
        nn.init.xavier_uniform_(self.q_lin.weight, gain=0.5)
        nn.init.xavier_uniform_(self.k_lin.weight, gain=0.5)
        nn.init.xavier_uniform_(self.v_lin.weight, gain=0.5)
        nn.init.xavier_uniform_(self.out_lin.weight, gain=0.5)
        if self.out_lin.bias is not None:
            nn.init.constant_(self.out_lin.bias, 0)

    def forward(self, x: torch.Tensor, adj: torch.Tensor) -> torch.Tensor:
        """
        x: [B, N, F]
        adj: [N, N] or [B, N, N], row-normalized with self loops; used to mask and weight attention
        returns: [B, N, hidden_dim]
        """
        B, N, F = x.shape
        if adj.dim() == 2:
            A = adj.unsqueeze(0).expand(B, -1, -1)  # [B, N, N]
        else:
            A = adj
        Q = self.q_lin(x)  # [B, N, H]
        K = self.k_lin(x)
        V = self.v_lin(x)
        # reshape for multihead: [B, heads, N, head_dim]
        def split_heads(t):
            return t.view(B, N, self.num_heads, self.head_dim).permute(0, 2, 1, 3)
        Qh = split_heads(Q)
        Kh = split_heads(K)
        Vh = split_heads(V)
        # attention scores: [B, heads, N, N]
        scores = torch.matmul(Qh, Kh.transpose(-2, -1)) / (self.head_dim ** 0.5)
        # apply adjacency mask and weights
        mask = (A > 0).unsqueeze(1)  # [B,1,N,N]
        scores = scores.masked_fill(~mask, float('-inf'))

        # GRADIENT FIX: Clamp log values to prevent extreme gradients
        log_weights = torch.log(A.unsqueeze(1).clamp(min=1e-8, max=1.0))
        log_weights = torch.clamp(log_weights, min=-10, max=0)
        scores = scores + log_weights

        attn = torch.softmax(scores, dim=-1)
        attn = self.dropout(attn)
        Hh = torch.matmul(attn, Vh)  # [B, heads, N, head_dim]
        H = Hh.permute(0, 2, 1, 3).contiguous().view(B, N, self.hidden_dim)
        H = self.out_lin(H)
        return H


class MAGNNEncoder(nn.Module):
    def __init__(self, in_dim: int, hidden_dim: int, num_heads: int, num_layers: int = 2, dropout: float = 0.1):
        super().__init__()
        self.num_layers = num_layers
        self.hidden_dim = hidden_dim

        # Build layers with LayerNorm for stability
        self.gat_layers = nn.ModuleList()
        self.layer_norms = nn.ModuleList()

        for i in range(num_layers):
            in_d = in_dim if i == 0 else hidden_dim
            self.gat_layers.append(MultiHeadGraphAttention(in_d, hidden_dim, num_heads, dropout))
            self.layer_norms.append(nn.LayerNorm(hidden_dim))

        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(dropout)

        # Xavier uniform initialization
        self._reset_parameters()

    def _reset_parameters(self):
        """Initialize all parameters with Xavier uniform for better gradient flow"""
        for layer_norm in self.layer_norms:
            nn.init.constant_(layer_norm.weight, 1.0)
            nn.init.constant_(layer_norm.bias, 0.0)

    def forward(self, x: torch.Tensor, adj: torch.Tensor) -> torch.Tensor:
        # x: [B, N, F]
        h = x
        for i in range(self.num_layers):
            # GAT layer
            h_new = self.gat_layers[i](h, adj)

            # LayerNorm for stability
            h_new = self.layer_norms[i](h_new)

            # Activation and dropout
            h_new = self.relu(h_new)
            h_new = self.dropout(h_new)

            # Residual connection if dimensions match
            if h.shape[-1] == h_new.shape[-1]:
                h = h + h_new
            else:
                h = h_new

        return h


class MultiMaskAttention(nn.Module):
    """
    Multi-Mask Attention Module for processing multiple graph views.
    Applies view-specific attention mechanisms and fuses representations.
    """
    def __init__(self, hidden_dim: int, num_views: int = 2, num_heads: int = 4, dropout: float = 0.1):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_views = num_views
        self.num_heads = num_heads
        self.head_dim = hidden_dim // num_heads

        assert hidden_dim % num_heads == 0, "hidden_dim must be divisible by num_heads"

        # View-specific query, key, value projections
        self.view_projections = nn.ModuleList([
            nn.ModuleDict({
                'q': nn.Linear(hidden_dim, hidden_dim, bias=False),
                'k': nn.Linear(hidden_dim, hidden_dim, bias=False),
                'v': nn.Linear(hidden_dim, hidden_dim, bias=False),
            }) for _ in range(num_views)
        ])

        # View-specific output projections
        self.view_outputs = nn.ModuleList([
            nn.Linear(hidden_dim, hidden_dim) for _ in range(num_views)
        ])

        # Cross-view fusion mechanism
        self.view_weights = nn.Parameter(torch.ones(num_views) / num_views)
        self.fusion_gate = nn.Sequential(
            nn.Linear(hidden_dim * num_views, hidden_dim),
            nn.Sigmoid()
        )

        self.dropout = nn.Dropout(dropout)
        self.layer_norm = nn.LayerNorm(hidden_dim)

        # GRADIENT FIX: Initialize all projection layers
        self._reset_parameters()

    def _reset_parameters(self):
        """Initialize parameters to prevent exploding gradients"""
        for view_proj in self.view_projections:
            nn.init.xavier_uniform_(view_proj['q'].weight, gain=0.5)
            nn.init.xavier_uniform_(view_proj['k'].weight, gain=0.5)
            nn.init.xavier_uniform_(view_proj['v'].weight, gain=0.5)
        for out_proj in self.view_outputs:
            nn.init.xavier_uniform_(out_proj.weight, gain=0.5)
            if out_proj.bias is not None:
                nn.init.constant_(out_proj.bias, 0)

    def forward(self, x: torch.Tensor, masks: list) -> torch.Tensor:
        """
        Args:
            x: [B, N, H] - node embeddings from GAT
            masks: list of [N, N] or [B, N, N] adjacency masks for each view
        Returns:
            [B, N, H] - fused multi-view representations
        """
        B, N, H = x.shape
        view_outputs = []

        # Process each view with its specific mask
        for view_idx, (proj, mask) in enumerate(zip(self.view_projections, masks)):
            # Ensure mask is [B, N, N]
            if mask.dim() == 2:
                mask_expanded = mask.unsqueeze(0).expand(B, -1, -1)
            else:
                mask_expanded = mask

            # Compute Q, K, V for this view
            Q = proj['q'](x)  # [B, N, H]
            K = proj['k'](x)
            V = proj['v'](x)

            # Reshape for multi-head attention
            Q = Q.view(B, N, self.num_heads, self.head_dim).transpose(1, 2)  # [B, heads, N, head_dim]
            K = K.view(B, N, self.num_heads, self.head_dim).transpose(1, 2)
            V = V.view(B, N, self.num_heads, self.head_dim).transpose(1, 2)

            # Compute attention scores
            scores = torch.matmul(Q, K.transpose(-2, -1)) / (self.head_dim ** 0.5)  # [B, heads, N, N]

            # Apply view-specific mask
            mask_bool = (mask_expanded > 0).unsqueeze(1)  # [B, 1, N, N]
            scores = scores.masked_fill(~mask_bool, float('-inf'))

            # GRADIENT FIX: Clamp log values to prevent extreme gradients
            log_weights = torch.log(mask_expanded.unsqueeze(1).clamp(min=1e-8, max=1.0))
            log_weights = torch.clamp(log_weights, min=-10, max=0)
            scores = scores + log_weights

            # Compute attention weights
            attn = torch.softmax(scores, dim=-1)
            attn = self.dropout(attn)

            # Apply attention to values
            out = torch.matmul(attn, V)  # [B, heads, N, head_dim]
            out = out.transpose(1, 2).contiguous().view(B, N, H)  # [B, N, H]

            # Apply view-specific output projection
            out = self.view_outputs[view_idx](out)
            view_outputs.append(out)

        # Fuse multiple views
        if len(view_outputs) == 1:
            fused = view_outputs[0]
        else:
            # Concatenate all views
            concat_views = torch.cat(view_outputs, dim=-1)  # [B, N, H * num_views]

            # Gated fusion
            gate = self.fusion_gate(concat_views)  # [B, N, H]

            # Weighted combination of views
            weighted_views = torch.stack([
                self.view_weights[i] * view_outputs[i]
                for i in range(len(view_outputs))
            ], dim=0)  # [num_views, B, N, H]
            fused = weighted_views.sum(dim=0)  # [B, N, H]

            # Apply gating
            fused = gate * fused

        # Residual connection and layer normalization
        fused = self.layer_norm(x + fused)

        return fused

class MAGNNRegressor(nn.Module):
    """
    Pure MAGNN model:
    - Encodes each timestep with MAGNNEncoder
    - Applies Multi-Mask Attention to multiple graph views
    - Aggregates temporally via pooling (mean or last)
    - Predicts scalar with a small MLP head

    This model outputs spatial embeddings that can be used by downstream temporal models.
    """
    def __init__(self,
                 num_nodes: int,
                 in_feat_dim: int,
                 g_hidden_dim: int = 64,
                 g_heads: int = 4,
                 g_layers: int = 2,
                 dropout: float = 0.1,
                 temporal_pooling: str = 'mean',
                 use_multi_mask: bool = True,
                 num_views: int = 2):
        super().__init__()
        assert temporal_pooling in ('mean', 'last'), "temporal_pooling must be 'mean' or 'last'"
        self.num_nodes = num_nodes
        self.in_feat_dim = in_feat_dim
        self.g_hidden_dim = g_hidden_dim
        self.temporal_pooling = temporal_pooling
        self.use_multi_mask = use_multi_mask
        self.num_views = num_views

        # GRADIENT FIX: Add batch normalization for input features
        self.input_bn = nn.BatchNorm1d(in_feat_dim)

        self.encoder = MAGNNEncoder(in_feat_dim, g_hidden_dim, g_heads, g_layers, dropout)

        # Add Multi-Mask Attention Module after GAT
        if use_multi_mask:
            self.multi_mask_attn = MultiMaskAttention(g_hidden_dim, num_views, g_heads, dropout)

        self.per_timestep_dim = g_hidden_dim * 2

        # GRADIENT FIX: Add layer normalization before final head
        self.output_norm = nn.LayerNorm(self.per_timestep_dim)

        self.head = nn.Sequential(
            nn.Linear(self.per_timestep_dim, g_hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(g_hidden_dim, 1)
        )

        # GRADIENT FIX: Initialize final layer with smaller weights
        with torch.no_grad():
            self.head[-1].weight.mul_(0.1)
            if self.head[-1].bias is not None:
                self.head[-1].bias.zero_()

    def get_spatial_embeddings(self, x_seq: torch.Tensor, node_idx: torch.Tensor,
                               adj: torch.Tensor, adj_views: Optional[list] = None) -> torch.Tensor:
        """
        Extract spatial embeddings for target nodes across all timesteps.
        This is the key method for generating embeddings to feed into LSTM.

        Args:
            x_seq: [B, T, N, F] - input features over time
            node_idx: [B] - target node indices
            adj: [N, N] - primary adjacency
            adj_views: Optional list of adjacency matrices for multi-view

        Returns:
            [B, T, 2G] - spatial embeddings (node + global) for target nodes across time
        """
        B, T, N, F = x_seq.shape

        if self.use_multi_mask and adj_views is not None:
            masks = adj_views
        else:
            masks = [adj]

        embeddings_seq = []

        for t in range(T):
            xt = x_seq[:, t, :, :]  # [B, N, F]

            # Normalize
            xt_flat = xt.reshape(B * N, F)
            xt_normed = self.input_bn(xt_flat).reshape(B, N, F)
            xt_normed = torch.clamp(xt_normed, min=-10, max=10)

            # MAGNN spatial encoding
            H = self.encoder(xt_normed, adj)  # [B, N, G]

            # Multi-view fusion
            if self.use_multi_mask and len(masks) > 1:
                H = self.multi_mask_attn(H, masks)

            # Extract target node and global context
            idx = node_idx.view(B, 1, 1).expand(-1, 1, H.size(-1))
            h_node = H.gather(dim=1, index=idx).squeeze(1)  # [B, G]
            h_global = H.mean(dim=1)  # [B, G]
            feat_t = torch.cat([h_node, h_global], dim=-1)  # [B, 2G]

            embeddings_seq.append(feat_t)

        # Stack: [B, T, 2G]
        return torch.stack(embeddings_seq, dim=1)

    def forward(self, x_seq: torch.Tensor, node_idx: torch.Tensor, adj: torch.Tensor,
                adj_views: Optional[list] = None,
                return_attention: bool = False) -> torch.Tensor:
        """
        x_seq: [B, T, N, F]
        node_idx: [B]
        adj: [N, N] - primary adjacency (for backward compatibility)
        adj_views: Optional list of [N, N] adjacency matrices for each view
        return_attention: kept for API compatibility; always returns None for attention
        returns: [B] or ([B], None)
        """
        B, T, N, F = x_seq.shape
        pooled = None

        # Use multi-view adjacencies if provided, otherwise fall back to single adj
        if self.use_multi_mask and adj_views is not None:
            masks = adj_views
        else:
            masks = [adj]  # Single view fallback

        for t in range(T):
            xt = x_seq[:, t, :, :]  # [B, N, F]

            # GRADIENT FIX: Apply batch normalization to input features
            xt_flat = xt.reshape(B * N, F)
            xt_normed = self.input_bn(xt_flat).reshape(B, N, F)
            xt_normed = torch.clamp(xt_normed, min=-10, max=10)

            # Step 1: GAT encoding with primary adjacency
            H = self.encoder(xt_normed, adj)  # [B, N, G]

            # Step 2: Multi-Mask Attention on GAT output
            if self.use_multi_mask and len(masks) > 1:
                H = self.multi_mask_attn(H, masks)  # [B, N, G]

            # Step 3: Extract target node and global features
            idx = node_idx.view(B, 1, 1).expand(-1, 1, H.size(-1))
            h_node = H.gather(dim=1, index=idx).squeeze(1)  # [B, G]
            h_global = H.mean(dim=1)  # [B, G]
            feat_t = torch.cat([h_node, h_global], dim=-1)  # [B, 2G]

            if self.temporal_pooling == 'last':
                pooled = feat_t  # overwrite; end up with last timestep
            else:  # mean pooling
                pooled = feat_t if pooled is None else pooled + feat_t
        if self.temporal_pooling == 'mean':
            pooled = pooled / T

        # GRADIENT FIX: Apply layer normalization before final prediction
        pooled = self.output_norm(pooled)

        y = self.head(pooled).squeeze(-1)
        if return_attention:
            return y, None
        return y

    def encode_graph_step(self, x_t: torch.Tensor, adj: torch.Tensor, adj_views: Optional[list] = None) -> torch.Tensor:
        """Helper for inspection with multi-view support"""
        H = self.encoder(x_t, adj)
        if self.use_multi_mask and adj_views is not None and len(adj_views) > 1:
            H = self.multi_mask_attn(H, adj_views)
        return H


class SpatialEmbeddingLSTM(nn.Module):
    """
    LSTM model that learns temporal patterns from MAGNN spatial embeddings.

    This is a separate model that takes pre-computed spatial embeddings as input,
    allowing you to test MAGNN and MAGNN+LSTM independently.

    Usage:
        # Step 1: Train MAGNN to generate spatial embeddings
        magnn = MAGNNRegressor(...)
        spatial_embeddings = magnn.get_spatial_embeddings(x_seq, node_idx, adj, adj_views)

        # Step 2: Train LSTM on spatial embeddings
        lstm_model = SpatialEmbeddingLSTM(embedding_dim=128, ...)
        predictions = lstm_model(spatial_embeddings)
    """
    def __init__(self,
                 embedding_dim: int,
                 lstm_hidden: int = 64,
                 lstm_layers: int = 2,
                 dropout: float = 0.1,
                 use_attention: bool = True):
        super().__init__()
        self.embedding_dim = embedding_dim
        self.lstm_hidden = lstm_hidden
        self.use_attention = use_attention

        # LSTM for temporal learning
        if use_attention:
            self.lstm = LSTMWithGlobalAttention(embedding_dim, lstm_hidden, lstm_layers, dropout)
        else:
            self.lstm = nn.LSTM(embedding_dim, lstm_hidden, lstm_layers,
                               batch_first=True, dropout=dropout if lstm_layers > 1 else 0.0)

        # Prediction head
        self.output_norm = nn.LayerNorm(lstm_hidden)
        self.head = nn.Sequential(
            nn.Linear(lstm_hidden, lstm_hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(lstm_hidden, 1)
        )

        # Initialize final layer with smaller weights
        with torch.no_grad():
            self.head[-1].weight.mul_(0.1)
            if self.head[-1].bias is not None:
                self.head[-1].bias.zero_()

    def forward(self, spatial_embeddings: torch.Tensor,
                return_attention: bool = False) -> torch.Tensor:
        """
        Args:
            spatial_embeddings: [B, T, E] - sequence of spatial embeddings from MAGNN
            return_attention: if True and using attention, returns attention weights

        Returns:
            y: [B] - predictions
            Optional[attn_weights]: [B, T, T] - attention weights if return_attention=True
        """
        # LSTM processes the sequence of spatial embeddings
        if self.use_attention:
            lstm_out, global_embed, attn_weights = self.lstm(spatial_embeddings)
        else:
            out, _ = self.lstm(spatial_embeddings)
            lstm_out = out[:, -1, :]  # [B, H] - last timestep
            attn_weights = None

        # Normalize and predict
        lstm_out = self.output_norm(lstm_out)
        y = self.head(lstm_out).squeeze(-1)  # [B]

        if return_attention:
            return y, attn_weights
        return y


class MAGNNWithLSTM(nn.Module):
    """
    Combined MAGNN + LSTM model.

    This wraps both models together for convenient end-to-end training,
    but you can still access and test each component separately.

    Usage:
        # End-to-end training
        model = MAGNNWithLSTM(...)
        predictions = model(x_seq, node_idx, adj, adj_views)

        # Test MAGNN only
        magnn_predictions = model.magnn(x_seq, node_idx, adj, adj_views)

        # Test LSTM with pre-computed embeddings
        embeddings = model.magnn.get_spatial_embeddings(x_seq, node_idx, adj, adj_views)
        lstm_predictions = model.lstm(embeddings)
    """
    def __init__(self,
                 num_nodes: int,
                 in_feat_dim: int,
                 g_hidden_dim: int = 64,
                 g_heads: int = 4,
                 g_layers: int = 2,
                 lstm_hidden: int = 64,
                 lstm_layers: int = 2,
                 dropout: float = 0.1,
                 use_attention: bool = True,
                 use_multi_mask: bool = True,
                 num_views: int = 2):
        super().__init__()

        # MAGNN for spatial embedding generation
        self.magnn = MAGNNRegressor(
            num_nodes=num_nodes,
            in_feat_dim=in_feat_dim,
            g_hidden_dim=g_hidden_dim,
            g_heads=g_heads,
            g_layers=g_layers,
            dropout=dropout,
            temporal_pooling='mean',  # Not used when we extract embeddings
            use_multi_mask=use_multi_mask,
            num_views=num_views
        )

        # LSTM for temporal learning from spatial embeddings
        # embedding_dim = g_hidden_dim * 2 (node + global)
        self.lstm = SpatialEmbeddingLSTM(
            embedding_dim=g_hidden_dim * 2,
            lstm_hidden=lstm_hidden,
            lstm_layers=lstm_layers,
            dropout=dropout,
            use_attention=use_attention
        )

    def forward(self, x_seq: torch.Tensor, node_idx: torch.Tensor, adj: torch.Tensor,
                adj_views: Optional[list] = None,
                return_attention: bool = False) -> torch.Tensor:
        """
        Args:
            x_seq: [B, T, N, F]
            node_idx: [B]
            adj: [N, N]
            adj_views: Optional list of adjacency matrices
            return_attention: if True, returns LSTM attention weights

        Returns:
            y: [B] - predictions
            Optional[attn_weights]: [B, T, T] - LSTM attention weights
        """
        # Step 1: MAGNN generates spatial embeddings
        spatial_embeddings = self.magnn.get_spatial_embeddings(x_seq, node_idx, adj, adj_views)

        # Step 2: LSTM learns from spatial embeddings
        return self.lstm(spatial_embeddings, return_attention=return_attention)

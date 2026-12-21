"""
encoder.py — Bipartite GNN encoder for B&B nodes.

Represents a B&B node as a bipartite constraint-variable graph and
produces per-variable embeddings h_vars and a graph-level embedding z.

Node types:
    0 = variable node   (19-dim features)
    1 = constraint node  (5-dim features)

Edge features (per constraint-variable edge, 3-dim):
    0 = constraint coefficient A_{ij}
    1 = normalised coefficient  A_{ij} / (|RHS_i| + 1e-8)
    2 = sign of coefficient     sign(A_{ij})

Architecture changes vs. original:
    SAGEConv  -> GATv2Conv  (attention-weighted message passing)
    global_mean_pool -> CrossAttentionPool  ([CLS]-style learned readout)
    Edge features injected into every GATv2 message
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as grad_ckpt
from torch_geometric.nn import GATv2Conv
from torch_geometric.utils import softmax as segment_softmax
from torch_geometric.utils import scatter


class CrossAttentionPool(nn.Module):
    """
    Replaces global_mean_pool with a learned [CLS]-token readout.

    A single learnable query vector attends over all variable-node
    embeddings in each graph, producing a graph-level vector z that
    emphasises structurally important variables (e.g. fractional,
    high-objective) rather than averaging everything equally.

    Input  : h_vars [total_vars, H], batch_vec [total_vars]
    Output : z      [batch_size,  H]
    """

    def __init__(self, hidden_dim: int):
        super().__init__()
        self.query = nn.Parameter(torch.randn(1, hidden_dim))
        self.W_k = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.W_v = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.scale = hidden_dim ** -0.5

    def forward(self, h_vars: torch.Tensor, batch_vec: torch.Tensor) -> torch.Tensor:
        # Vectorised segment attention (no Python per-graph loop): compute the
        # scalar query-key logit for every variable, softmax it *within each
        # graph* via segment_softmax, then scatter-sum the weighted values back
        # to one row per graph. Mathematically identical to the old per-b loop
        # but runs as a handful of GPU kernels instead of batch_size Python
        # iterations — the pooling was a major CPU-bound bottleneck.
        batch_size = int(batch_vec.max().item()) + 1
        keys   = self.W_k(h_vars)   # [total_vars, H]
        values = self.W_v(h_vars)   # [total_vars, H]

        # Per-variable attention logit = <query, key_i> / sqrt(H)
        logits = (keys * self.query).sum(dim=-1) * self.scale       # [total_vars]
        attn   = segment_softmax(logits, batch_vec, num_nodes=batch_size)  # [total_vars]
        weighted = values * attn.unsqueeze(-1)                      # [total_vars, H]
        return scatter(weighted, batch_vec, dim=0,
                       dim_size=batch_size, reduce="sum")           # [batch_size, H]


class BipartiteGNN(nn.Module):
    """
    Two-pass bipartite message passing with GATv2Conv and edge features.

    Pass A: constraints -> variables  (GATv2Conv with edge_attr)
    Pass B: variables  -> constraints (GATv2Conv with edge_attr)

    Both passes run each layer before moving to the next, with residual
    connections and LayerNorm on each update.

    Graph-level pooling uses CrossAttentionPool instead of global_mean_pool.

    Args:
        var_dim    : dimension of raw variable features (default 19)
        con_dim    : dimension of raw constraint features (default 5)
        edge_dim   : dimension of edge features (default 3)
        hidden_dim : internal embedding dimension (default 128)
        n_layers   : number of bipartite message-passing rounds (default 3)
        n_heads    : number of GAT attention heads (default 4)
    """

    def __init__(
        self,
        var_dim: int = 19,
        con_dim: int = 5,
        edge_dim: int = 3,
        hidden_dim: int = 128,
        n_layers: int = 3,
        n_heads: int = 4,
        use_checkpoint: bool = False,
    ):
        super().__init__()

        self.hidden_dim = hidden_dim
        self.n_layers = n_layers
        self.use_checkpoint = use_checkpoint

        # Fixed per-feature input standardisation ("prenorm"). Buffers hold the
        # training-set mean/std; set once via set_feature_stats before training
        # and saved with the checkpoint, so train and deploy standardise
        # identically. Init to 0/1 (a no-op) until populated. A FIXED transform
        # (not BatchNorm) — no train/eval or frozen-encoder pitfalls.
        self.register_buffer("var_mean", torch.zeros(var_dim))
        self.register_buffer("var_std",  torch.ones(var_dim))
        self.register_buffer("con_mean", torch.zeros(con_dim))
        self.register_buffer("con_std",  torch.ones(con_dim))
        self.con_dim = con_dim
        # Feature-layout version flag, saved with the checkpoint. 1 = variable
        # feature columns 17/18 carry the node's LOCAL bounds (lb, ub), so the
        # encoding knows which variables are fixed. Checkpoints saved before
        # this flag existed load with 0 and keep the old constant 0/1 columns
        # (bit-identical inference). See NeuralBnBSolver._encode.
        self.register_buffer("bound_features", torch.ones(()))

        # Input projections
        self.var_proj = nn.Linear(var_dim, hidden_dim)
        self.con_proj = nn.Linear(con_dim, hidden_dim)

        # GATv2Conv layers — each head outputs hidden_dim // n_heads features,
        # concat=True means output dim = hidden_dim again after concatenation.
        head_dim = hidden_dim // n_heads
        self.conv_c2v = nn.ModuleList([
            GATv2Conv(hidden_dim, head_dim, heads=n_heads,
                      edge_dim=edge_dim, concat=True, add_self_loops=False)
            for _ in range(n_layers)
        ])
        self.conv_v2c = nn.ModuleList([
            GATv2Conv(hidden_dim, head_dim, heads=n_heads,
                      edge_dim=edge_dim, concat=True, add_self_loops=False)
            for _ in range(n_layers)
        ])

        self.norm_var = nn.ModuleList(
            [nn.LayerNorm(hidden_dim) for _ in range(n_layers)]
        )
        self.norm_con = nn.ModuleList(
            [nn.LayerNorm(hidden_dim) for _ in range(n_layers)]
        )

        # Graph-level readout
        self.pool = CrossAttentionPool(hidden_dim)

    @torch.no_grad()
    def set_feature_stats(self, var_mean, var_std, con_mean, con_std):
        """Populate the input-standardisation buffers from arrays (numpy or
        tensor). std is floored to avoid divide-by-zero on constant features."""
        def _t(a, ref):
            t = torch.as_tensor(a, dtype=ref.dtype, device=ref.device)
            return t.reshape(ref.shape)
        self.var_mean.copy_(_t(var_mean, self.var_mean))
        self.var_std.copy_(_t(var_std, self.var_std).clamp_min(1e-6))
        self.con_mean.copy_(_t(con_mean, self.con_mean))
        self.con_std.copy_(_t(con_std, self.con_std).clamp_min(1e-6))

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        node_type: torch.Tensor,
        batch_vec: torch.Tensor,
        edge_attr: torch.Tensor | None = None,
    ):
        """
        Args:
            x          : [N, 19]  combined node feature matrix
            edge_index : [2, E]   edges (any direction; split internally)
            node_type  : [N]      0=variable, 1=constraint
            batch_vec  : [N]      batch assignment
            edge_attr  : [E, 3]   per-edge features (optional; zeros if None)

        Returns:
            h_vars : [num_vars, hidden_dim]
            z      : [batch_size, hidden_dim]
        """
        var_mask = node_type == 0
        con_mask = node_type == 1

        # Standardise inputs per feature before projecting (prenorm). Clamp the
        # standardised value to +/-10: a feature that is near-constant in the
        # stats sample gets std floored to ~1e-6, so a rare out-of-sample
        # deviation would otherwise blow up to ~1e6 and destabilise training.
        xv = ((x[var_mask] - self.var_mean) / self.var_std.clamp(min=1e-6)).clamp(-10.0, 10.0)
        xc = ((x[con_mask][:, :self.con_dim] - self.con_mean)
              / self.con_std.clamp(min=1e-6)).clamp(-10.0, 10.0)
        h_v = F.relu(self.var_proj(xv))
        h_c = F.relu(self.con_proj(xc))

        h = torch.zeros(x.size(0), self.hidden_dim, device=x.device, dtype=h_v.dtype)
        h[var_mask] = h_v
        h[con_mask] = h_c

        # Split edges
        src, dst = edge_index
        c2v_mask = (node_type[src] == 1) & (node_type[dst] == 0)
        v2c_mask = (node_type[src] == 0) & (node_type[dst] == 1)
        edge_c2v = edge_index[:, c2v_mask]
        edge_v2c = edge_index[:, v2c_mask]

        # Build edge features (zeros when not provided)
        if edge_attr is None:
            edge_attr = torch.zeros(edge_index.size(1), 3,
                                    device=x.device, dtype=h_v.dtype)
        attr_c2v = edge_attr[c2v_mask]
        attr_v2c = edge_attr[v2c_mask]

        var_idx = var_mask.nonzero(as_tuple=True)[0]
        con_idx = con_mask.nonzero(as_tuple=True)[0]

        for i in range(self.n_layers):
            last = i == self.n_layers - 1

            if self.use_checkpoint and self.training:
                # Gradient checkpointing: recompute activations during backward
                # instead of storing them. Cuts GATv2 activation memory ~5-10x.
                # use_reentrant=False avoids issues with in-place ops.
                conv_c2v_i = self.conv_c2v[i]
                norm_var_i = self.norm_var[i]
                upd_v = grad_ckpt(
                    lambda _h, _e, _a: norm_var_i(F.relu(conv_c2v_i(_h, _e, edge_attr=_a)[var_mask])).to(_h.dtype),
                    h, edge_c2v, attr_c2v,
                    use_reentrant=False,
                )
                if not last:
                    conv_v2c_i = self.conv_v2c[i]
                    norm_con_i = self.norm_con[i]
                    upd_c = grad_ckpt(
                        lambda _h, _e, _a: norm_con_i(F.relu(conv_v2c_i(_h, _e, edge_attr=_a)[con_mask])).to(_h.dtype),
                        h, edge_v2c, attr_v2c,
                        use_reentrant=False,
                    )
            else:
                upd_v = self.conv_c2v[i](h, edge_c2v, edge_attr=attr_c2v)[var_mask]
                upd_v = self.norm_var[i](F.relu(upd_v)).to(h.dtype)
                if not last:
                    upd_c = self.conv_v2c[i](h, edge_v2c, edge_attr=attr_v2c)[con_mask]
                    upd_c = self.norm_con[i](F.relu(upd_c)).to(h.dtype)

            # Residual update
            h = h.index_put((var_idx,), h[var_mask] + upd_v)
            if not last:
                h = h.index_put((con_idx,), h[con_mask] + upd_c)

        h_vars = h[var_mask]
        z = self.pool(h_vars, batch_vec[var_mask])

        return h_vars, z

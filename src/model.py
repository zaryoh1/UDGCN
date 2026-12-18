"""UDGCN: Uncertainty-Aware Dynamic Graph Convolutional Network.

Tensor contract
---------------
    x : [B, T, N, 1]  historical capacity-normalized PV power in [0, 1]
    mu: [B, H, N]     predictive mean (persistence-residual linear head)
    U : [B, H, N, R]  input-gated low-rank covariance factor (U_h = gamma_h * V_h)
    d : [B, H, N]     strictly positive per-site diagonal variance (d_h >= min_var)

Predictive distribution per forecast step h in {1, ..., H}:
    p(y_{t+h} | X) = N(mu_h, Sigma_h),   Sigma_h = diag(d_h) + U_h U_h^T
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class CausalConv1d(nn.Conv1d):
    """Left-padded 1-D convolution: output at t only sees inputs <= t."""

    def __init__(self, c_in: int, c_out: int, kernel_size: int, dilation: int = 1):
        super().__init__(c_in, c_out, kernel_size, dilation=dilation)
        self._pad = (kernel_size - 1) * dilation

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self._pad > 0:
            x = F.pad(x, (self._pad, 0))
        return super().forward(x)


class STChebDirConv(nn.Module):
    """Interleaved Signed-Laplacian + Multi-hop/Chebyshev + Directed Adaptive Spatial Conv.

    Operates at every timestep t in {1..T} inside GatedTCN (strictly causal in time)
    using K spatial operators (v4: 4 ops [L_1, A_sym, A_sym^2, A_dir]; v5: 5 ops
    [I, L_1, T_2(-A_sym), A_dir_fwd, A_dir_rev]) via a single fused GEMM with
    channel bottleneck C -> c_mid -> K*c_mid -> C + residual LayerNorm.
    """

    def __init__(
        self,
        channels: int,
        dropout: float = 0.1,
        n_ops: int = 4,
        c_mid: int | None = None,
    ):
        super().__init__()
        c_mid = max(8, channels // 2) if c_mid is None else int(c_mid)
        self.c_mid = c_mid
        self.n_ops = int(n_ops)
        self.down = nn.Linear(channels, c_mid)
        self.up = nn.Linear(self.n_ops * c_mid, channels)
        self.norm = nn.LayerNorm(channels)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, ops: torch.Tensor) -> torch.Tensor:
        # x: [B, N, T, C], ops: [K, N, N]
        b, n, t, c = x.shape
        k = self.n_ops
        z = self.down(x)                                              # [B, N, T, c_mid]
        z_flat = z.permute(1, 0, 2, 3).reshape(n, b * t * self.c_mid) # [N, B*T*c_mid]
        ops_flat = ops.reshape(k * n, n)                              # [K*N, N]
        agg = ops_flat @ z_flat                                       # [K*N, B*T*c_mid]
        agg = (
            agg.view(k, n, b, t, self.c_mid)
            .permute(2, 1, 3, 0, 4)
            .reshape(b, n, t, k * self.c_mid)
        )
        out = self.drop(self.up(agg))
        return self.norm(x + out)


def _build_st_static_ops(
    static_adj: torch.Tensor | None, n_nodes: int, v5_cheb: bool = False
) -> torch.Tensor:
    """Precompute leak-free [3, N, N] static spatial operators.

    - v4 (v5_cheb=False): [L_1, A_sym, A_sym^2]
    - v5 (v5_cheb=True) : [I, L_1, T_2(-A_sym)] where T_2(-A_sym) = 2*A_sym^2 - I
      has spectrum strictly bounded in [-1, 1] (rescaled Chebyshev basis).
    """
    eye = torch.eye(n_nodes, dtype=torch.float32)
    if static_adj is None:
        a = torch.zeros(n_nodes, n_nodes, dtype=torch.float32)
    else:
        a = static_adj.detach().float().cpu().clone()
        a = 0.5 * (a + a.t())
        a.fill_diagonal_(0.0)
        a.clamp_(min=0.0)
    a_hat = a + eye
    deg_inv_sqrt = a_hat.sum(dim=-1).clamp_min(1e-8).pow(-0.5)
    a_sym = (deg_inv_sqrt[:, None] * a_hat) * deg_inv_sqrt[None, :]
    l_1 = eye - a_sym
    a_sym2 = a_sym @ a_sym
    if v5_cheb:
        t_2 = 2.0 * a_sym2 - eye
        return torch.stack([eye, l_1, t_2], dim=0)
    return torch.stack([l_1, a_sym, a_sym2], dim=0)


def _compute_causal_drift_vec(x: torch.Tensor) -> torch.Tensor:
    """Compute 4 strictly causal spatiotemporal drift descriptors from x [B, T, N, 1]."""
    x_s = x.squeeze(-1).transpose(1, 2)                                      # [B, N, T]
    t = x_s.shape[-1]
    level = x_s[:, :, -1:]                                                   # [B, N, 1]
    recent_diff = x_s[:, :, -1:] - x_s[:, :, max(0, t - 4) : max(0, t - 4) + 1]
    vol = (x_s[:, :, 1:] - x_s[:, :, :-1]).std(dim=-1, keepdim=True)
    spatial_dev = (x_s[:, :, -1:] - x_s[:, :, -1:].mean(dim=1, keepdim=True)).abs()
    return torch.cat([level, recent_diff, vol, spatial_dev], dim=-1)         # [B, N, 4]


class HorizonMeanDecoder(nn.Module):
    """Temporal-preserving horizon-conditioned mean decoder (v4: T//2 -> H)."""

    def __init__(self, seq_len: int, horizon: int, channels: int, dropout: float = 0.1):
        super().__init__()
        assert seq_len >= 2 and seq_len % 2 == 0, f"seq_len ({seq_len}) must be even >= 2"
        self.t_bins = seq_len // 2
        self.horizon = horizon
        self.time_to_h = nn.Linear(self.t_bins, horizon)
        self.h_emb = nn.Parameter(torch.randn(1, 1, horizon, channels) * 0.02)
        self.fc1 = nn.Linear(channels, channels)
        self.norm = nn.LayerNorm(channels)
        self.drop = nn.Dropout(dropout)
        self.fc2 = nn.Linear(channels, 1)
        nn.init.zeros_(self.fc2.weight)
        nn.init.zeros_(self.fc2.bias)

    def forward(self, ht: torch.Tensor, hf: torch.Tensor) -> torch.Tensor:
        # ht: [B, N, T, C], hf: [B, N, C] -> [B, H, N]
        b, n, t, c = ht.shape
        z_t = ht.view(b, n, self.t_bins, 2, c).mean(dim=3)
        z_dec = z_t + hf.unsqueeze(2)
        z_h = self.time_to_h(z_dec.transpose(-2, -1)).transpose(-2, -1)
        z_h = z_h + self.h_emb
        h = self.drop(F.gelu(self.norm(self.fc1(z_h))))
        return self.fc2(h).squeeze(-1).transpose(1, 2)


class HorizonMeanDecoderV5(nn.Module):
    """Stage-2 FiLM-modulated full-T=16 horizon-conditioned mean decoder (v5).

    Preserves all T=16 timesteps without stride-2 pooling (keeping t=15 sharpness
    for H1-H4), FiLM-modulates ht by Stage-2 global context hf, maps T->H via
    Linear(T, H), adds learned horizon embeddings, and decodes through a 2-layer
    per-horizon MLP with zero-initialized output layer.
    """

    def __init__(self, seq_len: int, horizon: int, channels: int, dropout: float = 0.1):
        super().__init__()
        self.seq_len = seq_len
        self.horizon = horizon
        self.film_s = nn.Linear(channels, channels)
        self.time_to_h = nn.Linear(seq_len, horizon)
        self.h_emb = nn.Parameter(torch.randn(1, 1, horizon, channels) * 0.02)
        self.fc1 = nn.Linear(channels, channels)
        self.norm = nn.LayerNorm(channels)
        self.drop = nn.Dropout(dropout)
        self.fc2 = nn.Linear(channels, 1)
        nn.init.zeros_(self.fc2.weight)
        nn.init.zeros_(self.fc2.bias)

    def forward(self, ht: torch.Tensor, hf: torch.Tensor) -> torch.Tensor:
        # ht: [B, N, T, C], hf: [B, N, C] -> [B, H, N]
        scale = torch.tanh(self.film_s(hf))                           # [B, N, C]
        ht_mod = ht * (1.0 + 0.2 * scale.unsqueeze(2)) + hf.unsqueeze(2)
        z_h = self.time_to_h(ht_mod.transpose(-2, -1)).transpose(-2, -1)
        z_h = z_h + self.h_emb
        h = self.drop(F.gelu(self.norm(self.fc1(z_h))))
        return self.fc2(h).squeeze(-1).transpose(1, 2)


class GatedTCN(nn.Module):
    """Stack of dilated causal gated convolutions with residual LayerNorm
    and optional interleaved spatial convolutions (v4: T-S-T-S-T, v5: T-S-T-S-T-S)."""

    def __init__(
        self,
        channels: int,
        kernel_size: int = 3,
        dilations: tuple[int, ...] = (1, 2, 4),
        dropout: float = 0.1,
        use_st_interleave: bool = False,
        st_cheb_v5: bool = False,
    ):
        super().__init__()
        self.convs = nn.ModuleList(
            CausalConv1d(channels, 2 * channels, kernel_size, d) for d in dilations
        )
        self.norms = nn.ModuleList(nn.LayerNorm(channels) for _ in dilations)
        self.drop = nn.Dropout(dropout)
        self.use_st_interleave = use_st_interleave
        self.st_cheb_v5 = st_cheb_v5
        if use_st_interleave and st_cheb_v5:
            self.st_convs = nn.ModuleList(
                STChebDirConv(channels, dropout=dropout, n_ops=5, c_mid=12)
                for _ in range(len(dilations))
            )
        elif use_st_interleave and len(dilations) > 1:
            self.st_convs = nn.ModuleList(
                STChebDirConv(channels, dropout=dropout, n_ops=4, c_mid=None)
                for _ in range(len(dilations) - 1)
            )
        else:
            self.st_convs = None

    def forward(
        self,
        x: torch.Tensor,
        st_ops: torch.Tensor | None = None,
        n_nodes: int | None = None,
    ) -> torch.Tensor:
        # x: [B*N, C, T]
        for idx, (conv, norm) in enumerate(zip(self.convs, self.norms)):
            h = conv(x)
            a, b = h.chunk(2, dim=1)
            h = self.drop(torch.tanh(a) * torch.sigmoid(b))
            x = (x + h).transpose(1, 2)
            x = norm(x).transpose(1, 2)
            if self.st_convs is not None and st_ops is not None and idx < len(self.st_convs):
                assert n_nodes is not None
                bn, c, t = x.shape
                bsz = bn // n_nodes
                x_st = x.view(bsz, n_nodes, c, t).transpose(2, 3)  # [B, N, T, C]
                x_st = self.st_convs[idx](x_st, st_ops)            # [B, N, T, C]
                x = x_st.transpose(2, 3).reshape(bn, c, t)         # [B*N, C, T]
        return x


class SpatialAttention(nn.Module):
    """Correlation-prior-pruned Top-K multi-head spatial attention across sites."""

    def __init__(
        self,
        channels: int,
        heads: int = 3,
        dropout: float = 0.1,
        nb_index: torch.Tensor | None = None,
        n_nodes: int = 1,
        topk: int = 8,
    ):
        super().__init__()
        assert channels % heads == 0, f"channels ({channels}) must be divisible by heads ({heads})"
        self.heads = heads
        self.q = nn.Linear(channels, channels)
        self.k = nn.Linear(channels, channels)
        self.v = nn.Linear(channels, channels)
        self.o = nn.Linear(channels, channels)
        self.norm = nn.LayerNorm(channels)
        self.drop = nn.Dropout(dropout)

        if nb_index is None:
            k = max(1, min(topk, n_nodes))
            nb_index = torch.arange(n_nodes).unsqueeze(1).expand(-1, k).clone()
        self.register_buffer("nb", nb_index.long())
        self.nb_bias = nn.Parameter(torch.zeros(n_nodes, self.nb.shape[1]))

    def forward(self, x: torch.Tensor, dense: bool = False) -> torch.Tensor:
        # x: [B, N, C]
        b, n, c = x.shape
        hd = c // self.heads
        q = self.q(x).view(b, n, self.heads, hd).permute(0, 2, 1, 3)  # [B, M, N, hd]
        k = self.k(x).view(b, n, self.heads, hd).permute(0, 2, 1, 3)
        v = self.v(x).view(b, n, self.heads, hd).permute(0, 2, 1, 3)

        if dense:
            # Standard all-pairs multi-head spatial self-attention O(N^2 C)
            att = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(hd)  # [B, M, N, N]
            att = self.drop(att.softmax(dim=-1))
            out = torch.matmul(att, v)                                  # [B, M, N, hd]
        else:
            kg = k.index_select(2, self.nb.reshape(-1)).view(b, self.heads, n, -1, hd)
            vg = v.index_select(2, self.nb.reshape(-1)).view(b, self.heads, n, -1, hd)
            att = (q.unsqueeze(3) * kg).sum(dim=-1) / math.sqrt(hd)     # [B, M, N, K_a]
            att = att + self.nb_bias.unsqueeze(0).unsqueeze(0)
            att = self.drop(att.softmax(dim=-1))
            out = (att.unsqueeze(-1) * vg).sum(dim=3)                   # [B, M, N, hd]

        out = out.permute(0, 2, 1, 3).reshape(b, n, c)
        return self.norm(x + self.o(out))


class DynamicGraphConv(nn.Module):
    """Input-conditioned dynamic graph convolution with static correlation prior."""

    def __init__(
        self,
        channels: int,
        topk: int = 8,
        dropout: float = 0.1,
        static_adj: torch.Tensor | None = None,
        static_only_init: bool = False,
        multihop: bool = False,
        directed: bool = False,
    ):
        super().__init__()
        self.topk = topk
        self.static_only_init = static_only_init
        self.multihop = multihop
        self.directed = directed
        if not static_only_init:
            self.u = nn.Linear(channels, channels)
            self.alpha = nn.Parameter(torch.tensor(0.1))
        else:
            self.u = None
            self.alpha = None
        self.lin = nn.Linear(2 * channels if multihop else channels, channels)
        self.norm = nn.LayerNorm(channels)
        self.drop = nn.Dropout(dropout)
        if static_adj is not None:
            self.register_buffer("static", static_adj.float())
        else:
            self.static = None

    def forward(self, x: torch.Tensor, static_only: bool = False):
        # x: [B, N, C]
        n = x.shape[1]
        if (static_only or self.static_only_init) and self.static is not None:
            adj = self.static.unsqueeze(0).expand(x.shape[0], -1, -1)
        else:
            u = self.u(x)
            if self.directed:
                u_src, u_dst = u.chunk(2, dim=-1)
                adj = F.relu(torch.tanh((u_src @ u_dst.transpose(1, 2)) / math.sqrt(max(u_src.shape[-1], 1))))
            else:
                adj = F.relu(torch.tanh(u @ u.transpose(1, 2)))
            if self.static is not None:
                adj = adj + self.alpha.clamp_min(0.0) * self.static.unsqueeze(0)
        k = max(1, min(self.topk, n))
        _, idx = adj.topk(k, dim=-1)
        mask = torch.zeros_like(adj).scatter_(-1, idx, 1.0)
        adj = adj * mask
        adj = adj / (adj.sum(dim=-1, keepdim=True) + 1e-8)
        h1 = torch.einsum("bij,bjc->bic", adj, x)
        if self.multihop:
            h2 = torch.einsum("bij,bjc->bic", adj, h1)
            out = self.lin(torch.cat([h1, h2], dim=-1))
        else:
            out = self.lin(h1)
        return self.norm(x + self.drop(out)), adj


class RegionMacroGraph(nn.Module):
    """Hierarchical Node -> Region -> Node spectral-cluster macro-graph (HEDGODE Sec. 4.2).

    Aggregates site embeddings into N_R spectrally clustered macro-regions, performs
    attention-weighted dynamic + static macro-graph propagation across regions, and
    broadcasts macro-level cloud-advection context back to individual sites.
    """

    def __init__(
        self,
        channels: int,
        n_nodes: int,
        n_regions: int = 12,
        dropout: float = 0.1,
        region_assign: torch.Tensor | None = None,
        region_adj: torch.Tensor | None = None,
    ):
        super().__init__()
        self.n_nodes = n_nodes
        self.n_regions = max(2, min(int(n_regions), n_nodes))

        if region_assign is None:
            assign = torch.arange(n_nodes, dtype=torch.long) % self.n_regions
        else:
            assign = region_assign.long()
            self.n_regions = int(assign.max().item()) + 1

        # Binary assignment P: [N, K]
        p_mat = torch.zeros(n_nodes, self.n_regions, dtype=torch.float32)
        p_mat[torch.arange(n_nodes), assign] = 1.0
        self.register_buffer("p_mat", p_mat)

        if region_adj is None:
            r_adj = torch.eye(self.n_regions, dtype=torch.float32)
        else:
            r_adj = region_adj.float()
        self.register_buffer("r_prior", r_adj)

        # Intra-region attention pooling weight (zero-init -> starts at exact mean pooling)
        self.pool_score = nn.Linear(channels, 1)
        nn.init.zeros_(self.pool_score.weight)
        nn.init.zeros_(self.pool_score.bias)

        # Region-level dynamic + static macro-graph propagation
        self.q_r = nn.Linear(channels, channels)
        self.k_r = nn.Linear(channels, channels)
        self.v_r = nn.Linear(channels, channels)
        self.prior_beta = nn.Parameter(torch.tensor(0.5))
        self.norm_r = nn.LayerNorm(channels)

        # Cross-scale broadcast projection to node level
        self.proj_back = nn.Linear(channels, channels)
        self.norm_out = nn.LayerNorm(channels)
        self.drop = nn.Dropout(dropout)

    def forward(self, hs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # hs: [B, N, C]
        b, n, c = hs.shape
        # Intra-region attention-weighted pooling: [B, K, C]
        scores = self.pool_score(hs).squeeze(-1)  # [B, N]
        # Masked softmax over sites belonging to each region k
        mask = self.p_mat.t().unsqueeze(0) > 0.5  # [1, K, N]
        logits = scores.unsqueeze(1).expand(-1, self.n_regions, -1).masked_fill(~mask, -1e9)
        w_pool = logits.softmax(dim=-1)  # [B, K, N]
        hr = torch.einsum("bkn,bnc->bkc", w_pool, hs)  # [B, K, C]

        # Inter-region macro attention + static region prior
        q = self.q_r(hr)
        k = self.k_r(hr)
        v = self.v_r(hr)
        att = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(c)
        att = att + self.prior_beta * torch.log(self.r_prior.clamp_min(1e-6)).unsqueeze(0)
        att = att.softmax(dim=-1)
        hr_out = self.norm_r(hr + self.drop(torch.matmul(att, v)))  # [B, K, C]

        # Broadcast back to nodes: [B, N, C]
        h_macro = torch.einsum("nk,bkc->bnc", self.p_mat, hr_out)
        h_macro = self.norm_out(self.proj_back(h_macro))
        return h_macro, hr_out


class Stage2DynamicMoE(nn.Module):
    """Drift-aware heterogeneous Graph-MoE for Stage 2 (Dynamic TMoE + STD-MoE inspired).

    Combines 4 physically specialized experts:
      E0: Static climatological prior graph conv (clear/smooth regimes)
      E1: Local Top-K_g dynamic graph conv (short-range cloud advection)
      E2: Wide Top-2*K_g dynamic graph conv (fast/broad cloud decks)
      E3: Per-site gated nonlinear ramp FFN (abrupt localized shading/ramps)

    A Temporal-Memory & Drift-Aware Router inspects compressed temporal states via a
    lightweight GRU plus physical ramp/volatility descriptors [level, diff, vol] to
    produce per-site dynamic routing weights with Switch-style load-balancing loss.
    """

    def __init__(
        self,
        channels: int,
        topk: int = 8,
        dropout: float = 0.1,
        static_adj: torch.Tensor | None = None,
        use_macro_ctx: bool = False,
        multihop: bool = False,
        directed_gconv: bool = False,
        uniform_gate: bool = False,
    ):
        super().__init__()
        self.n_experts = 4
        self.channels = channels
        self.use_macro_ctx = use_macro_ctx
        self.uniform_gate = uniform_gate

        # 4 Heterogeneous Experts (static_only_init avoids 601 dead params on E0)
        self.exp_static = DynamicGraphConv(
            channels, topk=topk, dropout=dropout, static_adj=static_adj, static_only_init=True, multihop=multihop
        )
        self.exp_dyn_local = DynamicGraphConv(
            channels, topk=topk, dropout=dropout, static_adj=static_adj, multihop=multihop, directed=directed_gconv
        )
        self.exp_dyn_wide = DynamicGraphConv(
            channels, topk=topk * 2, dropout=dropout, static_adj=static_adj, multihop=multihop, directed=directed_gconv
        )
        self.exp_ramp_ffn = nn.Sequential(
            nn.Linear(channels, channels * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(channels * 2, channels),
            nn.Dropout(dropout),
        )
        self.ramp_norm = nn.LayerNorm(channels)

        # Lightweight Temporal Memory Router + Drift State Repository (Dynamic TMoE Sec. 3.5)
        self.gru_dim = max(8, channels // 2)
        self.repo_size = 8
        self.router_gru = nn.GRU(channels, self.gru_dim, batch_first=True)
        # Learnable Drift/Anomaly State Repository (keys & routing prototypes)
        self.repo_keys = nn.Parameter(torch.randn(self.repo_size, self.gru_dim) * 0.05)
        self.repo_vals = nn.Parameter(torch.randn(self.repo_size, self.gru_dim) * 0.05)
        # Adaptive fusion gate between current sequential state and retrieved repository state
        self.repo_gate = nn.Linear(2 * self.gru_dim + 4, self.gru_dim)

        # Router input: hs + fused_mem + 4 spatiotemporal drift stats + optional macro_node
        in_router = channels + self.gru_dim + 4 + (channels if use_macro_ctx else 0)
        self.router_head = nn.Sequential(
            nn.Linear(in_router, channels),
            nn.GELU(),
            nn.Linear(channels, self.n_experts),
        )
        self.out_norm = nn.LayerNorm(channels)

    def forward(
        self,
        hs: torch.Tensor,
        ht: torch.Tensor,
        x_raw: torch.Tensor,
        macro_node: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        # hs: [B, N, C], ht: [B, N, T, C], x_raw: [B, T, N, 1]
        b, n, t, c = ht.shape

        # 1. Sequential State Modeling over 4 stride-pooled blocks of ht (Dynamic TMoE Sec. 3.5)
        seg = ht.view(b * n, 4, t // 4, c).mean(dim=2)  # [B*N, 4, C]
        _, h_mem = self.router_gru(seg)                 # [1, B*N, gru_dim]
        h_mem = h_mem.squeeze(0).view(b, n, self.gru_dim)

        # 2. Explicit Spatiotemporal Distribution-Shift Descriptors (temporal + spatial drift)
        x_s = x_raw.squeeze(-1).transpose(1, 2)         # [B, N, T]
        level = x_s[:, :, -1:]                          # [B, N, 1] current irradiance level
        recent_diff = x_s[:, :, -1:] - x_s[:, :, max(0, t - 4) : max(0, t - 4) + 1]  # 15-min temporal ramp
        vol = (x_s[:, :, 1:] - x_s[:, :, :-1]).std(dim=-1, keepdim=True)              # temporal volatility
        # Spatial heterogeneity / drift: deviation of site's latest state from cluster mean
        spatial_dev = (x_s[:, :, -1:] - x_s[:, :, -1:].mean(dim=1, keepdim=True)).abs()  # [B, N, 1]
        drift_vec = torch.cat([level, recent_diff, vol, spatial_dev], dim=-1)            # [B, N, 4]

        # 3. Drift State Repository Retrieval + Adaptive Fusion (Dynamic TMoE Sec. 3.5)
        repo_att = torch.einsum("bnd,md->bnm", h_mem, self.repo_keys) / math.sqrt(self.gru_dim)
        repo_ctx = torch.einsum("bnm,md->bnd", repo_att.softmax(dim=-1), self.repo_vals)  # [B, N, gru_dim]
        alpha_fuse = torch.sigmoid(self.repo_gate(torch.cat([h_mem, repo_ctx, drift_vec], dim=-1)))
        h_fused_mem = alpha_fuse * h_mem + (1.0 - alpha_fuse) * repo_ctx

        drift_feats = [hs, h_fused_mem, drift_vec]
        if self.use_macro_ctx and macro_node is not None:
            drift_feats.append(macro_node)
        if self.uniform_gate:
            weights = torch.full(
                (b, n, self.n_experts),
                1.0 / self.n_experts,
                device=hs.device,
                dtype=hs.dtype,
            )
        else:
            r_in = torch.cat(drift_feats, dim=-1)           # [B, N, in_router]
            weights = self.router_head(r_in).softmax(dim=-1)  # [B, N, E]

        # 3. Evaluate heterogeneous experts
        e0, _ = self.exp_static(hs, static_only=True)
        e1, _ = self.exp_dyn_local(hs, static_only=False)
        e2, _ = self.exp_dyn_wide(hs, static_only=False)
        e3 = self.ramp_norm(hs + self.exp_ramp_ffn(hs))
        stacked = torch.stack([e0, e1, e2, e3], dim=-2)  # [B, N, E, C]

        out = (weights.unsqueeze(-1) * stacked).sum(dim=-2)  # [B, N, C]
        out = self.out_norm(out)

        # Strictly non-negative convex load-balancing loss: E * sum_e P_e^2 - 1 >= 0
        # Unique global minimum 0.0 at uniform average routing P_e = 1/E
        mean_prob = weights.mean(dim=(0, 1))             # [E]
        lb_loss = (self.n_experts * (mean_prob * mean_prob).sum() - 1.0).clamp_min(0.0)
        return out, weights, lb_loss


class UDGCN(nn.Module):
    """Uncertainty-Aware Dynamic Graph Convolutional Network."""

    def __init__(
        self,
        n_nodes: int,
        seq_len: int = 16,
        horizon: int = 16,
        channels: int = 24,
        rank: int = 4,
        heads: int = 3,
        topk: int = 8,
        attn_neighbours: int = 8,
        dropout: float = 0.1,
        tcn_dilations: tuple[int, ...] = (1, 2, 4),
        static_adj: torch.Tensor | None = None,
        residual_base: bool = True,
        min_var: float = 1e-4,
        init_sigma: float = 0.05,
        use_region: bool = False,
        n_regions: int = 12,
        region_assign: torch.Tensor | None = None,
        region_adj: torch.Tensor | None = None,
        use_moe: bool = False,
        multihop: bool = False,
        vel_pool: bool = False,
        use_st_interleave: bool = False,
        st_cheb_v5: bool = False,
        use_phys_inp: bool = False,
        use_horizon_dec: bool = False,
        use_horizon_dec_v5: bool = False,
        use_het_cov: bool = False,
        directed_gconv: bool = False,
        uniform_moe_gate: bool = False,
    ):
        super().__init__()
        self.n_nodes = n_nodes
        self.seq_len = seq_len
        self.horizon = horizon
        self.rank = rank
        self.residual_base = residual_base
        self.min_var = min_var
        self.use_region = use_region
        self.n_regions = n_regions
        self.use_moe = use_moe
        self.multihop = multihop
        self.vel_pool = vel_pool
        self.use_st_interleave = use_st_interleave
        self.st_cheb_v5 = st_cheb_v5
        self.use_phys_inp = use_phys_inp
        self.use_horizon_dec = use_horizon_dec
        self.use_horizon_dec_v5 = use_horizon_dec_v5
        self.use_het_cov = use_het_cov
        self.directed_gconv = directed_gconv
        self.uniform_moe_gate = uniform_moe_gate
        self.last_aux_loss: torch.Tensor | None = None
        self.last_router_weights: torch.Tensor | None = None

        nb_index = None
        if static_adj is not None:
            k = max(1, min(attn_neighbours, n_nodes))
            nb_index = static_adj.topk(k, dim=-1).indices

        # Stage 1: Spatio-Temporal Feature Encoding
        self.inp = nn.Linear(4 if use_phys_inp else 1, channels)
        if use_st_interleave:
            self.site_emb = nn.Parameter(torch.randn(n_nodes, 16) * 0.05)
            self.site_proj = nn.Linear(16, channels, bias=False)
            self.register_buffer("st_ops", _build_st_static_ops(static_adj, n_nodes, v5_cheb=st_cheb_v5))
        else:
            self.site_emb = None
            self.site_proj = None
        self.tcn = GatedTCN(
            channels,
            dilations=tcn_dilations,
            dropout=dropout,
            use_st_interleave=use_st_interleave,
            st_cheb_v5=st_cheb_v5,
        )
        self.pool = nn.Linear(3 * channels if vel_pool else 2 * channels, channels)
        self.sattn = SpatialAttention(
            channels,
            heads=heads,
            dropout=dropout,
            nb_index=nb_index,
            n_nodes=n_nodes,
            topk=attn_neighbours,
        )

        # Stage 2: Dynamic Graph Reasoning (+ optional Region Macro-Graph & Dynamic MoE)
        if use_region:
            self.region_macro = RegionMacroGraph(
                channels=channels,
                n_nodes=n_nodes,
                n_regions=n_regions,
                dropout=dropout,
                region_assign=region_assign,
                region_adj=region_adj,
            )
            self.fuse_region = nn.Linear(2 * channels, channels)
            nn.init.zeros_(self.fuse_region.weight)
            nn.init.constant_(self.fuse_region.bias, -2.0)  # gentle start
        else:
            self.region_macro = None
            self.fuse_region = None

        if use_moe:
            self.stage2_moe = Stage2DynamicMoE(
                channels=channels,
                topk=topk,
                dropout=dropout,
                static_adj=static_adj,
                use_macro_ctx=use_region,
                multihop=multihop,
                directed_gconv=directed_gconv,
                uniform_gate=uniform_moe_gate,
            )
            self.gconv = None
        else:
            self.stage2_moe = None
            self.gconv = DynamicGraphConv(
                channels,
                topk=topk,
                dropout=dropout,
                static_adj=static_adj,
                multihop=multihop,
                directed=directed_gconv,
            )
        self.fuse = nn.Linear(2 * channels, channels)
        self.drop = nn.Dropout(dropout)

        # Stage 3: Low-Rank Joint Gaussian Decoder
        if use_horizon_dec_v5:
            self.mean_head = nn.Linear(channels, horizon)
            nn.init.zeros_(self.mean_head.weight)
            nn.init.zeros_(self.mean_head.bias)
            self.mean_dec = HorizonMeanDecoderV5(seq_len, horizon, channels, dropout=dropout)
        elif use_horizon_dec:
            self.mean_head = None
            self.mean_dec = HorizonMeanDecoder(seq_len, horizon, channels, dropout=dropout)
        else:
            self.mean_head = nn.Linear(channels, horizon)
            nn.init.zeros_(self.mean_head.weight)
            nn.init.zeros_(self.mean_head.bias)
            self.mean_dec = None

        init_var_bias = math.log(math.expm1(max(init_sigma ** 2, 1e-8)))
        if use_het_cov:
            self.cov_diag = nn.Sequential(
                nn.Linear(channels + 4, 24),
                nn.GELU(),
                nn.Linear(24, horizon),
            )
            self.corr_gate = nn.Sequential(
                nn.Linear(channels + 4, 16),
                nn.GELU(),
                nn.Linear(16, horizon),
            )
            nn.init.zeros_(self.cov_diag[-1].weight)
            nn.init.constant_(self.cov_diag[-1].bias, init_var_bias)
            nn.init.zeros_(self.corr_gate[-1].weight)
            nn.init.constant_(self.corr_gate[-1].bias, -2.0)
        else:
            self.cov_diag = nn.Linear(channels, horizon)
            self.corr_gate = nn.Linear(channels, horizon)
            nn.init.zeros_(self.cov_diag.weight)
            nn.init.constant_(self.cov_diag.bias, init_var_bias)
            nn.init.zeros_(self.corr_gate.weight)
            nn.init.constant_(self.corr_gate.bias, -2.0)
        self.cov_modes = nn.Parameter(torch.randn(horizon, n_nodes, rank) * 0.02)

        # Optional runtime ablation flags (not stored in state_dict)
        # Supported keys: no_sattn, no_graph, zero_lowrank, gamma_const
        self.ablate: dict = {}

    def freeze_predictor_for_stage_b(self) -> tuple[int, int]:
        """Freeze backbone & mean head; keep only covariance head trainable."""
        n_train, n_frozen = 0, 0
        for name, param in self.named_parameters():
            keep = name.startswith(("cov_diag", "cov_modes", "corr_gate"))
            param.requires_grad_(keep)
            if keep:
                n_train += 1
            else:
                n_frozen += 1
        return n_train, n_frozen

    def unfreeze_all(self) -> None:
        for param in self.parameters():
            param.requires_grad_(True)

    def forward(self, x: torch.Tensor):
        # x: [B, T, N, 1]
        b, t, n, _ = x.shape
        x0 = x.permute(0, 2, 1, 3)                         # [B, N, T, 1]
        if self.use_phys_inp:
            dx = torch.zeros_like(x0)
            dx[:, :, 1:, :] = x0[:, :, 1:, :] - x0[:, :, :-1, :]
            d2x = torch.zeros_like(dx)
            d2x[:, :, 1:, :] = dx[:, :, 1:, :] - dx[:, :, :-1, :]
            x_sdev = x0 - x0.mean(dim=1, keepdim=True)
            h = self.inp(torch.cat([x0, dx, d2x, x_sdev], dim=-1))
        else:
            h = self.inp(x0)                               # [B, N, T, C]
        c = h.shape[-1]

        # Stage 1: Spatio-temporal gated dilated causal TCN + window summary + sparse attention
        if self.use_st_interleave:
            h = h + self.site_proj(self.site_emb)[None, :, None, :]
            e_src, e_dst = self.site_emb.chunk(2, dim=-1)
            scale = math.sqrt(e_src.shape[-1])
            a_dir_fwd = F.softmax(
                F.relu((e_src @ e_dst.transpose(0, 1)) / scale),
                dim=-1,
            )
            if self.st_cheb_v5:
                a_dir_rev = F.softmax(
                    F.relu((e_dst @ e_src.transpose(0, 1)) / scale),
                    dim=-1,
                )
                st_ops = torch.cat(
                    [self.st_ops, a_dir_fwd.unsqueeze(0), a_dir_rev.unsqueeze(0)], dim=0
                )
            else:
                st_ops = torch.cat([self.st_ops, a_dir_fwd.unsqueeze(0)], dim=0)
            ht = self.tcn(h.reshape(b * n, t, c).transpose(1, 2), st_ops=st_ops, n_nodes=n)
        else:
            ht = self.tcn(h.reshape(b * n, t, c).transpose(1, 2))
        ht = ht.transpose(1, 2).reshape(b, n, t, c)
        if self.vel_pool:
            vel = ht[..., -1, :] - ht[..., max(0, t - 5), :]
            hs = self.pool(torch.cat([ht[..., -1, :], ht.mean(dim=2), vel], dim=-1))
        else:
            hs = self.pool(torch.cat([ht[..., -1, :], ht.mean(dim=2)], dim=-1))
        if not self.ablate.get("no_sattn", False):
            hs = self.sattn(hs, dense=bool(self.ablate.get("dense_attn", False)))  # [B, N, C]

        # Stage 2: Optional Region Macro-Graph + Dynamic Graph / MoE + Gated Fusion
        self.last_aux_loss = None
        self.last_router_weights = None

        h_macro = None
        if self.region_macro is not None:
            h_macro, _ = self.region_macro(hs)  # [B, N, C]

        if self.ablate.get("no_graph", False):
            hg = torch.zeros_like(hs)
        elif self.stage2_moe is not None:
            hg, r_weights, aux_lb = self.stage2_moe(hs, ht, x, macro_node=h_macro)
            self.last_router_weights = r_weights
            self.last_aux_loss = aux_lb
        else:
            hg, _ = self.gconv(hs, static_only=bool(self.ablate.get("static_graph", False)))

        if self.ablate.get("add_fusion", False):
            hf = hs + hg
        else:
            gate = torch.sigmoid(self.fuse(torch.cat([hs, hg], dim=-1)))
            hf = hs + gate * hg                                # [B, N, C]

        if h_macro is not None and self.fuse_region is not None:
            gate_r = torch.sigmoid(self.fuse_region(torch.cat([hs, h_macro], dim=-1)))
            hf = hf + gate_r * h_macro
        hf = self.drop(hf)

        # Stage 3: Persistence-residual mean head + low-rank & diagonal covariance head
        if self.mean_dec is not None and self.mean_head is not None:
            mu = self.mean_dec(ht, hf) + self.mean_head(hf).transpose(1, 2)  # [B, H, N]
        elif self.mean_dec is not None:
            mu = self.mean_dec(ht, hf)                     # [B, H, N]
        else:
            mu = self.mean_head(hf).transpose(1, 2)        # [B, H, N]
        if self.residual_base:
            mu = mu + x[:, -1, :, 0].unsqueeze(1)

        if self.use_het_cov:
            drift_vec = _compute_causal_drift_vec(x)       # [B, N, 4]
            cov_in = torch.cat([hf, drift_vec], dim=-1)    # [B, N, C+4]
            d = F.softplus(self.cov_diag(cov_in)).transpose(1, 2) + self.min_var
            gate_in = torch.cat([hf.mean(dim=1), drift_vec.mean(dim=1)], dim=-1)
            gamma = torch.sigmoid(self.corr_gate(gate_in)) # [B, H]
        else:
            d = F.softplus(self.cov_diag(hf)).transpose(1, 2) + self.min_var
            gamma = torch.sigmoid(self.corr_gate(hf.mean(dim=1)))  # [B, H]
        if "gamma_const" in self.ablate:
            gamma = self.ablate["gamma_const"].to(gamma.device)[None, :].expand_as(gamma)
        u = gamma[:, :, None, None] * self.cov_modes[None]     # [B, H, N, R]
        if self.ablate.get("zero_lowrank", False):
            u = u * 0.0

        return mu, u, d


# Backward-compatible alias for legacy checkpoints/scripts
STONEPV = UDGCN


def marginal_variance(u: torch.Tensor, d: torch.Tensor) -> torch.Tensor:
    """Diagonal of Sigma = diag(d) + U U^T (per-site predictive variance)."""
    return d + (u * u).sum(dim=-1)


def fleet_variance(
    u: torch.Tensor, d: torch.Tensor, capacity: torch.Tensor
) -> torch.Tensor:
    """Exact O(N*R) variance of capacity-weighted aggregate fleet power.

    Parameters
    ----------
    u        : [B, H, N, R]
    d        : [B, H, N]
    capacity : [N] installed capacity in MW
    Returns
    -------
    var_fleet : [B, H] variance in MW^2
    """
    c = capacity.to(device=d.device, dtype=d.dtype)
    diag_term = (d * (c * c)[None, None, :]).sum(dim=-1)          # [B, H]
    uc = (u * c[None, None, :, None]).sum(dim=2)                  # [B, H, R]
    lowrank_term = (uc * uc).sum(dim=-1)                          # [B, H]
    return diag_term + lowrank_term

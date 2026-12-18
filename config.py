"""Default configuration for UDGCN training and evaluation.

Edit values here directly in PyCharm, or override them via CLI arguments
when running `train.py` or `test.py`.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent


@dataclass
class UDGCNConfig:
    # Dataset & paths
    region: str = "eastern"          # "eastern" (228 sites), "western" (195 sites), or "eastern_smoke"
    data_dir: str = ""               # Leave empty to auto-resolve to PROJECT_ROOT/data/<region>
    out_dir: str = ""                # Leave empty to auto-resolve to PROJECT_ROOT/runs/<region>

    # Window lengths (5-min resolution -> 16 steps = 80 min)
    seq_len: int = 16
    horizon: int = 16

    # Model architecture (paper Section 5.1 defaults; val-selected K_a: 8 East / 32 West)
    channels: int = 24
    rank: int = 4
    heads: int = 3
    topk: int = 8                    # Dynamic graph Top-K_g
    attn_neighbours: int = 8         # Sparse attention Top-K_a (recommended: 8 for eastern, 32 for western)
    dropout: float = 0.1
    residual_base: bool = True

    # v2/v3/v4/v5 architectural & training extensions
    use_region: bool = False
    n_regions: int = 12
    geo_weight: float = 0.5          # 0.0 = strictly training-split corr_pos only (zero GPS lat/lon)
    use_moe: bool = False
    moe_aux_weight: float = 0.01
    multihop: bool = False
    vel_pool: bool = False
    use_st_interleave: bool = False  # Interleaved STChebDirConv + compact site_emb inside GatedTCN
    st_cheb_v5: bool = False         # v5: 3x T-S-T-S-T-S Chebyshev [I, L_1, T_2] + dual-directed (c_mid=12)
    use_phys_inp: bool = False       # v5: causal 4-ch physical PV input [x, dx, d2x, x - mean_node(x)]
    use_horizon_dec: bool = False    # v4: stride-2 horizon-conditioned mean decoder
    use_horizon_dec_v5: bool = False # v5: FiLM Stage-2-modulated full-T=16 horizon decoder + mean_head skip
    use_het_cov: bool = False        # v5: Stage-B heteroscedastic MLP covariance head with causal drift_vec
    directed_gconv: bool = False     # Asymmetric/directed DynamicGraphConv (u_src @ u_dst^T)
    stage_a_loss: str = "diag_nll"   # "diag_nll" (v1/v2 default), "mse", "mae", or "huber"

    # Decoupled two-stage training (paper Section 4.4.1 & 5.1)
    stage: str = "both"              # "both", "a" (Stage A only), or "b" (Stage B only)
    epochs_a: int = 40               # Stage A max epochs (incl. MSE warm-up, with Early Stopping)
    mse_warmup_epochs: int = 3       # Stage A MSE warm-up epochs
    epochs_b: int = 20               # Stage B covariance-only max epochs (with Early Stopping)
    patience: int = 5                # Early stopping patience (0 = disable)
    batch_size: int = 64             # 64 is fast on GPU; use 16 for exact paper batch size
    lr: float = 1e-3
    weight_decay: float = 1e-4
    cov_l2: float = 1e-3             # Frobenius regularizer lambda_cov in Eq. (23)
    grad_clip: float = 1.0
    train_stride: int = 1            # >1 subsamples training windows for quicker debugging
    val_stride: int = 1
    max_train_windows: int = 0       # 0 = use all windows
    max_val_windows: int = 4000

    # Ablation switches (removal & replacement)
    no_sattn: bool = False
    no_graph: bool = False
    dense_attn: bool = False         # Replace Top-K sparse attention with standard dense attention
    static_graph: bool = False       # Replace dynamic graph with static correlation graph only
    add_fusion: bool = False         # Replace gated fusion with simple residual addition (hs + hg)
    random_region_partition: bool = False  # Iso-param ablation: random partition instead of spectral clustering
    uniform_moe_gate: bool = False         # Iso-param ablation: fixed uniform 1/4 MoE gate weights

    # Evaluation & calibration
    cal_mode: str = "daylight"       # "daylight" (Eq. 24 tau_day), "24h", or "none"
    day_threshold_mw: float = 0.5    # Active daytime station threshold (MW)

    # Runtime
    device: str = "auto"             # "auto" (cuda if available else cpu), "cuda", or "cpu"
    seed: int = 42

    def resolve_data_dir(self) -> Path:
        return Path(self.data_dir) if self.data_dir else PROJECT_ROOT / "data" / self.region

    def resolve_out_dir(self) -> Path:
        return Path(self.out_dir) if self.out_dir else PROJECT_ROOT / "runs" / self.region

    def to_dict(self) -> dict:
        return asdict(self)

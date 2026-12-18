"""Train and canonically evaluate UDGCN v5 (Strict Fairness Protocol).

Implements the fairness-cleared UDGCN v5 specification (#53 / #54):
  1. Causal 4-ch physical PV input [x, dx, d2x, x - mean_node(x)] (backward diffs only)
  2. Full T-S-T-S-T-S interleaved rescaled orthogonal Chebyshev [I, L_1, T_2(-A_sym)]
     + dual-directed adaptive advection [A_dir_fwd, A_dir_rev] (c_mid=12, 5 ops)
  3. Stability fixes: moe_aux_weight=1e-5, lr=1e-3, non-negative DynamicGraphConv.alpha
  4. Stage-2 FiLM-modulated full-T=16 HorizonMeanDecoderV5 + direct Stage-2 mean_head skip
  5. Stage-B heteroscedastic MLP covariance head fed by [hf, causal drift_vec]
  6. Uniform East & West config (Ka=12, geo_weight=0.0, pure 24h MSE Stage A,
     val_mse ES, <= 90,000 params on BOTH East & West).
"""
from __future__ import annotations

import argparse
import gc
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from src.data import FastTensorLoader, build_region_clusters, load_split, train_segment_correlation
from src.losses import gaussian_nll
from src.metrics import Z90, crps_gaussian_torch
from src.model import UDGCN, fleet_variance, marginal_variance

V5_UNIFORM_CFG = {
    "channels": 32,
    "heads": 4,
    "attn_neighbours": 12,
    "topk": 8,
    "n_regions": 12,
    "geo_weight": 0.0,
    "rank": 4,
    "use_region": True,
    "use_moe": True,
    "moe_aux_weight": 1e-5,
    "multihop": True,
    "vel_pool": True,
    "use_st_interleave": True,
    "st_cheb_v5": True,
    "use_phys_inp": True,
    "use_horizon_dec_v5": True,
    "use_het_cov": True,
    "directed_gconv": True,
    "stage_a_loss": "mse",
    "lr": 1e-3,
    "epochs_a": 40,
    "epochs_b": 20,
    "patience": 5,
    "batch_size": 64,
    "train_stride": 4,
    "max_val_windows": 4000,
    "seed": 42,
}

PARAM_BUDGET = 90_000
PVEDA_VAL_MSE = {"eastern": 0.001789, "western": 0.001505}


def load_model_from_dir(out_dir: Path, device: torch.device) -> tuple[UDGCN, dict]:
    ckpt = torch.load(out_dir / "best.pt", map_location=device, weights_only=False)
    cfg = ckpt.get("config", {})
    corr = ckpt["corr"]
    static_adj = torch.from_numpy(np.clip(corr, 0.0, None)).float()
    static_adj.fill_diagonal_(0.0)

    use_region = bool(cfg.get("use_region", False))
    n_regions = int(cfg.get("n_regions", 12))
    region_assign_t = None
    region_adj_t = None
    if use_region:
        rc = np.load(out_dir / "region_clusters.npz")
        region_assign_t = torch.from_numpy(rc["assign"]).long()
        region_adj_t = torch.from_numpy(rc["region_adj"]).float()

    model = UDGCN(
        n_nodes=int(ckpt["n_nodes"]),
        seq_len=int(cfg.get("seq_len", 16)),
        horizon=int(cfg.get("horizon", 16)),
        channels=int(cfg.get("channels", 32)),
        rank=int(cfg.get("rank", 4)),
        heads=int(cfg.get("heads", 4)),
        topk=int(cfg.get("topk", 8)),
        attn_neighbours=int(cfg.get("attn_neighbours", 12)),
        dropout=float(cfg.get("dropout", 0.1)),
        static_adj=static_adj,
        residual_base=bool(cfg.get("residual_base", True)),
        use_region=use_region,
        n_regions=n_regions,
        region_assign=region_assign_t,
        region_adj=region_adj_t,
        use_moe=bool(cfg.get("use_moe", False)),
        multihop=bool(cfg.get("multihop", False)),
        vel_pool=bool(cfg.get("vel_pool", False)),
        use_st_interleave=bool(cfg.get("use_st_interleave", False)),
        st_cheb_v5=bool(cfg.get("st_cheb_v5", False)),
        use_phys_inp=bool(cfg.get("use_phys_inp", False)),
        use_horizon_dec=bool(cfg.get("use_horizon_dec", False)),
        use_horizon_dec_v5=bool(cfg.get("use_horizon_dec_v5", False)),
        use_het_cov=bool(cfg.get("use_het_cov", False)),
        directed_gconv=bool(cfg.get("directed_gconv", False)),
        uniform_moe_gate=bool(cfg.get("uniform_moe_gate", False)),
    ).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    return model, cfg


def smoke_test(device: torch.device) -> None:
    """Verify v1/v4 backward-compat, param budget <= 90K, full t=0..15 causality,
    zero-init persistence residual, and exact Stage-B freeze (mu diff == 0.0 after step)."""
    print("\n" + "=" * 72, flush=True)
    print("[SMOKE TEST] UDGCN v5 architecture, causality, Stage-B freeze & budget", flush=True)
    print("=" * 72, flush=True)

    # 1. Backward-compat checkpoint loads (v1 & v4)
    for tag, rel in [("v1", "eastern"), ("v4", "eastern_v4_fair")]:
        ck_dir = ROOT / "runs" / rel
        if (ck_dir / "best.pt").exists():
            m_old, _ = load_model_from_dir(ck_dir, device)
            print(f"  [OK] {tag} backward-compat load: {rel}/best.pt ({sum(p.numel() for p in m_old.parameters()):,} params)", flush=True)
            del m_old

    # 2. Full East & West v5 verification
    for reg in ("eastern", "western"):
        npz_path = ROOT / "data" / reg / "dataset.npz"
        tr = load_split(npz_path, "train", 16, 16)
        n_nodes = tr.data.shape[1]
        corr = train_segment_correlation(tr)
        static_adj = torch.from_numpy(np.clip(corr, 0.0, None)).float()
        static_adj.fill_diagonal_(0.0)
        r_assign, r_adj = build_region_clusters(
            tr, corr, n_regions=V5_UNIFORM_CFG["n_regions"], geo_weight=0.0, seed=42
        )

        model = UDGCN(
            n_nodes=n_nodes,
            seq_len=16,
            horizon=16,
            channels=V5_UNIFORM_CFG["channels"],
            rank=V5_UNIFORM_CFG["rank"],
            heads=V5_UNIFORM_CFG["heads"],
            topk=V5_UNIFORM_CFG["topk"],
            attn_neighbours=V5_UNIFORM_CFG["attn_neighbours"],
            dropout=0.1,
            static_adj=static_adj,
            residual_base=True,
            use_region=True,
            n_regions=V5_UNIFORM_CFG["n_regions"],
            region_assign=torch.from_numpy(r_assign).long(),
            region_adj=torch.from_numpy(r_adj).float(),
            use_moe=True,
            multihop=True,
            vel_pool=True,
            use_st_interleave=True,
            st_cheb_v5=True,
            use_phys_inp=True,
            use_horizon_dec_v5=True,
            use_het_cov=True,
            directed_gconv=True,
        ).to(device)

        n_params = sum(p.numel() for p in model.parameters())
        assert n_params <= PARAM_BUDGET, f"{reg} params {n_params} > {PARAM_BUDGET}!"

        # Check Chebyshev T_2 operator spectrum bounded in [-1, 1]
        eig_t2 = torch.linalg.eigvalsh(model.st_ops[2].cpu())
        assert eig_t2.min().item() >= -1.01 and eig_t2.max().item() <= 1.01, f"T2 eig out of [-1,1]: {eig_t2.min()},{eig_t2.max()}"

        # Persistence-residual zero-init check
        model.eval()
        torch.manual_seed(42)
        x = torch.rand(4, 16, n_nodes, 1, device=device)
        y = torch.rand(4, 16, n_nodes, device=device)
        with torch.no_grad():
            mu0, u0, d0 = model(x)
            assert mu0.shape == (4, 16, n_nodes)
            assert u0.shape == (4, 16, n_nodes, 4)
            assert d0.shape == (4, 16, n_nodes)
            persist = x[:, -1, :, 0].unsqueeze(1).expand_as(mu0)
            init_diff = (mu0 - persist).abs().max().item()
            assert init_diff < 1e-6, f"Zero-init persistence residual failed: {init_diff}"

            # Full strict causality check across ALL t=0..15 in phys_inp + T-S-T-S-T-S
            def _encode_ht(xin: torch.Tensor) -> torch.Tensor:
                x0 = xin.permute(0, 2, 1, 3)
                dx = torch.zeros_like(x0)
                dx[:, :, 1:, :] = x0[:, :, 1:, :] - x0[:, :, :-1, :]
                d2x = torch.zeros_like(dx)
                d2x[:, :, 1:, :] = dx[:, :, 1:, :] - dx[:, :, :-1, :]
                xs = x0 - x0.mean(dim=1, keepdim=True)
                h = model.inp(torch.cat([x0, dx, d2x, xs], dim=-1))
                h = h + model.site_proj(model.site_emb)[None, :, None, :]
                e_src, e_dst = model.site_emb.chunk(2, dim=-1)
                sc = e_src.shape[-1] ** 0.5
                af = torch.softmax(torch.relu((e_src @ e_dst.transpose(0, 1)) / sc), dim=-1)
                ar = torch.softmax(torch.relu((e_dst @ e_src.transpose(0, 1)) / sc), dim=-1)
                ops = torch.cat([model.st_ops, af.unsqueeze(0), ar.unsqueeze(0)], dim=0)
                return model.tcn(h.reshape(4 * n_nodes, 16, 32).transpose(1, 2), st_ops=ops, n_nodes=n_nodes)

            ht_base = _encode_ht(x)
            max_causal_diff = 0.0
            for k in range(1, 16):
                x_pert = x.clone()
                x_pert[:, k:, :, :] = 1.0 - x_pert[:, k:, :, :]
                ht_p = _encode_ht(x_pert)
                diff_k = (ht_base[:, :, :k] - ht_p[:, :, :k]).abs().max().item()
                max_causal_diff = max(max_causal_diff, diff_k)
            assert max_causal_diff < 1e-5, f"Causality violation across t=0..15: {max_causal_diff}"

        # Stage A forward/backward + 1 optimizer step (so mu != persistence before Stage B test)
        model.train()
        opt_a = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
        mu, u, d = model(x)
        loss_a = torch.mean((mu - y) ** 2) + 1e-5 * model.last_aux_loss
        loss_a.backward()
        for name, p in model.named_parameters():
            if name.startswith(("cov_diag", "cov_modes", "corr_gate")):
                continue
            assert p.grad is not None and torch.isfinite(p.grad).all(), f"Bad Stage-A grad on {name}"
        opt_a.step()
        opt_a.zero_grad(set_to_none=True)

        # Stage B exact freeze verification: mu diff == 0.0 BEFORE vs AFTER a real Stage-B AdamW step!
        model.eval()
        with torch.no_grad():
            mu_before, u_before, d_before = model(x)

        n_tr, n_fr = model.freeze_predictor_for_stage_b()
        trainable_names = [n for n, p in model.named_parameters() if p.requires_grad]
        assert all(n.startswith(("cov_diag", "cov_modes", "corr_gate")) for n in trainable_names), trainable_names
        assert len(trainable_names) == 9, f"Expected 9 Stage-B tensors, got {trainable_names}"

        model.train()
        opt_b = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-3, weight_decay=1e-4)
        mu_b, u_b, d_b = model(x)
        loss_b = gaussian_nll(y, mu_b, u_b, d_b)
        loss_b.backward()
        for n, p in model.named_parameters():
            if n in trainable_names:
                assert p.grad is not None and torch.isfinite(p.grad).all(), f"Bad Stage-B grad on {n}"
            else:
                assert p.grad is None, f"Frozen param {n} received gradient in Stage B!"
        opt_b.step()

        model.eval()
        with torch.no_grad():
            mu_after, u_after, d_after = model(x)
        mu_freeze_diff = (mu_after - mu_before).abs().max().item()
        d_step_diff = (d_after - d_before).abs().max().item()
        assert mu_freeze_diff == 0.0, f"Stage-B freeze broken! mu diff={mu_freeze_diff}"
        assert d_step_diff > 0.0, "Stage-B cov_diag did not update!"

        print(
            f"  [OK] {reg:7s} (N={n_nodes}): params={n_params:,d} (<= {PARAM_BUDGET:,d}, "
            f"margin={PARAM_BUDGET - n_params:,d}) | T2_eig=[{eig_t2.min():.2f},{eig_t2.max():.2f}] | "
            f"init_diff={init_diff:.2e} | causal_t0_15={max_causal_diff:.2e} | "
            f"StageB mu_diff={mu_freeze_diff:.1e} ({n_tr} train / {n_fr} frozen)",
            flush=True,
        )
        del model
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()


@torch.no_grad()
def bench_isolated(model: UDGCN, x_bench: torch.Tensor, device: torch.device) -> tuple[int, float, float]:
    params = sum(p.numel() for p in model.parameters())
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    for _ in range(5):
        _ = model(x_bench)
    if device.type == "cuda":
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats(device)
    t0 = time.perf_counter()
    n_rep = 30
    for _ in range(n_rep):
        _ = model(x_bench)
    if device.type == "cuda":
        torch.cuda.synchronize()
        peak_mb = torch.cuda.max_memory_allocated(device) / (1024.0 ** 2)
    else:
        peak_mb = 0.0
    ms = 1000.0 * (time.perf_counter() - t0) / n_rep
    return int(params), round(ms, 2), round(peak_mb, 1)


@torch.no_grad()
def canonical_evaluate_v5(region: str, out_dir: Path, device: torch.device) -> dict:
    """Exact canonical Elsevier evaluation + isolated Peak_VRAM_MB + unified solar-active Corr_Alignment_r."""
    npz_path = ROOT / "data" / region / "dataset.npz"
    va = load_split(npz_path, "val", 16, 16)
    te = load_split(npz_path, "test", 16, 16)

    # 1. Isolated Peak_VRAM_MB & latency BEFORE DataLoaders touch GPU
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    model, cfg = load_model_from_dir(out_dir, device)
    x_bench_np = np.stack([te.data[int(te.idx[i]) - 15 : int(te.idx[i]) + 1] for i in range(64)], axis=0)
    x_bench = torch.from_numpy(np.ascontiguousarray(x_bench_np, dtype=np.float32)).unsqueeze(-1).to(device)
    n_params, infer_ms, peak_vram_mb = bench_isolated(model, x_bench, device)
    del x_bench
    if device.type == "cuda":
        torch.cuda.empty_cache()

    train_sec_info = {}
    hist_path = out_dir / "history.json"
    if hist_path.exists():
        hist = json.loads(hist_path.read_text(encoding="utf-8"))
        sec_a = [r["sec"] for r in hist if r.get("stage") == "A"]
        sec_b = [r["sec"] for r in hist if r.get("stage") == "B"]
        all_sec = sec_a + sec_b
        best_a = [r for r in hist if r.get("stage") == "A" and r.get("best")]
        best_b = [r for r in hist if r.get("stage") == "B" and r.get("best")]
        best_val_mse = round(best_a[-1]["val_mse"], 6) if best_a else None
        train_sec_info = {
            "Train_sec_per_epoch": round(float(np.mean(all_sec)), 2) if all_sec else 0.0,
            "StageA_sec_per_epoch": round(float(np.mean(sec_a)), 2) if sec_a else 0.0,
            "StageA_epochs": len(sec_a),
            "StageA_best_epoch": best_a[-1]["epoch"] if best_a else None,
            "StageA_best_val_mse": best_val_mse,
            "StageA_beats_PVEDA_val_mse": (best_val_mse < PVEDA_VAL_MSE[region]) if (best_val_mse is not None and region in PVEDA_VAL_MSE) else None,
            "StageA_best_val_day_mae": round(best_a[-1]["day_mae_mw"], 4) if best_a else None,
            "StageB_sec_per_epoch": round(float(np.mean(sec_b)), 2) if sec_b else 0.0,
            "StageB_epochs": len(sec_b),
            "StageB_best_epoch": best_b[-1]["epoch"] if best_b else None,
            "StageB_best_val_nll": round(best_b[-1]["joint_nll"], 2) if best_b else None,
        }

    va_loader = FastTensorLoader(va, 128, device, shuffle=False)
    te_loader = FastTensorLoader(te, 128, device, shuffle=False)
    cap_d = torch.from_numpy(te.capacity).to(device=device, dtype=torch.float64)
    n_sites = te.capacity.shape[0]
    total_cap = float(te.capacity.sum())
    fleet_thresh = 0.01 * total_cap

    # 2. Exact 90th-pct active-daylight tau_day over ALL 10,512 val windows
    ratios_all = []
    fl_ratios = []
    for x, y in va_loader:
        mu, u, d = model(x)
        mu_c = mu.clamp(0.0, 1.0)
        sig = marginal_variance(u, d).clamp_min(1e-12).sqrt()
        y_mw = y.double() * cap_d[None, None, :]
        dm = y_mw > 0.5
        if dm.any():
            ratios_all.append(((y - mu_c).abs() / sig)[dm].cpu())
        y_fl = y_mw.sum(dim=-1)
        mu_fl = (mu_c.double() * cap_d[None, None, :]).sum(dim=-1)
        sig_fl = fleet_variance(u.double(), d.double(), cap_d).clamp_min(1e-12).sqrt()
        fm = y_fl > fleet_thresh
        if fm.any():
            fl_ratios.append(((y_fl - mu_fl).abs() / sig_fl)[fm].cpu())
    tau_day = float(np.quantile(torch.cat(ratios_all).numpy(), 0.90)) / Z90 if ratios_all else 1.0
    tau_fleet = float(np.quantile(torch.cat(fl_ratios).numpy(), 0.90)) / Z90 if fl_ratios else tau_day

    # 3. Physical regimes & unified solar-active mask
    y_norm_te = te.data[te.idx[:, None] + np.arange(1, 17)[None, :]]
    y_mw_te = y_norm_te.astype(np.float64) * te.capacity[None, None, :]
    solar_mask = (y_mw_te > 0.05).any(axis=(1, 2))
    y_fl_all = y_mw_te.sum(axis=-1) / total_cap
    active_win = y_fl_all.mean(axis=-1) > 0.01
    vol_fl = np.std(np.diff(y_fl_all, axis=1), axis=1)
    q50 = float(np.quantile(vol_fl[active_win], 0.50))
    q75 = float(np.quantile(vol_fl[active_win], 0.75))
    clear_mask = active_win & (vol_fl <= q50)
    ramp_mask = active_win & (vol_fl >= q75)

    solar_t = torch.from_numpy(solar_mask).to(device)
    clear_t = torch.from_numpy(clear_mask).to(device)
    ramp_t = torch.from_numpy(ramp_mask).to(device)
    del y_norm_te, y_mw_te

    # 4. Full test-set pass
    horizons = {"H4": [3], "H8": [7], "H16": [15], "ALL": list(range(16))}
    acc = {
        hk: {"n": 0, "sae": 0.0, "sse": 0.0, "mape": 0.0, "crps": 0.0, "cov": 0.0, "mpiw": 0.0, "pinaw": 0.0, "wink": 0.0}
        for hk in horizons
    }
    reg_acc = {
        rn: {"n": 0, "sae": 0.0, "sse": 0.0, "crps": 0.0, "cov": 0.0, "mpiw": 0.0, "wink": 0.0}
        for rn in ("Clear", "CloudRamp")
    }

    fleet_sae = fleet_crps = fleet_cov = fleet_mpiw = fleet_wink = 0.0
    fleet_tf_crps = fleet_tf_cov = fleet_tf_mpiw = fleet_tf_wink = 0.0
    fleet_n = 0
    nll_weighted_sum = 0.0
    nll_total_samples = 0

    sum_e = torch.zeros(n_sites, dtype=torch.float64, device=device)
    gram_e = torch.zeros(n_sites, n_sites, dtype=torch.float64, device=device)
    c_sum = torch.zeros(n_sites, n_sites, dtype=torch.float64, device=device)
    v_sum = torch.zeros(n_sites, dtype=torch.float64, device=device)
    n_err = 0

    sum_e24 = torch.zeros(n_sites, dtype=torch.float64, device=device)
    gram_e24 = torch.zeros(n_sites, n_sites, dtype=torch.float64, device=device)
    c_sum24 = torch.zeros(n_sites, n_sites, dtype=torch.float64, device=device)
    v_sum24 = torch.zeros(n_sites, dtype=torch.float64, device=device)
    n_err24 = 0

    router_clear_sum = np.zeros(4, dtype=np.float64)
    router_clear_cnt = 0
    router_ramp_sum = np.zeros(4, dtype=np.float64)
    router_ramp_cnt = 0
    router_all_sum = np.zeros(4, dtype=np.float64)
    router_all_cnt = 0

    win_offset = 0
    for x, y in te_loader:
        bsz = x.shape[0]
        mu, u, d = model(x)
        mu_c = mu.clamp(0.0, 1.0)
        u_cal = u * tau_day
        d_cal = d * (tau_day ** 2)

        nll_weighted_sum += float(gaussian_nll(y, mu_c, u_cal, d_cal).item()) * bsz
        nll_total_samples += bsz

        sig = marginal_variance(u_cal, d_cal).clamp_min(1e-12).sqrt()
        lo = (mu_c - Z90 * sig).clamp_min(0.0)
        hi = (mu_c + Z90 * sig).clamp_max(1.05)

        y_mw = y.double() * cap_d[None, None, :]
        mu_mw = mu_c.double() * cap_d[None, None, :]
        lo_mw = lo.double() * cap_d[None, None, :]
        hi_mw = hi.double() * cap_d[None, None, :]
        dm = y_mw > 0.5

        width_mw = hi_mw - lo_mw
        pinaw_el = (hi - lo).double() * 100.0
        wink_mw = width_mw + 20.0 * ((lo_mw - y_mw).clamp_min(0.0) + (y_mw - hi_mw).clamp_min(0.0))
        cov_el = ((y >= lo) & (y <= hi)).double()
        err_mw = (mu_mw - y_mw).abs()
        crps_el = crps_gaussian_torch(y, mu_c, sig).double()

        for hk, h_idx in horizons.items():
            m = dm[:, h_idx, :]
            if m.any():
                a = acc[hk]
                a["n"] += int(m.sum().item())
                a["sae"] += float(err_mw[:, h_idx, :][m].sum().item())
                a["sse"] += float((err_mw[:, h_idx, :][m] ** 2).sum().item())
                a["mape"] += float((100.0 * err_mw[:, h_idx, :][m] / y_mw[:, h_idx, :][m]).sum().item())
                a["crps"] += float(crps_el[:, h_idx, :][m].sum().item())
                a["cov"] += float(cov_el[:, h_idx, :][m].sum().item())
                a["mpiw"] += float(width_mw[:, h_idx, :][m].sum().item())
                a["pinaw"] += float(pinaw_el[:, h_idx, :][m].sum().item())
                a["wink"] += float(wink_mw[:, h_idx, :][m].sum().item())

        y_fl = y_mw.sum(dim=-1)
        mu_fl = mu_mw.sum(dim=-1)
        sig_fl = fleet_variance(u_cal.double(), d_cal.double(), cap_d).clamp_min(1e-12).sqrt()
        fm = y_fl > fleet_thresh
        if fm.any():
            fleet_n += int(fm.sum().item())
            fleet_sae += float((mu_fl[fm] - y_fl[fm]).abs().sum().item())
            fleet_crps += float(crps_gaussian_torch(y_fl[fm], mu_fl[fm], sig_fl[fm]).sum().item())
            lo_f = (mu_fl[fm] - Z90 * sig_fl[fm]).clamp_min(0.0)
            hi_f = (mu_fl[fm] + Z90 * sig_fl[fm]).clamp_max(1.05 * total_cap)
            wf = hi_f - lo_f
            fleet_cov += float(((y_fl[fm] >= lo_f) & (y_fl[fm] <= hi_f)).double().sum().item())
            fleet_mpiw += float(wf.sum().item())
            fleet_wink += float((wf + 20.0 * ((lo_f - y_fl[fm]).clamp_min(0.0) + (y_fl[fm] - hi_f).clamp_min(0.0))).sum().item())

            sig_fl_tf = fleet_variance((u * tau_fleet).double(), (d * (tau_fleet ** 2)).double(), cap_d).clamp_min(1e-12).sqrt()
            lo_tf = (mu_fl[fm] - Z90 * sig_fl_tf[fm]).clamp_min(0.0)
            hi_tf = (mu_fl[fm] + Z90 * sig_fl_tf[fm]).clamp_max(1.05 * total_cap)
            wtf = hi_tf - lo_tf
            fleet_tf_crps += float(crps_gaussian_torch(y_fl[fm], mu_fl[fm], sig_fl_tf[fm]).sum().item())
            fleet_tf_cov += float(((y_fl[fm] >= lo_tf) & (y_fl[fm] <= hi_tf)).double().sum().item())
            fleet_tf_mpiw += float(wtf.sum().item())
            fleet_tf_wink += float((wtf + 20.0 * ((lo_tf - y_fl[fm]).clamp_min(0.0) + (y_fl[fm] - hi_tf).clamp_min(0.0))).sum().item())

        sm = solar_t[win_offset : win_offset + bsz]
        if sm.any():
            ef = (y[sm] - mu_c[sm]).double().reshape(-1, n_sites)
            sum_e += ef.sum(0)
            gram_e += ef.T @ ef
            n_err += ef.shape[0]
            ud = u_cal[sm].double().reshape(-1, n_sites, u_cal.shape[-1])
            dd = d_cal[sm].double().reshape(-1, n_sites)
            c_sum += torch.einsum("knr,kmr->nm", ud, ud)
            c_sum.diagonal().add_(dd.sum(0))
            v_sum += dd.sum(0) + (ud * ud).sum(dim=(0, 2))

        ef24 = (y - mu_c).double().reshape(-1, n_sites)
        sum_e24 += ef24.sum(0)
        gram_e24 += ef24.T @ ef24
        n_err24 += ef24.shape[0]
        ud24 = u_cal.double().reshape(-1, n_sites, u_cal.shape[-1])
        dd24 = d_cal.double().reshape(-1, n_sites)
        c_sum24 += torch.einsum("knr,kmr->nm", ud24, ud24)
        c_sum24.diagonal().add_(dd24.sum(0))
        v_sum24 += dd24.sum(0) + (ud24 * ud24).sum(dim=(0, 2))

        w_clear = clear_t[win_offset : win_offset + bsz]
        w_ramp = ramp_t[win_offset : win_offset + bsz]
        for rn, w_sel in (("Clear", w_clear), ("CloudRamp", w_ramp)):
            if w_sel.any():
                dm_r = dm & w_sel[:, None, None]
                if dm_r.any():
                    ra = reg_acc[rn]
                    ra["n"] += int(dm_r.sum().item())
                    ra["sae"] += float(err_mw[dm_r].sum().item())
                    ra["sse"] += float((err_mw[dm_r] ** 2).sum().item())
                    ra["crps"] += float(crps_el[dm_r].sum().item())
                    ra["cov"] += float(cov_el[dm_r].sum().item())
                    ra["mpiw"] += float(width_mw[dm_r].sum().item())
                    ra["wink"] += float(wink_mw[dm_r].sum().item())

        if model.last_router_weights is not None:
            rw = model.last_router_weights.mean(dim=1).double()
            w_act = torch.from_numpy(active_win[win_offset : win_offset + bsz]).to(device)
            if w_act.any():
                router_all_sum += rw[w_act].sum(dim=0).cpu().numpy()
                router_all_cnt += int(w_act.sum().item())
            if w_clear.any():
                router_clear_sum += rw[w_clear].sum(dim=0).cpu().numpy()
                router_clear_cnt += int(w_clear.sum().item())
            if w_ramp.any():
                router_ramp_sum += rw[w_ramp].sum(dim=0).cpu().numpy()
                router_ramp_cnt += int(w_ramp.sum().item())

        win_offset += bsz

    def _finalize_corr(cs, vs, se, ge, ne):
        if ne <= 1:
            return 0.0
        sp = vs.clamp_min(1e-12).sqrt()
        rp = (cs / torch.outer(sp, sp)).cpu().numpy()
        np.fill_diagonal(rp, 0.0)
        me = se / max(ne, 1)
        ce = ge / max(ne, 1) - torch.outer(me, me)
        std_e = ce.diagonal().clamp_min(1e-12).sqrt()
        re = (ce / torch.outer(std_e, std_e)).cpu().numpy()
        np.fill_diagonal(re, 0.0)
        off = ~np.eye(n_sites, dtype=bool)
        po, eo = rp[off], re[off]
        if np.std(po) > 1e-12 and np.std(eo) > 1e-12:
            return float(np.corrcoef(po, eo)[0, 1])
        return 0.0

    corr_r_solar = _finalize_corr(c_sum, v_sum, sum_e, gram_e, n_err)
    corr_r_24h = _finalize_corr(c_sum24, v_sum24, sum_e24, gram_e24, n_err24)

    router_stats = None
    if router_all_cnt > 0:
        router_stats = {
            "all": [round(float(v), 4) for v in (router_all_sum / router_all_cnt)],
            "clear": [round(float(v), 4) for v in (router_clear_sum / max(router_clear_cnt, 1))],
            "ramp": [round(float(v), 4) for v in (router_ramp_sum / max(router_ramp_cnt, 1))],
            "experts": ["E0_Static", "E1_DynLocal", "E2_DynWide", "E3_RampFFN"],
        }

    def finalize_h(a: dict) -> dict:
        n = max(a["n"], 1)
        return {
            "MAE": round(a["sae"] / n, 4),
            "RMSE": round(float(np.sqrt(a["sse"] / n)), 4),
            "MAPE": round(a["mape"] / n, 2),
            "CRPS": round(a["crps"] / n, 5),
            "PICP90": round(100.0 * a["cov"] / n, 2),
            "MPIW_MW": round(a["mpiw"] / n, 4),
            "PINAW_pct": round(a["pinaw"] / n, 2),
            "Winkler90_MW": round(a["wink"] / n, 4),
        }

    def finalize_reg(a: dict) -> dict:
        n = max(a["n"], 1)
        return {
            "MAE": round(a["sae"] / n, 4),
            "RMSE": round(float(np.sqrt(a["sse"] / n)), 4),
            "CRPS": round(a["crps"] / n, 5),
            "PICP90": round(100.0 * a["cov"] / n, 2),
            "MPIW_MW": round(a["mpiw"] / n, 4),
            "Winkler90_MW": round(a["wink"] / n, 4),
        }

    fn = max(fleet_n, 1)
    res = {
        "region": region,
        "tag": "v5_fair",
        "label": "UDGCN v5 (Fair MSE + PhysInp + ChebV5 + FiLMDecV5 + HetCov)",
        "config": cfg,
        "efficiency": {
            "Params": n_params,
            "Infer_ms_per_batch64": infer_ms,
            "Peak_VRAM_MB": peak_vram_mb,
            **train_sec_info,
        },
        "tau_day": round(tau_day, 5),
        "tau_fleet": round(tau_fleet, 5),
        "horizons": {hk: finalize_h(acc[hk]) for hk in horizons},
        "fleet": {
            "Fleet_MAE_MW": round(fleet_sae / fn, 2),
            "Fleet_CRPS_MW": round(fleet_crps / fn, 2),
            "Fleet_PICP90_pct": round(100.0 * fleet_cov / fn, 2),
            "Fleet_MPIW_MW": round(fleet_mpiw / fn, 2),
            "Fleet_Winkler90_MW": round(fleet_wink / fn, 2),
            "Joint_NLL_nats": round(nll_weighted_sum / max(nll_total_samples, 1), 2),
            "Corr_Alignment_r": round(corr_r_solar, 4),
            "Corr_Alignment_r_24h": round(corr_r_24h, 4),
            "tau_fleet_PICP90_pct": round(100.0 * fleet_tf_cov / fn, 2),
            "tau_fleet_Winkler90_MW": round(fleet_tf_wink / fn, 2),
        },
        "regimes": {rn: finalize_reg(reg_acc[rn]) for rn in ("Clear", "CloudRamp")},
        "router": router_stats,
    }
    del model, va_loader, te_loader
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return res


def train_region(region: str, out_dir: Path) -> None:
    cmd = [
        sys.executable,
        str(ROOT / "train.py"),
        "--region", region,
        "--out-dir", str(out_dir),
        "--stage", "both",
        "--stage-a-loss", str(V5_UNIFORM_CFG["stage_a_loss"]),
        "--epochs-a", str(V5_UNIFORM_CFG["epochs_a"]),
        "--epochs-b", str(V5_UNIFORM_CFG["epochs_b"]),
        "--patience", str(V5_UNIFORM_CFG["patience"]),
        "--batch-size", str(V5_UNIFORM_CFG["batch_size"]),
        "--lr", str(V5_UNIFORM_CFG["lr"]),
        "--channels", str(V5_UNIFORM_CFG["channels"]),
        "--heads", str(V5_UNIFORM_CFG["heads"]),
        "--rank", str(V5_UNIFORM_CFG["rank"]),
        "--topk", str(V5_UNIFORM_CFG["topk"]),
        "--attn-neighbours", str(V5_UNIFORM_CFG["attn_neighbours"]),
        "--train-stride", str(V5_UNIFORM_CFG["train_stride"]),
        "--max-val-windows", str(V5_UNIFORM_CFG["max_val_windows"]),
        "--seed", str(V5_UNIFORM_CFG["seed"]),
        "--use-region",
        "--n-regions", str(V5_UNIFORM_CFG["n_regions"]),
        "--geo-weight", str(V5_UNIFORM_CFG["geo_weight"]),
        "--use-moe",
        "--moe-aux-weight", str(V5_UNIFORM_CFG["moe_aux_weight"]),
        "--multihop",
        "--vel-pool",
        "--use-st-interleave",
        "--st-cheb-v5",
        "--use-phys-inp",
        "--use-horizon-dec-v5",
        "--use-het-cov",
        "--directed-gconv",
    ]
    print(f"\n{'#' * 80}\n[TRAIN UDGCN v5 FAIR] region={region} -> {out_dir}\n{'#' * 80}", flush=True)
    t0 = time.time()
    subprocess.run(cmd, cwd=str(ROOT), check=True)
    print(f"[DONE TRAIN] {region} in {time.time() - t0:.1f}s", flush=True)


def main() -> None:
    p = argparse.ArgumentParser(description="Smoke-test, train, and canonically evaluate UDGCN v5.")
    p.add_argument("--smoke-only", action="store_true")
    p.add_argument("--eval-only", action="store_true")
    p.add_argument("--regions", nargs="+", default=["eastern", "western"])
    args = p.parse_args()

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[UDGCN v5 Runner] device={dev}", flush=True)

    smoke_test(dev)
    if args.smoke_only:
        print("\n[SMOKE TEST PASSED]", flush=True)
        return

    results = []
    for reg in args.regions:
        od = ROOT / "runs" / f"{reg}_v5_fair"
        if not args.eval_only:
            train_region(reg, od)
        r = canonical_evaluate_v5(reg, od, dev)
        results.append(r)
        ef, h, fl, rg = r["efficiency"], r["horizons"], r["fleet"], r["regimes"]
        val_check = (
            f"val_mse={ef.get('StageA_best_val_mse')} vs PV-EDA {PVEDA_VAL_MSE.get(reg)} "
            f"({'BEATS' if ef.get('StageA_beats_PVEDA_val_mse') else 'TRAILS'})"
        )
        print(
            f"\n[CANONICAL RESULT {reg.upper()} v5] "
            f"P={ef['Params']:,d} | {ef['Infer_ms_per_batch64']:.2f}ms | VRAM={ef['Peak_VRAM_MB']:.1f}MB | "
            f"tau={r['tau_day']:.5f} | {val_check}\n"
            f"  H4:  MAE={h['H4']['MAE']:.4f} RMSE={h['H4']['RMSE']:.4f} CRPS={h['H4']['CRPS']:.5f} PICP={h['H4']['PICP90']:.2f}% Wink={h['H4']['Winkler90_MW']:.4f}\n"
            f"  H8:  MAE={h['H8']['MAE']:.4f} RMSE={h['H8']['RMSE']:.4f} CRPS={h['H8']['CRPS']:.5f} PICP={h['H8']['PICP90']:.2f}% Wink={h['H8']['Winkler90_MW']:.4f}\n"
            f"  H16: MAE={h['H16']['MAE']:.4f} RMSE={h['H16']['RMSE']:.4f} CRPS={h['H16']['CRPS']:.5f} PICP={h['H16']['PICP90']:.2f}% Wink={h['H16']['Winkler90_MW']:.4f}\n"
            f"  ALL: MAE={h['ALL']['MAE']:.4f} RMSE={h['ALL']['RMSE']:.4f} CRPS={h['ALL']['CRPS']:.5f} PICP={h['ALL']['PICP90']:.2f}% Wink={h['ALL']['Winkler90_MW']:.4f}\n"
            f"  Fleet: MAE={fl['Fleet_MAE_MW']:.2f} CRPS={fl['Fleet_CRPS_MW']:.2f} PICP={fl['Fleet_PICP90_pct']:.2f}% "
            f"Wink={fl['Fleet_Winkler90_MW']:.2f} NLL={fl['Joint_NLL_nats']:.2f} r_solar={fl['Corr_Alignment_r']:.4f} (r_24h={fl['Corr_Alignment_r_24h']:.4f})\n"
            f"  Regimes: Clear MAE={rg['Clear']['MAE']:.4f} RMSE={rg['Clear']['RMSE']:.4f} | "
            f"Ramp MAE={rg['CloudRamp']['MAE']:.4f} RMSE={rg['CloudRamp']['RMSE']:.4f}",
            flush=True,
        )
        if r["router"]:
            print(f"  Router Clear/Ramp: {r['router']['clear']} / {r['router']['ramp']}", flush=True)

    out_path = ROOT / "runs" / "v5_fair_summary.json"
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\n[SAVED] {out_path}", flush=True)


if __name__ == "__main__":
    main()

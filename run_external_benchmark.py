"""External Multi-Country Real-World PV Benchmark Runner (UDGCN v5 + 6 Strongest Baselines).

Runs the UNCHANGED UDGCN v5 architecture & default hyperparameters (V5_UNIFORM_CFG)
against the 6 strongest baselines (2 general sequence, 2 PV-specific, 2 native probabilistic)
on real-world external PV datasets (e.g., Netherlands Utrecht 47 sites, Australia UNISOLAR):

  General sequence (deterministic):
    1. iTransformer (ICLR 2024)       - baselines/03_iTransformer_2024
    2. AMPDNet (Solar Energy 2026)    - baselines/08_AMPDNet_2026
  Dedicated PV (deterministic):
    3. PV-EDA (2025)                  - baselines/18_PVEDA_2025
    4. PhysTrans (2025)               - baselines/20_PhysTrans_2025
  Native probabilistic:
    5. UQGNN (SIGSPATIAL 2025)        - baselines/16_UQGNN_2025  [gaussian]
    6. GCEN (2026)                    - baselines/15_GCEN_2026   [generative]
  Ours (unchanged V5_UNIFORM_CFG):
    7. UDGCN (v5, Full Joint R=4)     + UDGCN (Diag-Only R=0 control from same checkpoint)

Scale-invariant active-daylight protocol (identical across all 7 models & all unit scales):
  - Site active daylight:  y_norm > 0.05  (> 5% of site nameplate capacity)
  - Fleet active daylight: y_fleet > 0.01 * total_capacity (> 1% of total capacity)
  - Regimes: Clear (active fleet windows <= 50th pct ramp std) vs CloudRamp (>= 75th pct)
"""
from __future__ import annotations

import argparse
import gc
import importlib.util
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
from scipy.stats import norm as _norm

CODE_ROOT = Path(__file__).resolve().parent.parent
PROJ_ROOT = Path(__file__).resolve().parent
BASELINES_ROOT = PROJ_ROOT / "baselines"
DATA_ROOT = CODE_ROOT / "data"

sys.path.insert(0, str(CODE_ROOT))

from src.data import FastTensorLoader, build_region_clusters, load_split, train_segment_correlation
from src.losses import gaussian_nll
from src.metrics import Z90, crps_gaussian_torch
from src.model import UDGCN, fleet_variance, marginal_variance

# Exact unchanged UDGCN v5 architecture & training hyperparameters from run_v5_experiment.py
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
    "cov_l2": 1e-3,
    "weight_decay": 1e-4,
    "grad_clip": 1.0,
    "epochs_a": 40,
    "epochs_b": 20,
    "patience": 5,
    "batch_size": 64,
    "seed": 42,
}

BASELINES_SPEC = [
    ("iTransformer", "General-Seq", "03_iTransformer_2024", "deterministic", 1e-3),
    ("AMPDNet",      "General-Seq", "08_AMPDNet_2026",      "deterministic", 2e-3),
    ("PV-EDA",       "PV-Specific", "18_PVEDA_2025",        "deterministic", 2e-3),
    ("PhysTrans",    "PV-Specific", "20_PhysTrans_2025",    "deterministic", 1e-3),
    ("UQGNN",        "Probabilistic", "16_UQGNN_2025",      "gaussian",      1e-3),
    ("GCEN",         "Probabilistic", "15_GCEN_2026",       "generative",    2e-3),
]

SITE_DAY_NORM_THRESH = 0.05   # > 5% of site nameplate capacity (unit-invariant!)
FLEET_DAY_FRAC_THRESH = 0.01  # > 1% of fleet total capacity (same as NREL)


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_baseline_builder(folder_name: str):
    model_py = BASELINES_ROOT / folder_name / "model.py"
    mod_name = f"ext_baseline_{folder_name}"
    spec = importlib.util.spec_from_file_location(mod_name, str(model_py))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    spec.loader.exec_module(mod)
    return mod.build_model


def diagonal_gaussian_nll(y: torch.Tensor, mu: torch.Tensor, var: torch.Tensor) -> torch.Tensor:
    var = var.clamp_min(1e-6)
    e = y - mu
    return (0.5 * ((e * e / var) + torch.log(var) + math.log(2.0 * math.pi)).sum(dim=-1)).mean()


def sample_crps_torch(y: torch.Tensor, samples: torch.Tensor) -> torch.Tensor:
    """Exact empirical CRPS from Monte Carlo samples.
    y: [B, H, ...] ; samples: [B, S, H, ...]
    """
    term1 = (samples - y.unsqueeze(1)).abs().mean(dim=1)
    s_sorted, _ = torch.sort(samples, dim=1)
    m = samples.shape[1]
    view_shape = [1, m] + [1] * (samples.ndim - 2)
    idx = torch.arange(m, device=samples.device, dtype=samples.dtype).view(*view_shape)
    term2 = ((2.0 * idx - m + 1.0) * s_sorted).sum(dim=1) / max(m * (m - 1), 1)
    return (term1 - term2).clamp_min(0.0)


def build_regimes(te):
    """Exact same regime definition as run_v5_experiment.py (Clear <= q50, CloudRamp >= q75)."""
    y_norm_te = te.data[te.idx[:, None] + np.arange(1, 17)[None, :]]  # [W, H, N]
    y_phys_te = y_norm_te.astype(np.float64) * te.capacity[None, None, :]
    total_cap = float(te.capacity.sum())
    solar_mask = (y_norm_te > SITE_DAY_NORM_THRESH).any(axis=(1, 2))
    y_fl_norm = y_phys_te.sum(axis=-1) / total_cap
    active_win = y_fl_norm.mean(axis=-1) > FLEET_DAY_FRAC_THRESH
    vol_fl = np.std(np.diff(y_fl_norm, axis=1), axis=1)
    q50 = float(np.quantile(vol_fl[active_win], 0.50))
    q75 = float(np.quantile(vol_fl[active_win], 0.75))
    clear_mask = active_win & (vol_fl <= q50)
    ramp_mask = active_win & (vol_fl >= q75)
    return solar_mask, active_win, clear_mask, ramp_mask


def compute_corr_alignment(c_sum, v_sum, sum_e, gram_e, n_err, n_sites) -> float:
    if n_err <= 1:
        return 0.0
    sp = v_sum.clamp_min(1e-12).sqrt()
    rp = (c_sum / torch.outer(sp, sp)).cpu().numpy()
    np.fill_diagonal(rp, 0.0)
    me = sum_e / max(n_err, 1)
    ce = gram_e / max(n_err, 1) - torch.outer(me, me)
    std_e = ce.diagonal().clamp_min(1e-12).sqrt()
    re = (ce / torch.outer(std_e, std_e)).cpu().numpy()
    np.fill_diagonal(re, 0.0)
    off = ~np.eye(n_sites, dtype=bool)
    po, eo = rp[off], re[off]
    if np.std(po) > 1e-12 and np.std(eo) > 1e-12:
        return float(np.corrcoef(po, eo)[0, 1])
    return 0.0


def train_and_eval_baseline(
    name: str,
    family: str,
    folder: str,
    kind: str,
    lr: float,
    tr,
    va,
    te,
    corr: np.ndarray,
    out_dir: Path,
    device: torch.device,
    train_stride: int,
    epochs: int = 40,
    patience: int = 5,
    batch_size: int = 64,
    seed: int = 42,
    eval_only: bool = False,
) -> dict:
    set_seed(seed)
    out_dir.mkdir(parents=True, exist_ok=True)
    n_nodes = tr.data.shape[1]
    static_adj = torch.from_numpy(np.clip(corr, 0.0, None)).float()
    static_adj.fill_diagonal_(0.0)

    build_fn = load_baseline_builder(folder)
    model = build_fn(n_nodes=n_nodes, seq_len=16, horizon=16, static_adj=static_adj).to(device)
    n_params = sum(p.numel() for p in model.parameters())

    tr_loader = FastTensorLoader(tr, batch_size, device, shuffle=True, stride=train_stride)
    va_loader = FastTensorLoader(va, 128, device, shuffle=False)
    te_loader = FastTensorLoader(te, 128, device, shuffle=False)

    cap_d = torch.from_numpy(te.capacity).to(device=device, dtype=torch.float64)
    total_cap = float(te.capacity.sum())
    fleet_thresh = FLEET_DAY_FRAC_THRESH * total_cap
    ckpt_path = out_dir / "best.pt"

    t_train_start = time.time()
    best_ep = 0
    if not (eval_only and ckpt_path.exists()):
        print(f"\n--- [{name}] ({kind}, params={n_params:,}, lr={lr}, tr_win={tr_loader.num_windows:,}) ---", flush=True)
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(epochs, 1))
        best_score = float("inf")
        no_improve = 0
        mse_warmup = 3

        for ep in range(1, epochs + 1):
            model.train()
            t0 = time.time()
            is_warmup = (kind == "gaussian") and (ep <= mse_warmup)
            loss_sum, nb = 0.0, 0
            for x, y in tr_loader:
                if kind == "deterministic":
                    mu = model(x)
                    loss = torch.mean((mu - y) ** 2)
                elif kind == "gaussian":
                    mu, var = model(x)
                    loss = torch.mean((mu - y) ** 2) if is_warmup else diagonal_gaussian_nll(y, mu, var)
                elif kind == "generative":
                    loss = model.training_loss(x, y)
                else:
                    raise ValueError(kind)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                loss_sum += float(loss.detach().item())
                nb += 1
            sched.step()

            model.eval()
            val_loss_sum, val_nb = 0.0, 0
            n_day, sae_day, crps_day = 0, 0.0, 0.0
            with torch.no_grad():
                for x, y in va_loader:
                    dm = y > SITE_DAY_NORM_THRESH
                    y_phys = y.double() * cap_d[None, None, :]
                    if kind == "deterministic":
                        mu = model(x).clamp(0.0, 1.0)
                        vl = torch.mean((mu - y) ** 2)
                    elif kind == "gaussian":
                        mu_raw, var = model(x)
                        mu = mu_raw.clamp(0.0, 1.0)
                        sig = var.clamp_min(1e-12).sqrt()
                        vl = diagonal_gaussian_nll(y, mu_raw, var)
                        if dm.any():
                            crps_day += float(crps_gaussian_torch(y[dm], mu[dm], sig[dm]).sum().item())
                    elif kind == "generative":
                        samples = model.sample(x, n_samples=8).clamp(0.0, 1.0)
                        mu = samples.mean(dim=1)
                        sc = sample_crps_torch(y, samples)
                        vl = sc[dm].mean() if dm.any() else sc.mean()
                        if dm.any():
                            crps_day += float(sc[dm].sum().item())
                    val_loss_sum += float(vl.item())
                    val_nb += 1
                    if dm.any():
                        n_day += int(dm.sum().item())
                        sae_day += float(((mu.double() * cap_d[None, None, :] - y_phys).abs()[dm]).sum().item())

            val_loss = val_loss_sum / max(val_nb, 1)
            day_mae = sae_day / max(n_day, 1)
            day_crps = crps_day / max(n_day, 1) if (n_day > 0 and kind in ("gaussian", "generative")) else None
            sel = day_crps if day_crps is not None else val_loss
            eligible = (not is_warmup) or (ep == epochs)
            improved = eligible and (sel < best_score - 1e-6)
            if improved:
                best_score = sel
                best_ep = ep
                no_improve = 0
                torch.save({"model": model.state_dict(), "epoch": ep, "best_score": best_score}, ckpt_path)
            elif eligible:
                no_improve += 1
            if ep == 1 or improved or ep % 5 == 0 or (eligible and no_improve >= patience):
                ex = f" crps={day_crps:.5f}" if day_crps is not None else ""
                print(
                    f"  ep {ep:02d}/{epochs} tr={loss_sum/max(nb,1):.5f} val={val_loss:.5f} "
                    f"day_MAE={day_mae:.4f}{ex} ({time.time()-t0:.1f}s){' *' if improved else ''}",
                    flush=True,
                )
            if eligible and no_improve >= patience:
                break

    train_sec = round(time.time() - t_train_start, 1)
    ck = torch.load(ckpt_path, map_location=device, weights_only=False)
    model.load_state_dict(ck["model"])
    model.eval()
    best_ep = int(ck.get("epoch", best_ep))

    # ---- Calibration on validation set (scale-invariant y > 0.05) ----
    cal_param = 1.0
    sigma_per_h = None
    cqr_margin_h = None
    n_mc = 100

    with torch.no_grad():
        if kind == "deterministic":
            res_per_h = [[] for _ in range(16)]
            for x, y in va_loader:
                mu = model(x).clamp(0.0, 1.0)
                err = (y - mu).abs()
                dm = y > SITE_DAY_NORM_THRESH
                for h in range(16):
                    m = dm[:, h]
                    if m.any():
                        res_per_h[h].append(err[:, h][m].cpu())
            sig_list = [float(np.quantile(torch.cat(r).numpy(), 0.90)) / Z90 if r else 0.05 for r in res_per_h]
            sigma_per_h = torch.tensor(sig_list, dtype=torch.float32, device=device)[None, :, None]
            cal_param = float(np.mean(sig_list))
        elif kind == "gaussian":
            ratios = []
            for x, y in va_loader:
                mu, var = model(x)
                mu = mu.clamp(0.0, 1.0)
                sig = var.clamp_min(1e-12).sqrt()
                dm = y > SITE_DAY_NORM_THRESH
                if dm.any():
                    ratios.append(((y - mu).abs() / sig)[dm].cpu())
            cal_param = float(np.quantile(torch.cat(ratios).numpy(), 0.90)) / Z90 if ratios else 1.0
        elif kind == "generative":
            scores_h = [[] for _ in range(16)]
            set_seed(seed)
            for x, y in va_loader:
                samples = model.sample(x, n_samples=n_mc).clamp(0.0, 1.0)  # [B, S, H, N]
                q_lo = torch.quantile(samples, 0.05, dim=1)
                q_hi = torch.quantile(samples, 0.95, dim=1)
                sc = torch.maximum(q_lo - y, y - q_hi)
                dm = y > SITE_DAY_NORM_THRESH
                for h in range(16):
                    m = dm[:, h]
                    if m.any():
                        scores_h[h].append(sc[:, h][m].cpu())
            m_list = [float(np.quantile(torch.cat(s).numpy(), 0.90)) if s else 0.0 for s in scores_h]
            cqr_margin_h = torch.tensor(m_list, dtype=torch.float32, device=device)[None, :, None]
            cal_param = float(np.mean(m_list))

    # ---- Test evaluation ----
    res = evaluate_model_unified(
        name=name,
        family=family,
        kind=kind,
        model=model,
        te=te,
        te_loader=te_loader,
        cap_d=cap_d,
        total_cap=total_cap,
        fleet_thresh=fleet_thresh,
        device=device,
        n_params=n_params,
        best_ep=best_ep,
        train_sec=train_sec,
        cal_param=cal_param,
        sigma_per_h=sigma_per_h,
        cqr_margin_h=cqr_margin_h,
        n_mc=n_mc,
        seed=seed,
    )
    del model
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return res


def train_and_eval_udgcn(
    tr,
    va,
    te,
    corr: np.ndarray,
    out_dir: Path,
    device: torch.device,
    train_stride: int,
    eval_only: bool = False,
) -> tuple[dict, dict]:
    """Train unchanged UDGCN v5 (V5_UNIFORM_CFG) and evaluate both Full Joint (R=4) and Diag-Only (R=0)."""
    cfg = V5_UNIFORM_CFG
    set_seed(cfg["seed"])
    out_dir.mkdir(parents=True, exist_ok=True)
    n_nodes = tr.data.shape[1]

    static_adj = torch.from_numpy(np.clip(corr, 0.0, None)).float()
    static_adj.fill_diagonal_(0.0)

    r_assign, r_adj = build_region_clusters(
        tr, corr, n_regions=cfg["n_regions"], geo_weight=cfg["geo_weight"], seed=cfg["seed"]
    )
    np.savez_compressed(out_dir / "region_clusters.npz", assign=r_assign, region_adj=r_adj)

    model = UDGCN(
        n_nodes=n_nodes,
        seq_len=16,
        horizon=16,
        channels=cfg["channels"],
        rank=cfg["rank"],
        heads=cfg["heads"],
        topk=cfg["topk"],
        attn_neighbours=cfg["attn_neighbours"],
        dropout=0.1,
        static_adj=static_adj,
        residual_base=True,
        use_region=cfg["use_region"],
        n_regions=cfg["n_regions"],
        region_assign=torch.from_numpy(r_assign).long(),
        region_adj=torch.from_numpy(r_adj).float(),
        use_moe=cfg["use_moe"],
        multihop=cfg["multihop"],
        vel_pool=cfg["vel_pool"],
        use_st_interleave=cfg["use_st_interleave"],
        st_cheb_v5=cfg["st_cheb_v5"],
        use_phys_inp=cfg["use_phys_inp"],
        use_horizon_dec_v5=cfg["use_horizon_dec_v5"],
        use_het_cov=cfg["use_het_cov"],
        directed_gconv=cfg["directed_gconv"],
    ).to(device)
    n_params = sum(p.numel() for p in model.parameters())

    tr_loader = FastTensorLoader(tr, cfg["batch_size"], device, shuffle=True, stride=train_stride)
    va_loader = FastTensorLoader(va, 128, device, shuffle=False)
    te_loader = FastTensorLoader(te, 128, device, shuffle=False)

    cap_d = torch.from_numpy(te.capacity).to(device=device, dtype=torch.float64)
    total_cap = float(te.capacity.sum())
    fleet_thresh = FLEET_DAY_FRAC_THRESH * total_cap

    ckpt_a = out_dir / "stage_a_best.pt"
    ckpt_b = out_dir / "best.pt"

    t_train_start = time.time()
    best_ep_a, best_ep_b = 0, 0
    if not (eval_only and ckpt_b.exists()):
        print(f"\n--- [UDGCN v5] (UNCHANGED V5_UNIFORM_CFG, N={n_nodes}, N_R={cfg['n_regions']}, R={cfg['rank']}, params={n_params:,}) ---", flush=True)
        # Stage A: Pure MSE + MoE aux
        opt_a = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
        sched_a = torch.optim.lr_scheduler.CosineAnnealingLR(opt_a, T_max=cfg["epochs_a"])
        best_mse = float("inf")
        no_imp = 0

        for ep in range(1, cfg["epochs_a"] + 1):
            model.train()
            t0 = time.time()
            loss_sum, nb = 0.0, 0
            for x, y in tr_loader:
                mu, u, d = model(x)
                loss = torch.mean((mu - y) ** 2)
                if model.last_aux_loss is not None:
                    loss = loss + cfg["moe_aux_weight"] * model.last_aux_loss
                opt_a.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["grad_clip"])
                opt_a.step()
                loss_sum += float(loss.detach().item())
                nb += 1
            sched_a.step()

            model.eval()
            vmse_sum, vnb, nd, sae_d = 0.0, 0, 0, 0.0
            with torch.no_grad():
                for x, y in va_loader:
                    mu, _, _ = model(x)
                    mu_c = mu.clamp(0.0, 1.0)
                    vmse_sum += float(torch.mean((mu_c - y) ** 2).item())
                    vnb += 1
                    dm = y > SITE_DAY_NORM_THRESH
                    if dm.any():
                        nd += int(dm.sum().item())
                        sae_d += float(((mu_c.double() - y.double()).abs() * cap_d[None, None, :])[dm].sum().item())
            vmse = vmse_sum / max(vnb, 1)
            dmae = sae_d / max(nd, 1)
            improved = vmse < best_mse - 1e-6
            if improved:
                best_mse = vmse
                best_ep_a = ep
                no_imp = 0
                torch.save({"model": model.state_dict(), "epoch": ep, "val_mse": vmse}, ckpt_a)
            else:
                no_imp += 1
            if ep == 1 or improved or ep % 5 == 0 or no_imp >= cfg["patience"]:
                print(
                    f"  [Stage A] ep {ep:02d}/{cfg['epochs_a']} tr={loss_sum/max(nb,1):.6f} "
                    f"val_mse={vmse:.6f} day_MAE={dmae:.4f} ({time.time()-t0:.1f}s){' *' if improved else ''}",
                    flush=True,
                )
            if no_imp >= cfg["patience"]:
                break

        # Stage B: Freeze predictor; train low-rank covariance under Woodbury Joint NLL
        model.load_state_dict(torch.load(ckpt_a, map_location=device, weights_only=False)["model"])
        n_tr_t, n_fr_t = model.freeze_predictor_for_stage_b()
        print(f"  [Stage B] Frozen predictor ({n_tr_t} trainable / {n_fr_t} frozen tensors)", flush=True)
        b_params = [p for p in model.parameters() if p.requires_grad]
        opt_b = torch.optim.AdamW(b_params, lr=cfg["lr"], weight_decay=cfg["weight_decay"])
        sched_b = torch.optim.lr_scheduler.CosineAnnealingLR(opt_b, T_max=cfg["epochs_b"])
        best_nll = float("inf")
        no_imp = 0

        for ep in range(1, cfg["epochs_b"] + 1):
            model.train()
            t0 = time.time()
            loss_sum, nb = 0.0, 0
            for x, y in tr_loader:
                mu, u, d = model(x)
                loss = gaussian_nll(y, mu, u, d) + cfg["cov_l2"] * u.pow(2).mean()
                opt_b.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(b_params, cfg["grad_clip"])
                opt_b.step()
                loss_sum += float(loss.detach().item())
                nb += 1
            sched_b.step()

            model.eval()
            vnll_sum, vnb = 0.0, 0
            with torch.no_grad():
                for x, y in va_loader:
                    mu, u, d = model(x)
                    vnll_sum += float(gaussian_nll(y, mu.clamp(0.0, 1.0), u, d).item())
                    vnb += 1
            vnll = vnll_sum / max(vnb, 1)
            improved = vnll < best_nll - 1e-3
            if improved:
                best_nll = vnll
                best_ep_b = ep
                no_imp = 0
                torch.save({"model": model.state_dict(), "ep_a": best_ep_a, "ep_b": ep, "val_nll": vnll}, ckpt_b)
            else:
                no_imp += 1
            if ep == 1 or improved or ep % 5 == 0 or no_imp >= cfg["patience"]:
                print(
                    f"  [Stage B] ep {ep:02d}/{cfg['epochs_b']} tr_nll={loss_sum/max(nb,1):.2f} "
                    f"val_nll={vnll:.2f} ({time.time()-t0:.1f}s){' *' if improved else ''}",
                    flush=True,
                )
            if no_imp >= cfg["patience"]:
                break

    train_sec = round(time.time() - t_train_start, 1)
    ck = torch.load(ckpt_b, map_location=device, weights_only=False)
    model.load_state_dict(ck["model"])
    model.eval()
    best_ep = int(ck.get("ep_a", best_ep_a))

    # Calibrate tau_day for Full Joint and for Diag-Only (R=0) separately on val
    ratios_full, ratios_diag, fl_ratios_full = [], [], []
    with torch.no_grad():
        for x, y in va_loader:
            mu, u, d = model(x)
            mu_c = mu.clamp(0.0, 1.0)
            dm = y > SITE_DAY_NORM_THRESH
            sig_full = marginal_variance(u, d).clamp_min(1e-12).sqrt()
            sig_diag = d.clamp_min(1e-12).sqrt()
            if dm.any():
                ratios_full.append(((y - mu_c).abs() / sig_full)[dm].cpu())
                ratios_diag.append(((y - mu_c).abs() / sig_diag)[dm].cpu())
            y_fl = (y.double() * cap_d[None, None, :]).sum(dim=-1)
            mu_fl = (mu_c.double() * cap_d[None, None, :]).sum(dim=-1)
            sig_fl = fleet_variance(u.double(), d.double(), cap_d).clamp_min(1e-12).sqrt()
            fm = y_fl > fleet_thresh
            if fm.any():
                fl_ratios_full.append(((y_fl - mu_fl).abs() / sig_fl)[fm].cpu())

    tau_full = float(np.quantile(torch.cat(ratios_full).numpy(), 0.90)) / Z90 if ratios_full else 1.0
    tau_diag = float(np.quantile(torch.cat(ratios_diag).numpy(), 0.90)) / Z90 if ratios_diag else 1.0
    tau_fleet = float(np.quantile(torch.cat(fl_ratios_full).numpy(), 0.90)) / Z90 if fl_ratios_full else tau_full

    res_full = evaluate_model_unified(
        name="UDGCN (Full Joint)",
        family="Ours",
        kind="udgcn_full",
        model=model,
        te=te,
        te_loader=te_loader,
        cap_d=cap_d,
        total_cap=total_cap,
        fleet_thresh=fleet_thresh,
        device=device,
        n_params=n_params,
        best_ep=best_ep,
        train_sec=train_sec,
        cal_param=tau_full,
        tau_fleet=tau_fleet,
    )
    res_diag = evaluate_model_unified(
        name="UDGCN (Diag-Only, R=0)",
        family="Ours-Control",
        kind="udgcn_diag",
        model=model,
        te=te,
        te_loader=te_loader,
        cap_d=cap_d,
        total_cap=total_cap,
        fleet_thresh=fleet_thresh,
        device=device,
        n_params=n_params,
        best_ep=best_ep,
        train_sec=0.0,
        cal_param=tau_diag,
    )

    del model
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return res_full, res_diag


@torch.no_grad()
def evaluate_model_unified(
    name: str,
    family: str,
    kind: str,
    model,
    te,
    te_loader: FastTensorLoader,
    cap_d: torch.Tensor,
    total_cap: float,
    fleet_thresh: float,
    device: torch.device,
    n_params: int,
    best_ep: int,
    train_sec: float,
    cal_param: float,
    sigma_per_h: torch.Tensor | None = None,
    cqr_margin_h: torch.Tensor | None = None,
    tau_fleet: float | None = None,
    n_mc: int = 100,
    seed: int = 42,
) -> dict:
    n_sites = te.capacity.shape[0]
    solar_mask, active_win, clear_mask, ramp_mask = build_regimes(te)
    solar_t = torch.from_numpy(solar_mask).to(device)
    clear_t = torch.from_numpy(clear_mask).to(device)
    ramp_t = torch.from_numpy(ramp_mask).to(device)

    horizons = {"H4": [3], "H8": [7], "H16": [15], "ALL": list(range(16))}
    acc = {
        hk: {"n": 0, "sae": 0.0, "sse": 0.0, "crps": 0.0, "cov": 0.0, "mpiw": 0.0, "pinaw": 0.0, "wink": 0.0}
        for hk in horizons
    }
    reg_acc = {
        rn: {"n": 0, "sae": 0.0, "sse": 0.0, "crps": 0.0, "cov": 0.0, "wink": 0.0}
        for rn in ("Clear", "CloudRamp")
    }

    fl_n = 0
    fl_sae = fl_crps = fl_cov = fl_mpiw = fl_wink = 0.0
    fl_tf_cov = fl_tf_wink = 0.0
    nll_wsum = 0.0
    nll_cnt = 0

    sum_e = torch.zeros(n_sites, dtype=torch.float64, device=device)
    gram_e = torch.zeros(n_sites, n_sites, dtype=torch.float64, device=device)
    c_sum = torch.zeros(n_sites, n_sites, dtype=torch.float64, device=device)
    v_sum = torch.zeros(n_sites, dtype=torch.float64, device=device)
    n_err = 0

    if kind == "generative":
        set_seed(seed)

    win_off = 0
    for x, y in te_loader:
        bsz = x.shape[0]
        y_phys = y.double() * cap_d[None, None, :]
        dm = y > SITE_DAY_NORM_THRESH

        u_cal = d_cal = samples = None
        if kind == "deterministic":
            mu_c = model(x).clamp(0.0, 1.0)
            sig = sigma_per_h.expand_as(mu_c)
            var = sig * sig
            nll_wsum += float(diagonal_gaussian_nll(y, mu_c, var).item()) * bsz
            nll_cnt += bsz
            crps_el = crps_gaussian_torch(y, mu_c, sig).double()
            lo = (mu_c - Z90 * sig).clamp_min(0.0)
            hi = (mu_c + Z90 * sig).clamp_max(1.05)
        elif kind == "gaussian":
            mu_raw, var_raw = model(x)
            mu_c = mu_raw.clamp(0.0, 1.0)
            var = var_raw * (cal_param ** 2)
            sig = var.clamp_min(1e-12).sqrt()
            nll_wsum += float(diagonal_gaussian_nll(y, mu_c, var).item()) * bsz
            nll_cnt += bsz
            crps_el = crps_gaussian_torch(y, mu_c, sig).double()
            lo = (mu_c - Z90 * sig).clamp_min(0.0)
            hi = (mu_c + Z90 * sig).clamp_max(1.05)
        elif kind == "generative":
            samples = model.sample(x, n_samples=n_mc).clamp(0.0, 1.0)  # [B, S, H, N]
            mu_c = samples.mean(dim=1)
            q_lo = torch.quantile(samples, 0.05, dim=1)
            q_hi = torch.quantile(samples, 0.95, dim=1)
            lo = (q_lo - cqr_margin_h).clamp(0.0, 1.05)
            hi = (q_hi + cqr_margin_h).clamp(0.0, 1.05)
            crps_el = sample_crps_torch(y, samples).double()
        elif kind in ("udgcn_full", "udgcn_diag"):
            mu_raw, u_raw, d_raw = model(x)
            mu_c = mu_raw.clamp(0.0, 1.0)
            if kind == "udgcn_diag":
                u_raw = torch.zeros_like(u_raw)
            u_cal = u_raw * cal_param
            d_cal = d_raw * (cal_param ** 2)
            nll_wsum += float(gaussian_nll(y, mu_c, u_cal, d_cal).item()) * bsz
            nll_cnt += bsz
            sig = marginal_variance(u_cal, d_cal).clamp_min(1e-12).sqrt()
            crps_el = crps_gaussian_torch(y, mu_c, sig).double()
            lo = (mu_c - Z90 * sig).clamp_min(0.0)
            hi = (mu_c + Z90 * sig).clamp_max(1.05)
        else:
            raise ValueError(kind)

        mu_phys = mu_c.double() * cap_d[None, None, :]
        lo_phys = lo.double() * cap_d[None, None, :]
        hi_phys = hi.double() * cap_d[None, None, :]
        w_phys = hi_phys - lo_phys
        pinaw_el = (hi - lo).double() * 100.0
        wink_phys = w_phys + 20.0 * ((lo_phys - y_phys).clamp_min(0.0) + (y_phys - hi_phys).clamp_min(0.0))
        cov_el = ((y >= lo) & (y <= hi)).double()
        err_phys = (mu_phys - y_phys).abs()

        for hk, h_idx in horizons.items():
            m = dm[:, h_idx, :]
            if m.any():
                a = acc[hk]
                a["n"] += int(m.sum().item())
                a["sae"] += float(err_phys[:, h_idx, :][m].sum().item())
                a["sse"] += float((err_phys[:, h_idx, :][m] ** 2).sum().item())
                a["crps"] += float(crps_el[:, h_idx, :][m].sum().item())
                a["cov"] += float(cov_el[:, h_idx, :][m].sum().item())
                a["mpiw"] += float(w_phys[:, h_idx, :][m].sum().item())
                a["pinaw"] += float(pinaw_el[:, h_idx, :][m].sum().item())
                a["wink"] += float(wink_phys[:, h_idx, :][m].sum().item())

        # Fleet metrics
        y_fl = y_phys.sum(dim=-1)
        mu_fl = mu_phys.sum(dim=-1)
        fm = y_fl > fleet_thresh
        if fm.any():
            fl_n += int(fm.sum().item())
            fl_sae += float((mu_fl[fm] - y_fl[fm]).abs().sum().item())
            if kind == "generative":
                fl_samples = (samples.double() * cap_d[None, None, None, :]).sum(dim=-1)  # [B, S, H]
                fl_crps += float(sample_crps_torch(y_fl, fl_samples)[fm].sum().item())
                lo_f = torch.quantile(fl_samples, 0.05, dim=1)[fm].clamp_min(0.0)
                hi_f = torch.quantile(fl_samples, 0.95, dim=1)[fm].clamp_max(1.05 * total_cap)
            elif kind in ("udgcn_full", "udgcn_diag"):
                sig_fl = fleet_variance(u_cal.double(), d_cal.double(), cap_d).clamp_min(1e-12).sqrt()
                fl_crps += float(crps_gaussian_torch(y_fl[fm], mu_fl[fm], sig_fl[fm]).sum().item())
                lo_f = (mu_fl[fm] - Z90 * sig_fl[fm]).clamp_min(0.0)
                hi_f = (mu_fl[fm] + Z90 * sig_fl[fm]).clamp_max(1.05 * total_cap)
                if kind == "udgcn_full" and tau_fleet is not None:
                    sig_tf = fleet_variance(
                        (u_raw * tau_fleet).double(), (d_raw * (tau_fleet ** 2)).double(), cap_d
                    ).clamp_min(1e-12).sqrt()
                    lo_tf = (mu_fl[fm] - Z90 * sig_tf[fm]).clamp_min(0.0)
                    hi_tf = (mu_fl[fm] + Z90 * sig_tf[fm]).clamp_max(1.05 * total_cap)
                    wtf = hi_tf - lo_tf
                    fl_tf_cov += float(((y_fl[fm] >= lo_tf) & (y_fl[fm] <= hi_tf)).double().sum().item())
                    fl_tf_wink += float((wtf + 20.0 * ((lo_tf - y_fl[fm]).clamp_min(0.0) + (y_fl[fm] - hi_tf).clamp_min(0.0))).sum().item())
            else:
                sig_fl = (var.double() * (cap_d * cap_d)[None, None, :]).sum(dim=-1).clamp_min(1e-12).sqrt()
                fl_crps += float(crps_gaussian_torch(y_fl[fm], mu_fl[fm], sig_fl[fm]).sum().item())
                lo_f = (mu_fl[fm] - Z90 * sig_fl[fm]).clamp_min(0.0)
                hi_f = (mu_fl[fm] + Z90 * sig_fl[fm]).clamp_max(1.05 * total_cap)

            wf = hi_f - lo_f
            fl_cov += float(((y_fl[fm] >= lo_f) & (y_fl[fm] <= hi_f)).double().sum().item())
            fl_mpiw += float(wf.sum().item())
            fl_wink += float((wf + 20.0 * ((lo_f - y_fl[fm]).clamp_min(0.0) + (y_fl[fm] - hi_f).clamp_min(0.0))).sum().item())

        # Solar-active correlation alignment (for UDGCN full & generative)
        if kind == "udgcn_full":
            sm = solar_t[win_off : win_off + bsz]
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
        elif kind == "generative":
            sm = solar_t[win_off : win_off + bsz]
            if sm.any():
                ef = (y[sm] - mu_c[sm]).double().reshape(-1, n_sites)
                sum_e += ef.sum(0)
                gram_e += ef.T @ ef
                n_err += ef.shape[0]
                # Empirical covariance of MC samples centered at mean
                sc = (samples[sm].double() - mu_c[sm].double().unsqueeze(1))  # [Bs, S, H, N]
                sc_flat = sc.permute(0, 2, 1, 3).reshape(-1, n_mc, n_sites)   # [K, S, N]
                c_batch = torch.einsum("ksn,ksm->nm", sc_flat, sc_flat) / max(n_mc - 1, 1)
                c_sum += c_batch
                v_sum += c_batch.diagonal()

        # Regimes
        w_clear = clear_t[win_off : win_off + bsz]
        w_ramp = ramp_t[win_off : win_off + bsz]
        for rn, w_sel in (("Clear", w_clear), ("CloudRamp", w_ramp)):
            if w_sel.any():
                dm_r = dm & w_sel[:, None, None]
                if dm_r.any():
                    ra = reg_acc[rn]
                    ra["n"] += int(dm_r.sum().item())
                    ra["sae"] += float(err_phys[dm_r].sum().item())
                    ra["sse"] += float((err_phys[dm_r] ** 2).sum().item())
                    ra["crps"] += float(crps_el[dm_r].sum().item())
                    ra["cov"] += float(cov_el[dm_r].sum().item())
                    ra["wink"] += float(wink_phys[dm_r].sum().item())

        win_off += bsz

    r_solar = compute_corr_alignment(c_sum, v_sum, sum_e, gram_e, n_err, n_sites) if kind in ("udgcn_full", "generative") else 0.0
    fn = max(fl_n, 1)

    def _fin(a):
        n = max(a["n"], 1)
        return {
            "MAE": round(a["sae"] / n, 5),
            "RMSE": round(float(np.sqrt(a["sse"] / n)), 5),
            "CRPS": round(a["crps"] / n, 5),
            "PICP90": round(100.0 * a["cov"] / n, 2),
            "MPIW": round(a["mpiw"] / n, 5),
            "PINAW_pct": round(a["pinaw"] / n, 2),
            "Winkler90": round(a["wink"] / n, 5),
        }

    def _fin_r(a):
        n = max(a["n"], 1)
        return {
            "MAE": round(a["sae"] / n, 5),
            "RMSE": round(float(np.sqrt(a["sse"] / n)), 5),
            "CRPS": round(a["crps"] / n, 5),
            "PICP90": round(100.0 * a["cov"] / n, 2),
            "Winkler90": round(a["wink"] / n, 5),
        }

    return {
        "model": name,
        "family": family,
        "kind": kind,
        "params": n_params,
        "best_epoch": best_ep,
        "train_sec": train_sec,
        "cal_param": round(cal_param, 5),
        "horizons": {hk: _fin(acc[hk]) for hk in horizons},
        "regimes": {rn: _fin_r(reg_acc[rn]) for rn in ("Clear", "CloudRamp")},
        "fleet": {
            "Fleet_MAE": round(fl_sae / fn, 4),
            "Fleet_CRPS": round(fl_crps / fn, 4),
            "Fleet_PICP90_pct": round(100.0 * fl_cov / fn, 2),
            "Fleet_MPIW": round(fl_mpiw / fn, 4),
            "Fleet_Winkler90": round(fl_wink / fn, 4),
            "Joint_NLL": round(nll_wsum / max(nll_cnt, 1), 2) if nll_cnt > 0 else None,
            "r_solar": round(r_solar, 4),
            "tau_fleet_PICP90_pct": round(100.0 * fl_tf_cov / fn, 2) if (kind == "udgcn_full" and tau_fleet) else None,
            "tau_fleet_Winkler90": round(fl_tf_wink / fn, 4) if (kind == "udgcn_full" and tau_fleet) else None,
        },
    }


def print_summary_table(region: str, results: list[dict]) -> None:
    print(f"\n{'=' * 112}")
    print(f"EXTERNAL REAL-WORLD BENCHMARK SUMMARY: {region}")
    print(f"{'=' * 112}")
    hdr = (
        f"{'Model':24s} | {'ALL MAE':>8s} | {'Ramp MAE':>8s} | {'Site CRPS':>9s} | {'Site PICP':>9s} | "
        f"{'Fl MAE':>8s} | {'Fl PICP90':>9s} | {'Fl Wink90':>9s} | {'r_sol':>6s}"
    )
    print(hdr)
    print("-" * len(hdr))
    for r in results:
        h = r["horizons"]["ALL"]
        rm = r["regimes"]["CloudRamp"]
        fl = r["fleet"]
        print(
            f"{r['model']:24s} | {h['MAE']:8.5f} | {rm['MAE']:8.5f} | {h['CRPS']:9.5f} | {h['PICP90']:8.2f}% | "
            f"{fl['Fleet_MAE']:8.4f} | {fl['Fleet_PICP90_pct']:8.2f}% | {fl['Fleet_Winkler90']:9.4f} | {fl['r_solar']:6.4f}"
        )
    print("=" * 112, flush=True)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--region", required=True, help="Folder under baselines/data/ (e.g. netherlands_utrecht, australia_unisolar)")
    p.add_argument("--train-stride", type=int, default=1)
    p.add_argument("--eval-only", action="store_true")
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    npz_path = DATA_ROOT / args.region / "dataset.npz"
    if not npz_path.exists():
        raise FileNotFoundError(f"Dataset not found: {npz_path}")

    tr = load_split(npz_path, "train", 16, 16)
    va = load_split(npz_path, "val", 16, 16)
    te = load_split(npz_path, "test", 16, 16)
    corr = train_segment_correlation(tr)

    print(
        f"[External Benchmark] region={args.region} | device={device} | N={tr.data.shape[1]} | "
        f"train={len(tr.idx):,} val={len(va.idx):,} test={len(te.idx):,} | total_cap={te.capacity.sum():.2f} | "
        f"train_stride={args.train_stride}",
        flush=True,
    )

    run_root = CODE_ROOT / "runs" / "external" / args.region
    run_root.mkdir(parents=True, exist_ok=True)
    results = []

    for name, family, folder, kind, lr in BASELINES_SPEC:
        r = train_and_eval_baseline(
            name=name,
            family=family,
            folder=folder,
            kind=kind,
            lr=lr,
            tr=tr,
            va=va,
            te=te,
            corr=corr,
            out_dir=run_root / name.lower().replace("-", "_"),
            device=device,
            train_stride=args.train_stride,
            seed=args.seed,
            eval_only=args.eval_only,
        )
        results.append(r)

    r_full, r_diag = train_and_eval_udgcn(
        tr=tr,
        va=va,
        te=te,
        corr=corr,
        out_dir=run_root / "udgcn_v5",
        device=device,
        train_stride=args.train_stride,
        eval_only=args.eval_only,
    )
    results.append(r_diag)
    results.append(r_full)

    print_summary_table(args.region, results)
    out_json = run_root / "benchmark_results.json"
    out_json.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[SAVED] {out_json}", flush=True)


if __name__ == "__main__":
    main()

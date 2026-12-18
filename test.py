"""Evaluation and daylight-conditioned calibration script for UDGCN.

Quick start in PyCharm
----------------------
1. Run `train.py` first so `runs/<region>/best.pt` exists.
2. Right-click `test.py` -> Run 'test' (evaluates `runs/eastern/best.pt` with daylight tau_day).
3. Or run from terminal:
       python test.py --region eastern --cal-mode daylight
       python test.py --region western --ckpt runs/western/best.pt
       python test.py --region eastern --ckpt runs/eastern/stage_a_best.pt --zero-lowrank
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from config import UDGCNConfig
from src.data import FastTensorLoader, load_split
from src.losses import gaussian_nll
from src.metrics import Z90, crps_gaussian_torch, fit_calibration_scale
from src.model import UDGCN, fleet_variance, marginal_variance


def resolve_device(device_str: str) -> torch.device:
    if device_str == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device_str)


def load_model_from_ckpt(ckpt_path: Path, device: torch.device) -> tuple[UDGCN, dict]:
    ck = torch.load(ckpt_path, map_location=device, weights_only=False)
    cfg = ck.get("config") or ck.get("args")
    corr = torch.from_numpy(np.clip(ck["corr"], 0.0, None)).float()
    corr.fill_diagonal_(0.0)

    use_region = bool(cfg.get("use_region", False))
    region_assign_t = None
    region_adj_t = None
    if use_region:
        rc_path = ckpt_path.parent / "region_clusters.npz"
        if rc_path.exists():
            rc = np.load(rc_path)
            region_assign_t = torch.from_numpy(rc["assign"]).long()
            region_adj_t = torch.from_numpy(rc["region_adj"]).float()

    model = UDGCN(
        n_nodes=ck["n_nodes"],
        seq_len=cfg["seq_len"],
        horizon=cfg["horizon"],
        channels=cfg["channels"],
        rank=cfg["rank"],
        heads=cfg["heads"],
        topk=cfg["topk"],
        attn_neighbours=cfg.get("attn_neighbours", 8),
        dropout=cfg["dropout"],
        static_adj=corr,
        residual_base=cfg.get("residual_base", True),
        use_region=use_region,
        n_regions=int(cfg.get("n_regions", 12)),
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
    ).to(device)
    model.load_state_dict(ck["model"])
    model.eval()
    if cfg.get("no_sattn", False):
        model.ablate["no_sattn"] = True
    if cfg.get("no_graph", False):
        model.ablate["no_graph"] = True
    if cfg.get("dense_attn", False):
        model.ablate["dense_attn"] = True
    if cfg.get("static_graph", False):
        model.ablate["static_graph"] = True
    if cfg.get("add_fusion", False):
        model.ablate["add_fusion"] = True
    return model, cfg


@torch.no_grad()
def evaluate_test(
    model: UDGCN,
    te_loader: FastTensorLoader,
    capacity: np.ndarray,
    tau: float,
    device: torch.device,
    day_threshold_mw: float = 0.5,
    save_preds: bool = False,
) -> tuple[dict, dict | None]:
    model.eval()
    cap_d = torch.from_numpy(capacity).double().to(device)
    tot_cap = float(capacity.sum())
    n_sites = len(capacity)

    # Accumulators
    n_all = n_day = 0
    sae_all = sse_all = crps_all = cov_all = 0.0
    sae_day = sse_day = crps_day = cov_day = mpiw_day = 0.0
    p_sae_all = p_sae_day = 0.0

    nll_sum = 0.0
    n_batches = 0

    fl_crps_all = fl_crps_day = fl_cov_day = 0.0
    fl_cnt_all = fl_cnt_day = 0
    fleet_var_joint_sum = fleet_var_diag_sum = 0.0

    # For cross-site correlation alignment r_align
    c_sum = torch.zeros(n_sites, n_sites, dtype=torch.float64, device=device)
    v_sum = torch.zeros(n_sites, dtype=torch.float64, device=device)
    sum_e = torch.zeros(n_sites, dtype=torch.float64, device=device)
    sum_e2 = torch.zeros(n_sites, dtype=torch.float64, device=device)
    gram_e = torch.zeros(n_sites, n_sites, dtype=torch.float64, device=device)
    n_err = 0

    saved_mu, saved_y, saved_sigma = [], [], []

    for x, y in te_loader:
        mu0, u0, d0 = model(x)
        mu = mu0.clamp(0.0, 1.0)

        # Apply calibration scaling Sigma_tilde = tau^2 * Sigma (Proposition 2(3))
        u = u0 * tau
        d = d0 * (tau * tau)

        nll_sum += float(gaussian_nll(y, mu, u, d).item())
        n_batches += 1

        sigma = marginal_variance(u, d).clamp_min(1e-12).sqrt()
        persist = x[:, -1, :, 0].unsqueeze(1).expand_as(y)

        if save_preds:
            saved_mu.append(mu.cpu().numpy())
            saved_y.append(y.cpu().numpy())
            saved_sigma.append(sigma.cpu().numpy())

        # Per-site 24h & active-daylight metrics
        y_mw = y.double() * cap_d[None, None, :]
        mu_mw = mu.double() * cap_d[None, None, :]
        p_mw = persist.double() * cap_d[None, None, :]
        err_mw = (mu_mw - y_mw).abs()
        p_err_mw = (p_mw - y_mw).abs()

        n_all += y.numel()
        sae_all += float(err_mw.sum().item())
        sse_all += float((err_mw * err_mw).sum().item())
        p_sae_all += float(p_err_mw.sum().item())
        crps_all += float(crps_gaussian_torch(y, mu, sigma).sum().item())
        cov_all += float(((y - mu).abs() <= Z90 * sigma).sum().item())

        dm = y_mw > day_threshold_mw
        if dm.any():
            n_day += int(dm.sum().item())
            sae_day += float(err_mw[dm].sum().item())
            sse_day += float((err_mw[dm] * err_mw[dm]).sum().item())
            p_sae_day += float(p_err_mw[dm].sum().item())
            crps_day += float(crps_gaussian_torch(y[dm], mu[dm], sigma[dm]).sum().item())
            cov_day += float(((y[dm] - mu[dm]).abs() <= Z90 * sigma[dm]).sum().item())
            mpiw_day += float((2.0 * Z90 * sigma[dm]).sum().item())

        # Aggregate fleet metrics (Eq. 18)
        y_fl = y_mw.sum(dim=-1)                                    # [B, H] MW
        mu_fl = mu_mw.sum(dim=-1)                                  # [B, H] MW
        var_fl_joint = fleet_variance(u.double(), d.double(), cap_d)
        var_fl_diag = (marginal_variance(u.double(), d.double()) * (cap_d * cap_d)[None, None, :]).sum(dim=-1)
        sig_fl = var_fl_joint.clamp_min(1e-12).sqrt()

        fleet_var_joint_sum += float(var_fl_joint.sum().item())
        fleet_var_diag_sum += float(var_fl_diag.sum().item())

        fl_crps_mat = crps_gaussian_torch(y_fl, mu_fl, sig_fl)
        fl_cnt_all += y_fl.numel()
        fl_crps_all += float(fl_crps_mat.sum().item())

        fl_dm = y_fl > (0.01 * tot_cap)
        if fl_dm.any():
            fl_cnt_day += int(fl_dm.sum().item())
            fl_crps_day += float(fl_crps_mat[fl_dm].sum().item())
            fl_cov_day += float(((y_fl[fl_dm] - mu_fl[fl_dm]).abs() <= Z90 * sig_fl[fl_dm]).sum().item())

        # Residual & predicted covariance correlation statistics
        ef = (y - mu).double().reshape(-1, n_sites)
        sum_e += ef.sum(0)
        sum_e2 += (ef * ef).sum(0)
        gram_e += ef.T @ ef
        n_err += ef.shape[0]

        ud = u.double().reshape(-1, n_sites, u.shape[-1])
        dd = d.double().reshape(-1, n_sites)
        c_sum += torch.einsum("knr,kmr->nm", ud, ud)
        c_sum.diagonal().add_(dd.sum(0))
        v_sum += dd.sum(0) + (ud * ud).sum(dim=(0, 2))

    # Predicted vs empirical off-diagonal correlation alignment
    s_pred = v_sum.clamp_min(1e-12).sqrt()
    rho_pred = (c_sum / torch.outer(s_pred, s_pred)).cpu().numpy()
    np.fill_diagonal(rho_pred, 0.0)

    mean_e = sum_e / max(n_err, 1)
    cov_e = gram_e / max(n_err, 1) - torch.outer(mean_e, mean_e)
    std_e = cov_e.diagonal().clamp_min(1e-12).sqrt()
    rho_emp = (cov_e / torch.outer(std_e, std_e)).cpu().numpy()
    np.fill_diagonal(rho_emp, 0.0)

    off = ~np.eye(n_sites, dtype=bool)
    p_off, e_off = rho_pred[off], rho_emp[off]
    r_align = float(np.corrcoef(p_off, e_off)[0, 1]) if np.std(p_off) > 1e-12 else 0.0

    report = {
        "n_windows": te_loader.num_windows,
        "n_sites": n_sites,
        "calibration_tau": round(tau, 5),
        "point_24h": {
            "MAE_MW": round(sae_all / max(n_all, 1), 4),
            "RMSE_MW": round(float(np.sqrt(sse_all / max(n_all, 1))), 4),
            "Persistence_MAE_MW": round(p_sae_all / max(n_all, 1), 4),
        },
        "point_daylight": {
            "day_MAE_MW": round(sae_day / max(n_day, 1), 4),
            "day_RMSE_MW": round(float(np.sqrt(sse_day / max(n_day, 1))), 4),
            "Persistence_day_MAE_MW": round(p_sae_day / max(n_day, 1), 4),
        },
        "prob_marginal": {
            "CRPS_24h": round(crps_all / max(n_all, 1), 5),
            "PICP90_24h_pct": round(100.0 * cov_all / max(n_all, 1), 2),
            "day_CRPS": round(crps_day / max(n_day, 1), 5),
            "day_PICP90_pct": round(100.0 * cov_day / max(n_day, 1), 2),
            "day_MPIW90": round(mpiw_day / max(n_day, 1), 4),
        },
        "prob_joint_fleet": {
            "Joint_NLL_nats": round(nll_sum / max(n_batches, 1), 2),
            "Fleet_CRPS_24h_MW": round(fl_crps_all / max(fl_cnt_all, 1), 2),
            "day_Fleet_CRPS_MW": round(fl_crps_day / max(fl_cnt_day, 1), 2),
            "Fleet_PICP90_pct": round(100.0 * fl_cov_day / max(fl_cnt_day, 1), 2),
            "Fleet_Var_Inflation": round(fleet_var_joint_sum / max(fleet_var_diag_sum, 1e-12), 2),
            "Corr_Alignment_r": round(r_align, 4),
        },
    }

    preds = None
    if save_preds:
        preds = {
            "mu": np.concatenate(saved_mu, axis=0),
            "y": np.concatenate(saved_y, axis=0),
            "sigma": np.concatenate(saved_sigma, axis=0),
            "capacity": capacity,
        }
    return report, preds


def parse_args():
    defaults = UDGCNConfig()
    p = argparse.ArgumentParser(description="Evaluate trained UDGCN checkpoint.")
    p.add_argument("--region", default=defaults.region)
    p.add_argument("--data-dir", default="")
    p.add_argument("--ckpt", default="", help="Checkpoint path; defaults to runs/<region>/best.pt")
    p.add_argument("--cal-mode", default=defaults.cal_mode, choices=["daylight", "24h", "none"])
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--max-val-windows", type=int, default=4000)
    p.add_argument("--max-test-windows", type=int, default=0, help="0 = full test split")
    p.add_argument("--zero-lowrank", action="store_true",
                   help="Evaluate diagonal-only ablation (set U_h = 0)")
    p.add_argument("--save-preds", action="store_true",
                   help="Also save predictions.npz alongside metrics.json")
    p.add_argument("--device", default=defaults.device, choices=["auto", "cuda", "cpu"])
    return p.parse_args()


def main() -> None:
    args = parse_args()
    cfg_defaults = UDGCNConfig(region=args.region, data_dir=args.data_dir)
    data_dir = cfg_defaults.resolve_data_dir()
    out_dir = cfg_defaults.resolve_out_dir()
    ckpt_path = Path(args.ckpt) if args.ckpt else out_dir / "best.pt"
    if not ckpt_path.exists():
        raise FileNotFoundError(
            f"Checkpoint not found: {ckpt_path}\nPlease run `train.py --region {args.region}` first."
        )

    device = resolve_device(args.device)
    model, cfg = load_model_from_ckpt(ckpt_path, device)
    if args.zero_lowrank:
        model.ablate["zero_lowrank"] = True

    npz_path = data_dir / "dataset.npz"
    va = load_split(npz_path, "val", cfg["seq_len"], cfg["horizon"])
    te = load_split(npz_path, "test", cfg["seq_len"], cfg["horizon"])

    va_loader = FastTensorLoader(
        va, args.batch_size, device, shuffle=False, max_windows=args.max_val_windows or None
    )
    te_loader = FastTensorLoader(
        te, args.batch_size, device, shuffle=False, max_windows=args.max_test_windows or None
    )

    tau = fit_calibration_scale(
        model, va_loader, va.capacity, device,
        mode=args.cal_mode, day_threshold_mw=cfg_defaults.day_threshold_mw,
    )
    report, preds = evaluate_test(
        model, te_loader, te.capacity, tau, device,
        day_threshold_mw=cfg_defaults.day_threshold_mw,
        save_preds=args.save_preds,
    )
    report["region"] = args.region
    report["ckpt"] = str(ckpt_path)
    report["cal_mode"] = args.cal_mode

    print("\n" + "=" * 72)
    print(f"UDGCN Test Report | region={args.region} | cal={args.cal_mode} (tau={tau:.4f})")
    print("=" * 72)
    print(json.dumps(report, indent=2, ensure_ascii=False))

    out_dir.mkdir(parents=True, exist_ok=True)
    metrics_file = out_dir / f"test_metrics_{args.cal_mode}.json"
    metrics_file.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n[Saved] {metrics_file}")

    if preds is not None:
        pred_file = out_dir / f"predictions_{args.cal_mode}.npz"
        np.savez_compressed(pred_file, **preds)
        print(f"[Saved] {pred_file}")


if __name__ == "__main__":
    main()

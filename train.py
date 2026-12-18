"""Two-stage decoupled training entry point for UDGCN.

Quick start in PyCharm
----------------------
1. Open this repository as a project in PyCharm and select your PyTorch interpreter.
2. Right-click `train.py` -> Run 'train' (runs full Stage A + Stage B on Eastern cluster).
3. Or run from terminal:
       python train.py --region eastern
       python train.py --region western --epochs-a 10 --epochs-b 15
       python train.py --region eastern_smoke --epochs-a 4 --epochs-b 3
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from config import UDGCNConfig
from src.data import FastTensorLoader, build_region_clusters, load_split, train_segment_correlation
from src.losses import gaussian_nll
from src.metrics import Z90, crps_gaussian_torch
from src.model import UDGCN, marginal_variance


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_device(device_str: str) -> torch.device:
    if device_str == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device_str)


@torch.no_grad()
def evaluate_val(
    model: UDGCN,
    val_loader: FastTensorLoader,
    capacity: np.ndarray,
    device: torch.device,
    zero_lowrank: bool = False,
    day_threshold_mw: float = 0.5,
) -> dict:
    """Fast validation evaluation returning 24h & active-daylight metrics + Joint NLL."""
    model.eval()
    cap_d = torch.from_numpy(capacity).double().to(device)

    n_all = n_day = 0
    sae_all = sse_norm = sae_day = sse_day = 0.0
    crps_day = cov_day = 0.0
    nll_sum = 0.0
    n_batches = 0

    for x, y in val_loader:
        mu, u, d = model(x)
        if zero_lowrank:
            u = u * 0.0
        nll = gaussian_nll(y, mu, u, d)
        nll_sum += float(nll.item())
        n_batches += 1

        mu_c = mu.clamp(0.0, 1.0)
        sigma = marginal_variance(u, d).clamp_min(1e-12).sqrt()

        y_mw = y.double() * cap_d[None, None, :]
        mu_mw = mu_c.double() * cap_d[None, None, :]
        err_mw = (mu_mw - y_mw).abs()

        n_all += y.numel()
        sae_all += float(err_mw.sum().item())
        sse_norm += float(((mu_c - y) ** 2).sum().item())

        dm = y_mw > day_threshold_mw
        if dm.any():
            n_day += int(dm.sum().item())
            sae_day += float(err_mw[dm].sum().item())
            sse_day += float((err_mw[dm] ** 2).sum().item())
            crps_day += float(crps_gaussian_torch(y[dm], mu_c[dm], sigma[dm]).sum().item())
            cov_day += float(((y[dm] - mu_c[dm]).abs() <= Z90 * sigma[dm]).sum().item())

    return {
        "val_mse": sse_norm / max(n_all, 1),
        "joint_nll": nll_sum / max(n_batches, 1),
        "mae_mw": sae_all / max(n_all, 1),
        "day_mae_mw": sae_day / max(n_day, 1),
        "day_rmse_mw": float(np.sqrt(sse_day / max(n_day, 1))),
        "day_crps": crps_day / max(n_day, 1),
        "day_picp90": 100.0 * cov_day / max(n_day, 1),
    }


def run_stage_a(
    model: UDGCN,
    tr_loader: FastTensorLoader,
    va_loader: FastTensorLoader,
    capacity: np.ndarray,
    corr: np.ndarray,
    cfg: UDGCNConfig,
    out_dir: Path,
    device: torch.device,
) -> tuple[Path, list[dict]]:
    """Stage A: Train backbone & mean head (and diagonal variance for diag_nll mode)."""
    print("\n" + "=" * 72)
    if cfg.stage_a_loss == "diag_nll":
        print(f"[Stage A] Backbone + Mean + Diagonal Variance ({cfg.epochs_a} epochs, "
              f"loss=diag_nll, MSE warmup={cfg.mse_warmup_epochs})")
    else:
        print(f"[Stage A] Decoupled Point Backbone + Mean ({cfg.epochs_a} epochs, "
              f"loss={cfg.stage_a_loss})")
    print("=" * 72)

    model.unfreeze_all()
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(cfg.epochs_a, 1))

    best_score = float("inf")
    no_improve = 0
    ckpt_path = out_dir / "stage_a_best.pt"
    history = []

    for epoch in range(1, cfg.epochs_a + 1):
        model.train()
        t0 = time.time()
        loss_sum, n_batches = 0.0, 0
        is_warmup = (cfg.stage_a_loss == "diag_nll") and (epoch <= cfg.mse_warmup_epochs)

        for x, y in tr_loader:
            mu, u, d = model(x)
            u_zero = u * 0.0
            if cfg.stage_a_loss == "mse":
                # Pure decoupled 24h normalized MSE Stage A (exact loss parity with deterministic baselines)
                loss = torch.mean((mu - y) ** 2)
                if model.last_aux_loss is not None and cfg.moe_aux_weight > 0:
                    loss = loss + cfg.moe_aux_weight * model.last_aux_loss
            elif cfg.stage_a_loss == "mae":
                # Pure decoupled point Stage A (L1)
                loss = torch.mean(torch.abs(mu - y))
                if model.last_aux_loss is not None and cfg.moe_aux_weight > 0:
                    loss = loss + cfg.moe_aux_weight * model.last_aux_loss
            elif cfg.stage_a_loss == "huber":
                loss = torch.nn.functional.smooth_l1_loss(mu, y, beta=0.02)
                if model.last_aux_loss is not None and cfg.moe_aux_weight > 0:
                    loss = loss + cfg.moe_aux_weight * model.last_aux_loss
            elif is_warmup:
                loss = torch.mean((mu - y) ** 2)
            else:
                loss = gaussian_nll(y, mu, u_zero, d)
                if model.last_aux_loss is not None and cfg.moe_aux_weight > 0:
                    # Scale convex lb_loss with N so balance penalty stays commensurate with summed NLL
                    loss = loss + (cfg.moe_aux_weight * model.n_nodes) * model.last_aux_loss

            opt.zero_grad(set_to_none=True)
            loss.backward()
            if cfg.grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            opt.step()
            loss_sum += float(loss.detach().item())
            n_batches += 1
        sched.step()

        val = evaluate_val(
            model, va_loader, capacity, device,
            zero_lowrank=True, day_threshold_mw=cfg.day_threshold_mw,
        )
        if cfg.stage_a_loss == "mse":
            mode_str = "MSE"
            es_metric = "val_mse"
            eligible = True
            cur_score = val["val_mse"]
            improved = cur_score < best_score - 1e-6
        elif cfg.stage_a_loss in ("mae", "huber"):
            mode_str = "MAE" if cfg.stage_a_loss == "mae" else "Huber"
            es_metric = "day_mae_mw"
            eligible = True
            cur_score = val["day_mae_mw"]
            improved = cur_score < best_score - 1e-5
        else:
            mode_str = "MSE-warmup" if is_warmup else "Diag-NLL"
            es_metric = "day_crps"
            eligible = (not is_warmup) or (epoch == cfg.epochs_a)
            cur_score = val["day_crps"]
            improved = eligible and (cur_score < best_score - 1e-6)

        rec = {
            "stage": "A",
            "epoch": epoch,
            "mode": mode_str,
            "es_metric": es_metric,
            "train_loss": loss_sum / max(n_batches, 1),
            **val,
            "sec": round(time.time() - t0, 2),
        }
        history.append(rec)

        if improved:
            best_score = cur_score
            no_improve = 0
            rec["best"] = True
            torch.save(
                {
                    "stage": "A",
                    "epoch": epoch,
                    "model": model.state_dict(),
                    "config": cfg.to_dict(),
                    "n_nodes": model.n_nodes,
                    "corr": corr,
                    "val": val,
                },
                ckpt_path,
            )
        elif eligible:
            no_improve += 1

        mark = " *" if improved else ""
        print(
            f"[A ep {epoch:02d}/{cfg.epochs_a:02d} | {rec['mode']:10s}] "
            f"loss={rec['train_loss']:8.5f} | val_mse={val['val_mse']:.6f} | "
            f"day_MAE={val['day_mae_mw']:.4f} MW | day_RMSE={val['day_rmse_mw']:.4f} | "
            f"day_CRPS={val['day_crps']:.5f} ({rec['sec']:.1f}s){mark}",
            flush=True,
        )
        if cfg.patience > 0 and eligible and no_improve >= cfg.patience:
            print(f"[Stage A early stop] No {es_metric} gain for {cfg.patience} epochs.", flush=True)
            break

    print(f"[Stage A done] Best checkpoint saved to: {ckpt_path}")
    return ckpt_path, history


def run_stage_b(
    model: UDGCN,
    stage_a_ckpt: Path,
    tr_loader: FastTensorLoader,
    va_loader: FastTensorLoader,
    capacity: np.ndarray,
    corr: np.ndarray,
    cfg: UDGCNConfig,
    out_dir: Path,
    device: torch.device,
) -> tuple[Path, list[dict]]:
    """Stage B: Freeze predictor; train covariance head (D, V, gamma) under full Joint NLL."""
    print("\n" + "=" * 72)
    print(f"[Stage B] Frozen-Predictor Low-Rank Joint Covariance ({cfg.epochs_b} epochs)")
    print("=" * 72)

    ck = torch.load(stage_a_ckpt, map_location=device, weights_only=False)
    model.load_state_dict(ck["model"])
    n_train, n_frozen = model.freeze_predictor_for_stage_b()
    print(f"[Stage B] Loaded {stage_a_ckpt.name} (ep {ck.get('epoch')}) | "
          f"trainable_tensors={n_train}, frozen_tensors={n_frozen}")

    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=cfg.lr, weight_decay=cfg.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(cfg.epochs_b, 1))

    best_nll = float("inf")
    no_improve = 0
    ckpt_path = out_dir / "best.pt"
    history = []

    for epoch in range(1, cfg.epochs_b + 1):
        model.train()
        t0 = time.time()
        loss_sum, n_batches = 0.0, 0

        for x, y in tr_loader:
            mu, u, d = model(x)
            loss = gaussian_nll(y, mu, u, d)
            if cfg.cov_l2 > 0:
                loss = loss + cfg.cov_l2 * u.pow(2).mean()

            opt.zero_grad(set_to_none=True)
            loss.backward()
            if cfg.grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(params, cfg.grad_clip)
            opt.step()
            loss_sum += float(loss.detach().item())
            n_batches += 1
        sched.step()

        val = evaluate_val(
            model, va_loader, capacity, device,
            zero_lowrank=False, day_threshold_mw=cfg.day_threshold_mw,
        )
        rec = {
            "stage": "B",
            "epoch": epoch,
            "mode": "Joint-NLL",
            "train_loss": loss_sum / max(n_batches, 1),
            **val,
            "sec": round(time.time() - t0, 2),
        }
        history.append(rec)

        improved = val["joint_nll"] < best_nll - 1e-3
        if improved:
            best_nll = val["joint_nll"]
            no_improve = 0
            rec["best"] = True
            torch.save(
                {
                    "stage": "B",
                    "epoch": epoch,
                    "model": model.state_dict(),
                    "config": cfg.to_dict(),
                    "n_nodes": model.n_nodes,
                    "corr": corr,
                    "val": val,
                },
                ckpt_path,
            )
        else:
            no_improve += 1

        mark = " *" if improved else ""
        print(
            f"[B ep {epoch:02d}/{cfg.epochs_b:02d} | Joint-NLL ] "
            f"loss={rec['train_loss']:8.4f} | val_nll={val['joint_nll']:8.2f} | "
            f"day_MAE={val['day_mae_mw']:.4f} MW | day_CRPS={val['day_crps']:.5f} | "
            f"day_PICP90={val['day_picp90']:5.1f}% ({rec['sec']:.1f}s){mark}",
            flush=True,
        )
        if cfg.patience > 0 and no_improve >= cfg.patience:
            print(f"[Stage B early stop] No val Joint-NLL gain for {cfg.patience} epochs.", flush=True)
            break

    print(f"[Stage B done] Best full checkpoint saved to: {ckpt_path}")
    return ckpt_path, history


def parse_args() -> UDGCNConfig:
    defaults = UDGCNConfig()
    p = argparse.ArgumentParser(description="Train UDGCN (two-stage decoupled protocol).")
    p.add_argument("--region", default=defaults.region,
                   help="Dataset folder name under data/ (eastern, western, eastern_smoke)")
    p.add_argument("--data-dir", default=defaults.data_dir)
    p.add_argument("--out-dir", default=defaults.out_dir)
    p.add_argument("--stage", default=defaults.stage, choices=["both", "a", "b", "joint"])
    p.add_argument("--epochs-a", type=int, default=defaults.epochs_a)
    p.add_argument("--mse-warmup-epochs", type=int, default=defaults.mse_warmup_epochs)
    p.add_argument("--epochs-b", type=int, default=defaults.epochs_b)
    p.add_argument("--patience", type=int, default=defaults.patience)
    p.add_argument("--batch-size", type=int, default=defaults.batch_size)
    p.add_argument("--seq-len", type=int, default=defaults.seq_len)
    p.add_argument("--horizon", type=int, default=defaults.horizon)
    p.add_argument("--lr", type=float, default=defaults.lr)
    p.add_argument("--channels", type=int, default=defaults.channels)
    p.add_argument("--rank", type=int, default=defaults.rank)
    p.add_argument("--heads", type=int, default=defaults.heads)
    p.add_argument("--topk", type=int, default=defaults.topk)
    p.add_argument("--attn-neighbours", type=int, default=defaults.attn_neighbours)
    p.add_argument("--train-stride", type=int, default=defaults.train_stride)
    p.add_argument("--max-train-windows", type=int, default=defaults.max_train_windows)
    p.add_argument("--max-val-windows", type=int, default=defaults.max_val_windows)
    p.add_argument("--no-sattn", action="store_true", default=defaults.no_sattn)
    p.add_argument("--no-graph", action="store_true", default=defaults.no_graph)
    p.add_argument("--dense-attn", action="store_true", default=defaults.dense_attn)
    p.add_argument("--static-graph", action="store_true", default=defaults.static_graph)
    p.add_argument("--add-fusion", action="store_true", default=defaults.add_fusion)
    p.add_argument("--no-residual-base", dest="residual_base", action="store_false", default=defaults.residual_base)
    p.add_argument("--use-region", action="store_true", default=defaults.use_region)
    p.add_argument("--n-regions", type=int, default=defaults.n_regions)
    p.add_argument("--geo-weight", type=float, default=defaults.geo_weight)
    p.add_argument("--use-moe", action="store_true", default=defaults.use_moe)
    p.add_argument("--moe-aux-weight", type=float, default=defaults.moe_aux_weight)
    p.add_argument("--multihop", action="store_true", default=defaults.multihop)
    p.add_argument("--vel-pool", action="store_true", default=defaults.vel_pool)
    p.add_argument("--use-st-interleave", action="store_true", default=defaults.use_st_interleave)
    p.add_argument("--st-cheb-v5", action="store_true", default=defaults.st_cheb_v5)
    p.add_argument("--use-phys-inp", action="store_true", default=defaults.use_phys_inp)
    p.add_argument("--use-horizon-dec", action="store_true", default=defaults.use_horizon_dec)
    p.add_argument("--use-horizon-dec-v5", action="store_true", default=defaults.use_horizon_dec_v5)
    p.add_argument("--use-het-cov", action="store_true", default=defaults.use_het_cov)
    p.add_argument("--directed-gconv", action="store_true", default=defaults.directed_gconv)
    p.add_argument("--random-region-partition", action="store_true", default=defaults.random_region_partition)
    p.add_argument("--uniform-moe-gate", action="store_true", default=defaults.uniform_moe_gate)
    p.add_argument("--stage-a-loss", default=defaults.stage_a_loss, choices=["diag_nll", "mse", "mae", "huber"])
    p.add_argument("--device", default=defaults.device, choices=["auto", "cuda", "cpu"])
    p.add_argument("--seed", type=int, default=defaults.seed)

    ns = p.parse_args()
    cfg = UDGCNConfig()
    for k, v in vars(ns).items():
        if hasattr(cfg, k):
            setattr(cfg, k, v)
    return cfg


def main() -> None:
    cfg = parse_args()
    set_seed(cfg.seed)
    device = resolve_device(cfg.device)

    data_dir = cfg.resolve_data_dir()
    out_dir = cfg.resolve_out_dir()
    out_dir.mkdir(parents=True, exist_ok=True)
    npz_path = data_dir / "dataset.npz"
    if not npz_path.exists():
        raise FileNotFoundError(f"Dataset not found: {npz_path}")

    tr = load_split(npz_path, "train", cfg.seq_len, cfg.horizon)
    va = load_split(npz_path, "val", cfg.seq_len, cfg.horizon)
    n_nodes = tr.data.shape[1]

    # Leak-free static correlation prior computed strictly on training split
    corr = train_segment_correlation(tr)
    static_adj = torch.from_numpy(np.clip(corr, 0.0, None)).float()
    static_adj.fill_diagonal_(0.0)

    region_assign_t = None
    region_adj_t = None
    if cfg.use_region:
        r_assign, r_adj = build_region_clusters(
            tr,
            corr,
            n_regions=cfg.n_regions,
            geo_weight=cfg.geo_weight,
            seed=cfg.seed,
            random_partition=cfg.random_region_partition,
        )
        region_assign_t = torch.from_numpy(r_assign).long()
        region_adj_t = torch.from_numpy(r_adj).float()
        np.savez(out_dir / "region_clusters.npz", assign=r_assign, region_adj=r_adj)
        counts = np.bincount(r_assign, minlength=cfg.n_regions).tolist()
        part_mode = "Random partition" if cfg.random_region_partition else "Spectral clustering"
        print(
            f"[Region Macro-Graph] {part_mode} K={cfg.n_regions} "
            f"(geo_weight={cfg.geo_weight}) | cluster sizes={counts}"
        )

    model = UDGCN(
        n_nodes=n_nodes,
        seq_len=cfg.seq_len,
        horizon=cfg.horizon,
        channels=cfg.channels,
        rank=cfg.rank,
        heads=cfg.heads,
        topk=cfg.topk,
        attn_neighbours=cfg.attn_neighbours,
        dropout=cfg.dropout,
        static_adj=static_adj,
        residual_base=cfg.residual_base,
        use_region=cfg.use_region,
        n_regions=cfg.n_regions,
        region_assign=region_assign_t,
        region_adj=region_adj_t,
        use_moe=cfg.use_moe,
        multihop=cfg.multihop,
        vel_pool=cfg.vel_pool,
        use_st_interleave=cfg.use_st_interleave,
        st_cheb_v5=cfg.st_cheb_v5,
        use_phys_inp=cfg.use_phys_inp,
        use_horizon_dec=cfg.use_horizon_dec,
        use_horizon_dec_v5=cfg.use_horizon_dec_v5,
        use_het_cov=cfg.use_het_cov,
        directed_gconv=cfg.directed_gconv,
        uniform_moe_gate=cfg.uniform_moe_gate,
    ).to(device)

    if cfg.no_sattn:
        model.ablate["no_sattn"] = True
    if cfg.no_graph:
        model.ablate["no_graph"] = True
    if cfg.dense_attn:
        model.ablate["dense_attn"] = True
    if cfg.static_graph:
        model.ablate["static_graph"] = True
    if cfg.add_fusion:
        model.ablate["add_fusion"] = True

    tr_loader = FastTensorLoader(
        tr, cfg.batch_size, device, shuffle=True,
        stride=cfg.train_stride, max_windows=cfg.max_train_windows or None,
    )
    va_loader = FastTensorLoader(
        va, cfg.batch_size, device, shuffle=False,
        stride=cfg.val_stride, max_windows=cfg.max_val_windows or None,
    )

    n_params = sum(p.numel() for p in model.parameters())
    print(f"[UDGCN Setup] region={cfg.region} | device={device} | sites={n_nodes} | "
          f"params={n_params:,} | train_win={tr_loader.num_windows:,} | val_win={va_loader.num_windows:,}")
    if model.ablate:
        print(f"[Ablation] active flags: {model.ablate}")

    all_history = []
    stage_a_ckpt = out_dir / "stage_a_best.pt"

    if cfg.stage == "joint":
        print("\n" + "=" * 72)
        print(f"[Single-Stage Joint NLL Ablation] ({cfg.epochs_a} epochs, MSE warmup={cfg.mse_warmup_epochs})")
        print("=" * 72)
        model.unfreeze_all()
        opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(cfg.epochs_a, 1))
        best_nll = float("inf")
        no_improve = 0
        joint_ckpt = out_dir / "best.pt"
        for epoch in range(1, cfg.epochs_a + 1):
            model.train()
            t0 = time.time()
            loss_sum, n_batches = 0.0, 0
            is_warmup = epoch <= cfg.mse_warmup_epochs
            for x, y in tr_loader:
                mu, u, d = model(x)
                if is_warmup:
                    loss = torch.mean((mu - y) ** 2)
                else:
                    loss = gaussian_nll(y, mu, u, d)
                    if cfg.cov_l2 > 0:
                        loss = loss + cfg.cov_l2 * u.pow(2).mean()
                    if model.last_aux_loss is not None and cfg.moe_aux_weight > 0:
                        loss = loss + (cfg.moe_aux_weight * model.n_nodes) * model.last_aux_loss
                opt.zero_grad(set_to_none=True)
                loss.backward()
                if cfg.grad_clip > 0:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
                opt.step()
                loss_sum += float(loss.detach().item())
                n_batches += 1
            sched.step()
            val = evaluate_val(
                model, va_loader, tr.capacity, device,
                zero_lowrank=False, day_threshold_mw=cfg.day_threshold_mw,
            )
            rec = {
                "stage": "Joint",
                "epoch": epoch,
                "mode": "MSE-warmup" if is_warmup else "Joint-NLL",
                "train_loss": loss_sum / max(n_batches, 1),
                **val,
                "sec": round(time.time() - t0, 2),
            }
            all_history.append(rec)
            eligible = (not is_warmup) or (epoch == cfg.epochs_a)
            improved = eligible and (val["joint_nll"] < best_nll - 1e-3)
            if improved:
                best_nll = val["joint_nll"]
                no_improve = 0
                rec["best"] = True
                torch.save(
                    {
                        "stage": "Joint",
                        "epoch": epoch,
                        "model": model.state_dict(),
                        "config": cfg.to_dict(),
                        "n_nodes": model.n_nodes,
                        "corr": corr,
                        "val": val,
                    },
                    joint_ckpt,
                )
            elif eligible:
                no_improve += 1
            mark = " *" if improved else ""
            print(
                f"[J ep {epoch:02d}/{cfg.epochs_a:02d} | {rec['mode']:10s}] "
                f"loss={rec['train_loss']:8.4f} | val_nll={val['joint_nll']:8.2f} | "
                f"day_MAE={val['day_mae_mw']:.4f} MW | day_CRPS={val['day_crps']:.5f} ({rec['sec']:.1f}s){mark}",
                flush=True,
            )
            if cfg.patience > 0 and eligible and no_improve >= cfg.patience:
                print(f"[Joint early stop] No val Joint-NLL gain for {cfg.patience} epochs.", flush=True)
                break

    if cfg.stage in ("both", "a"):
        stage_a_ckpt, hist_a = run_stage_a(
            model, tr_loader, va_loader, tr.capacity, corr, cfg, out_dir, device
        )
        all_history.extend(hist_a)

    if cfg.stage in ("both", "b"):
        if not stage_a_ckpt.exists():
            raise FileNotFoundError(
                f"Stage B requires Stage A checkpoint at {stage_a_ckpt}. Run --stage a or --stage both first."
            )
        _, hist_b = run_stage_b(
            model, stage_a_ckpt, tr_loader, va_loader, tr.capacity, corr, cfg, out_dir, device
        )
        all_history.extend(hist_b)

    (out_dir / "history.json").write_text(json.dumps(all_history, indent=2), encoding="utf-8")
    (out_dir / "config.json").write_text(json.dumps(cfg.to_dict(), indent=2), encoding="utf-8")
    print(f"\n[All Done] Logs & checkpoints saved in: {out_dir}")


if __name__ == "__main__":
    main()

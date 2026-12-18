"""HANDOFF.md Section 6.1 (Ablations) & 6.4 (Sensitivity) Experiment Suite for UDGCN v5.

Strictly obeys the v5_fair protocol across every variant (zero GPS, pure 24h MSE Stage A
with val_mse ES, frozen Stage B with Joint-NLL ES, identical budget & canonical evaluation):

  --part rank:
      Low-rank covariance sensitivity R in {0, 2, 4, 8, 16} on BOTH Eastern & Western.
      Reuses frozen v5_fair/stage_a_best.pt (mu_diff == 0.0 across all R).
      R=0 serves directly as Ablation #5 (Diag-Only UQ) and caches Diag-Only H8 fleet PI.
      R=4 directly reuses runs/{eastern,western}_v5_fair/.

  --part ablations:
      4 retrained core ablations on BOTH Eastern & Western:
        1. ab_no_region     : w/o RegionMacroGraph (use_region=False)
        2. ab_no_moe        : w/o DynamicMoE (use_moe=False)
        3. ab_no_st_phys    : w/o Interleaved ST & PhysInp (use_st_interleave=False, st_cheb_v5=False, use_phys_inp=False)
        4. ab_single_stage  : Single-Stage Joint (No Freeze, --stage joint)
      Merges #1-#4 + #5 (Diag-Only R=0) + #6 (24h Calibration) + Full UDGCN v5 into:
        runs/v5_ablation_summary.json

  --part regions:
      Macro-region count sensitivity N_R in {4, 8, 12, 16} on Eastern (N_R=12 reuses v5_fair).
      Merges Rank sweep + N_R sweep into:
        runs/v5_sensitivity_summary.json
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

from config import UDGCNConfig  # noqa: E402
from run_v5_experiment import V5_UNIFORM_CFG, canonical_evaluate_v5, load_model_from_dir  # noqa: E402
from src.data import FastTensorLoader, load_split  # noqa: E402
from src.losses import gaussian_nll  # noqa: E402
from src.metrics import Z90  # noqa: E402
from src.model import UDGCN, fleet_variance, marginal_variance  # noqa: E402
from train import evaluate_val, set_seed  # noqa: E402

REGIONS = ["eastern", "western"]


def _build_v5_cmd(region: str, out_dir: Path, overrides: dict) -> list[str]:
    cfg = {**V5_UNIFORM_CFG, **overrides}
    stage = str(cfg.pop("stage", "both"))
    cmd = [
        sys.executable,
        str(ROOT / "train.py"),
        "--region", region,
        "--out-dir", str(out_dir),
        "--stage", stage,
        "--stage-a-loss", str(cfg["stage_a_loss"]),
        "--epochs-a", str(cfg["epochs_a"]),
        "--epochs-b", str(cfg["epochs_b"]),
        "--patience", str(cfg["patience"]),
        "--batch-size", str(cfg["batch_size"]),
        "--lr", str(cfg["lr"]),
        "--channels", str(cfg["channels"]),
        "--heads", str(cfg["heads"]),
        "--rank", str(cfg["rank"]),
        "--topk", str(cfg["topk"]),
        "--attn-neighbours", str(cfg["attn_neighbours"]),
        "--train-stride", str(cfg["train_stride"]),
        "--max-val-windows", str(cfg["max_val_windows"]),
        "--seed", str(cfg["seed"]),
        "--n-regions", str(cfg["n_regions"]),
        "--geo-weight", str(cfg["geo_weight"]),
        "--moe-aux-weight", str(cfg["moe_aux_weight"]),
    ]
    flag_map = {
        "use_region": "--use-region",
        "use_moe": "--use-moe",
        "multihop": "--multihop",
        "vel_pool": "--vel-pool",
        "use_st_interleave": "--use-st-interleave",
        "st_cheb_v5": "--st-cheb-v5",
        "use_phys_inp": "--use-phys-inp",
        "use_horizon_dec_v5": "--use-horizon-dec-v5",
        "use_het_cov": "--use-het-cov",
        "directed_gconv": "--directed-gconv",
    }
    for k, flg in flag_map.items():
        if cfg.get(k, False):
            cmd.append(flg)
    return cmd


def _run_train_if_needed(region: str, out_dir: Path, overrides: dict, label: str) -> None:
    if (out_dir / "best.pt").exists():
        print(f"[SKIP TRAIN] {label} ({region}) already exists at {out_dir / 'best.pt'}", flush=True)
        return
    out_dir.mkdir(parents=True, exist_ok=True)
    cmd = _build_v5_cmd(region, out_dir, overrides)
    print(f"\n{'#' * 78}\n[TRAIN {label}] region={region} -> {out_dir}\n{'#' * 78}", flush=True)
    t0 = time.time()
    proc = subprocess.run(cmd, cwd=str(ROOT))
    if proc.returncode != 0:
        raise RuntimeError(f"Training failed for {label}/{region} (rc={proc.returncode})")
    print(f"[DONE TRAIN {label}] {region} in {time.time() - t0:.1f}s", flush=True)


def _train_stage_b_custom_rank(region: str, rank: int, out_dir: Path, device: torch.device) -> None:
    """Freeze exact v5_fair Stage-A backbone & mean, train Stage B with rank R (R=0 -> zero_lowrank)."""
    if (out_dir / "best.pt").exists():
        print(f"[SKIP STAGE-B RANK] {region} R={rank} already exists at {out_dir / 'best.pt'}", flush=True)
        return

    out_dir.mkdir(parents=True, exist_ok=True)
    src_dir = ROOT / "runs" / f"{region}_v5_fair"
    ck_a = torch.load(src_dir / "stage_a_best.pt", map_location=device, weights_only=False)
    cfg_dict = dict(ck_a["config"])
    corr = ck_a["corr"]
    n_nodes = int(ck_a["n_nodes"])

    # Copy region_clusters.npz so load_model_from_dir works seamlessly
    rc_src = src_dir / "region_clusters.npz"
    if rc_src.exists():
        (out_dir / "region_clusters.npz").write_bytes(rc_src.read_bytes())
    rc = np.load(rc_src)
    region_assign_t = torch.from_numpy(rc["assign"]).long()
    region_adj_t = torch.from_numpy(rc["region_adj"]).float()

    zero_lr = (rank == 0)
    eff_rank = 1 if zero_lr else int(rank)
    cfg_dict["rank"] = eff_rank
    cfg_dict["out_dir"] = str(out_dir)

    static_adj = torch.from_numpy(np.clip(corr, 0.0, None)).float()
    static_adj.fill_diagonal_(0.0)

    set_seed(int(cfg_dict.get("seed", 42)))
    model = UDGCN(
        n_nodes=n_nodes,
        seq_len=int(cfg_dict["seq_len"]),
        horizon=int(cfg_dict["horizon"]),
        channels=int(cfg_dict["channels"]),
        rank=eff_rank,
        heads=int(cfg_dict["heads"]),
        topk=int(cfg_dict["topk"]),
        attn_neighbours=int(cfg_dict["attn_neighbours"]),
        dropout=float(cfg_dict["dropout"]),
        static_adj=static_adj,
        residual_base=bool(cfg_dict.get("residual_base", True)),
        use_region=True,
        n_regions=int(cfg_dict["n_regions"]),
        region_assign=region_assign_t,
        region_adj=region_adj_t,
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

    # Load all Stage-A weights except cov_modes (shape depends on R)
    sd_a = {k: v for k, v in ck_a["model"].items() if k != "cov_modes"}
    missing, unexpected = model.load_state_dict(sd_a, strict=False)
    assert missing == ["cov_modes"] and not unexpected, f"Unexpected keys: {missing}, {unexpected}"
    if zero_lr:
        model.ablate["zero_lowrank"] = True

    n_tr, n_fr = model.freeze_predictor_for_stage_b()
    print(f"\n{'=' * 72}\n[Stage-B Rank Sweep] region={region} R={rank} (zero_lr={zero_lr}) | "
          f"trainable={n_tr}, frozen={n_fr} | params={sum(p.numel() for p in model.parameters()):,}\n{'=' * 72}", flush=True)

    npz_path = ROOT / "data" / region / "dataset.npz"
    tr = load_split(npz_path, "train", 16, 16)
    va = load_split(npz_path, "val", 16, 16)
    tr_loader = FastTensorLoader(tr, 64, device, shuffle=True, stride=4)
    va_loader = FastTensorLoader(va, 64, device, shuffle=False, stride=1, max_windows=4000)

    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=1e-3, weight_decay=1e-4)
    epochs_b = 20
    patience = 5
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs_b)

    best_nll = float("inf")
    no_improve = 0
    history = []
    ckpt_path = out_dir / "best.pt"

    for epoch in range(1, epochs_b + 1):
        model.train()
        t0 = time.time()
        loss_sum, n_batches = 0.0, 0
        for x, y in tr_loader:
            mu, u, d = model(x)
            if zero_lr:
                u = u * 0.0
            loss = gaussian_nll(y, mu, u, d)
            if not zero_lr:
                loss = loss + 1e-3 * u.pow(2).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            loss_sum += float(loss.detach().item())
            n_batches += 1
        sched.step()

        val = evaluate_val(model, va_loader, tr.capacity, device, zero_lowrank=zero_lr, day_threshold_mw=0.5)
        rec = {
            "stage": "B",
            "epoch": epoch,
            "mode": "Diag-NLL" if zero_lr else "Joint-NLL",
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
            save_sd = {k: v.clone() for k, v in model.state_dict().items()}
            if zero_lr:
                save_sd["cov_modes"].zero_()
            torch.save(
                {
                    "stage": "B",
                    "epoch": epoch,
                    "model": save_sd,
                    "config": {**cfg_dict, "zero_lowrank": zero_lr, "effective_rank": rank},
                    "n_nodes": n_nodes,
                    "corr": corr,
                    "val": val,
                },
                ckpt_path,
            )
        else:
            no_improve += 1
        mark = " *" if improved else ""
        print(
            f"[R={rank:2d} ep {epoch:02d}/{epochs_b:02d}] loss={rec['train_loss']:8.4f} | "
            f"val_nll={val['joint_nll']:8.2f} | day_MAE={val['day_mae_mw']:.4f} | "
            f"day_CRPS={val['day_crps']:.5f} ({rec['sec']:.1f}s){mark}",
            flush=True,
        )
        if no_improve >= patience:
            print(f"[R={rank} early stop] No val_nll gain for {patience} epochs.", flush=True)
            break

    (out_dir / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    (out_dir / "config.json").write_text(json.dumps(cfg_dict, indent=2), encoding="utf-8")
    del model, tr_loader, va_loader
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()


@torch.no_grad()
def _cache_diag_fleet_traj(region: str, diag_dir: Path, device: torch.device) -> None:
    """Append UDGCN v5 (Diag-Only) H8 fleet PI trajectories into v5_plot_cache_{region}.npz."""
    cache_path = ROOT / "runs" / f"v5_plot_cache_{region}.npz"
    if not cache_path.exists():
        return
    npz_path = ROOT / "data" / region / "dataset.npz"
    va = load_split(npz_path, "val", 16, 16)
    te = load_split(npz_path, "test", 16, 16)
    model, _ = load_model_from_dir(diag_dir, device)
    model.ablate["zero_lowrank"] = True
    cap_d = torch.from_numpy(te.capacity).double().to(device)
    tot_cap = float(te.capacity.sum())

    va_loader = FastTensorLoader(va, 128, device, shuffle=False)
    ratios = []
    for x, y in va_loader:
        mu, u, d = model(x)
        mu_c = mu.clamp(0.0, 1.0)
        sig = marginal_variance(u, d).clamp_min(1e-12).sqrt()
        dm = (y.double() * cap_d[None, None, :]) > 0.5
        if dm.any():
            ratios.append(((y - mu_c).abs() / sig)[dm].cpu())
    tau_day = float(np.quantile(torch.cat(ratios).numpy(), 0.90)) / Z90

    te_loader = FastTensorLoader(te, 128, device, shuffle=False)
    fl_mu, fl_lo, fl_hi = [], [], []
    for x, y in te_loader:
        mu, u, d = model(x)
        mu_c = mu.clamp(0.0, 1.0)
        u_cal = u * tau_day
        d_cal = d * (tau_day ** 2)
        mu_fl = (mu_c.double() * cap_d[None, None, :]).sum(dim=-1)
        sig_fl = fleet_variance(u_cal.double(), d_cal.double(), cap_d).clamp_min(1e-12).sqrt()
        lo_fl = (mu_fl - Z90 * sig_fl).clamp_min(0.0)
        hi_fl = (mu_fl + Z90 * sig_fl).clamp_max(1.05 * tot_cap)
        fl_mu.append(mu_fl[:, 7].float().cpu().numpy())
        fl_lo.append(lo_fl[:, 7].float().cpu().numpy())
        fl_hi.append(hi_fl[:, 7].float().cpu().numpy())

    data = dict(np.load(cache_path))
    data["fl_mu_diag"] = np.concatenate(fl_mu)
    data["fl_lo_diag"] = np.concatenate(fl_lo)
    data["fl_hi_diag"] = np.concatenate(fl_hi)
    np.savez_compressed(cache_path, **data)
    print(f"[Updated Plot Cache with Diag-Only] {cache_path}", flush=True)
    del model
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()


def _extract_compact_row(res: dict, tag: str, variant: str) -> dict:
    return {
        "region": res["region"],
        "tag": tag,
        "variant": variant,
        "Params": res["efficiency"]["Params"],
        "Infer_ms": res["efficiency"]["Infer_ms_per_batch64"],
        "Peak_VRAM_MB": res["efficiency"]["Peak_VRAM_MB"],
        "tau_day": res["tau_day"],
        "H4_MAE": res["horizons"]["H4"]["MAE"],
        "H8_MAE": res["horizons"]["H8"]["MAE"],
        "H16_MAE": res["horizons"]["H16"]["MAE"],
        "ALL_MAE": res["horizons"]["ALL"]["MAE"],
        "ALL_RMSE": res["horizons"]["ALL"]["RMSE"],
        "CloudRamp_MAE": res["regimes"]["CloudRamp"]["MAE"],
        "ALL_CRPS": res["horizons"]["ALL"]["CRPS"],
        "ALL_PICP90": res["horizons"]["ALL"]["PICP90"],
        "ALL_Winkler90": res["horizons"]["ALL"]["Winkler90_MW"],
        "Fleet_MAE": res["fleet"]["Fleet_MAE_MW"],
        "Fleet_CRPS": res["fleet"]["Fleet_CRPS_MW"],
        "Fleet_PICP90": res["fleet"]["Fleet_PICP90_pct"],
        "Fleet_MPIW": res["fleet"]["Fleet_MPIW_MW"],
        "Fleet_Winkler90": res["fleet"]["Fleet_Winkler90_MW"],
        "Joint_NLL": res["fleet"]["Joint_NLL_nats"],
        "Corr_Alignment_r": res["fleet"]["Corr_Alignment_r"],
    }


def run_rank_sweep(device: torch.device) -> list[dict]:
    v5_full = {r["region"]: r for r in json.loads((ROOT / "runs" / "v5_fair_summary.json").read_text(encoding="utf-8"))}
    rows = []
    for reg in REGIONS:
        for r_val in (0, 2, 4, 8, 16):
            if r_val == 4:
                res = v5_full[reg]
                row = _extract_compact_row(res, "rank4", "R=4 (Default)")
                row["rank"] = 4
                rows.append(row)
                continue
            tag = "ab_diag_only" if r_val == 0 else f"rank{r_val}"
            out_dir = ROOT / "runs" / f"{reg}_v5_{tag}"
            _train_stage_b_custom_rank(reg, r_val, out_dir, device)
            res = canonical_evaluate_v5(reg, out_dir, device)
            if r_val == 0:
                res["fleet"]["Corr_Alignment_r"] = 0.0
                _cache_diag_fleet_traj(reg, out_dir, device)
            label = "Diag-Only UQ (R=0)" if r_val == 0 else f"R={r_val}"
            row = _extract_compact_row(res, tag, label)
            row["rank"] = r_val
            rows.append(row)
            print(
                f"  [RANK {reg} R={r_val:2d}] ALL_MAE={row['ALL_MAE']:.4f} CRPS={row['ALL_CRPS']:.5f} "
                f"FlPICP={row['Fleet_PICP90']:.2f}% FlWink={row['Fleet_Winkler90']:.2f} "
                f"NLL={row['Joint_NLL']:.2f} r={row['Corr_Alignment_r']:.4f}",
                flush=True,
            )
    out_p = ROOT / "runs" / "v5_rank_sweep_summary.json"
    out_p.write_text(json.dumps(rows, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[SAVED] {out_p}", flush=True)
    return rows


def run_ablations(device: torch.device) -> list[dict]:
    v5_full = {r["region"]: r for r in json.loads((ROOT / "runs" / "v5_fair_summary.json").read_text(encoding="utf-8"))}
    specs = [
        ("ab_no_region", "w/o RegionMacroGraph", {"use_region": False}),
        ("ab_no_moe", "w/o DynamicMoE", {"use_moe": False}),
        (
            "ab_no_st_phys",
            "w/o Interleaved ST & PhysInp",
            {"use_st_interleave": False, "st_cheb_v5": False, "use_phys_inp": False},
        ),
        ("ab_single_stage", "Single-Stage Joint (No Freeze)", {"stage": "joint"}),
    ]

    # Load R=0 (Diag-Only) & cal24h if present
    rank_p = ROOT / "runs" / "v5_rank_sweep_summary.json"
    diag_by_reg = {}
    if rank_p.exists():
        for r in json.loads(rank_p.read_text(encoding="utf-8")):
            if r["rank"] == 0:
                diag_by_reg[r["region"]] = r

    cal24_p = ROOT / "runs" / "v5_ablation_cal24h.json"
    cal24_by_reg = {}
    if cal24_p.exists():
        for r in json.loads(cal24_p.read_text(encoding="utf-8")):
            cal24_by_reg[r["region"]] = r

    all_rows = []
    for reg in REGIONS:
        for tag, variant, overrides in specs:
            out_dir = ROOT / "runs" / f"{reg}_v5_{tag}"
            _run_train_if_needed(reg, out_dir, overrides, variant)
            res = canonical_evaluate_v5(reg, out_dir, device)
            row = _extract_compact_row(res, tag, variant)
            all_rows.append(row)
            print(
                f"  [ABLATION {reg} | {variant:<30}] ALL_MAE={row['ALL_MAE']:.4f} RampMAE={row['CloudRamp_MAE']:.4f} "
                f"CRPS={row['ALL_CRPS']:.5f} FlPICP={row['Fleet_PICP90']:.2f}% "
                f"FlWink={row['Fleet_Winkler90']:.2f} NLL={row['Joint_NLL']:.2f}",
                flush=True,
            )

        # Ensure #5 Diag-Only UQ (R=0) is included
        if reg in diag_by_reg:
            all_rows.append(diag_by_reg[reg])
        else:
            diag_dir = ROOT / "runs" / f"{reg}_v5_ab_diag_only"
            _train_stage_b_custom_rank(reg, 0, diag_dir, device)
            res = canonical_evaluate_v5(reg, diag_dir, device)
            res["fleet"]["Corr_Alignment_r"] = 0.0
            row = _extract_compact_row(res, "ab_diag_only", "Diag-Only UQ (R=0)")
            row["rank"] = 0
            all_rows.append(row)

        # Include #6 24h Calibration
        if reg in cal24_by_reg:
            c24 = cal24_by_reg[reg]
            full_r = v5_full[reg]
            all_rows.append({
                "region": reg,
                "tag": "ab_cal24h",
                "variant": "24h Calibration (w/o Daylight Cal)",
                "Params": full_r["efficiency"]["Params"],
                "Infer_ms": full_r["efficiency"]["Infer_ms_per_batch64"],
                "Peak_VRAM_MB": full_r["efficiency"]["Peak_VRAM_MB"],
                "tau_day": c24["tau_24h"],
                "H4_MAE": full_r["horizons"]["H4"]["MAE"],
                "H8_MAE": full_r["horizons"]["H8"]["MAE"],
                "H16_MAE": full_r["horizons"]["H16"]["MAE"],
                "ALL_MAE": c24["ALL_MAE"],
                "ALL_RMSE": c24["ALL_RMSE"],
                "CloudRamp_MAE": c24["CloudRamp_MAE"],
                "ALL_CRPS": c24["ALL_CRPS"],
                "ALL_PICP90": c24["ALL_PICP90"],
                "ALL_Winkler90": c24["ALL_Winkler90"],
                "Fleet_MAE": full_r["fleet"]["Fleet_MAE_MW"],
                "Fleet_CRPS": full_r["fleet"]["Fleet_CRPS_MW"],
                "Fleet_PICP90": c24["Fleet_PICP90"],
                "Fleet_MPIW": c24["Fleet_MPIW_MW"],
                "Fleet_Winkler90": c24["Fleet_Winkler90"],
                "Joint_NLL": c24["Joint_NLL"],
                "Corr_Alignment_r": c24["Corr_Alignment_r"],
            })

        # Full UDGCN v5 baseline row
        all_rows.append(_extract_compact_row(v5_full[reg], "full_v5", "Full UDGCN v5 (Ours)"))

    out_p = ROOT / "runs" / "v5_ablation_summary.json"
    out_p.write_text(json.dumps(all_rows, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[SAVED] {out_p}", flush=True)
    return all_rows


def run_region_sweep(device: torch.device) -> list[dict]:
    v5_full = {r["region"]: r for r in json.loads((ROOT / "runs" / "v5_fair_summary.json").read_text(encoding="utf-8"))}
    rows = []
    for nr in (4, 8, 12, 16):
        if nr == 12:
            row = _extract_compact_row(v5_full["eastern"], "nr12", "N_R=12 (Default)")
            row["n_regions"] = 12
            rows.append(row)
            continue
        tag = f"nr{nr}"
        out_dir = ROOT / "runs" / f"eastern_v5_{tag}"
        _run_train_if_needed("eastern", out_dir, {"n_regions": nr}, f"Macro-Region N_R={nr}")
        res = canonical_evaluate_v5("eastern", out_dir, device)
        row = _extract_compact_row(res, tag, f"N_R={nr}")
        row["n_regions"] = nr
        rows.append(row)
        print(
            f"  [REGION eastern N_R={nr:2d}] ALL_MAE={row['ALL_MAE']:.4f} RampMAE={row['CloudRamp_MAE']:.4f} "
            f"CRPS={row['ALL_CRPS']:.5f} FlPICP={row['Fleet_PICP90']:.2f}% FlWink={row['Fleet_Winkler90']:.2f}",
            flush=True,
        )

    rank_p = ROOT / "runs" / "v5_rank_sweep_summary.json"
    rank_rows = json.loads(rank_p.read_text(encoding="utf-8")) if rank_p.exists() else []
    sens_bundle = {"rank_sweep": rank_rows, "eastern_n_regions_sweep": rows}
    out_p = ROOT / "runs" / "v5_sensitivity_summary.json"
    out_p.write_text(json.dumps(sens_bundle, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[SAVED] {out_p}", flush=True)
    return rows


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--part", choices=["rank", "ablations", "regions", "all"], default="all")
    args = p.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Section 6 Suite] part={args.part} | device={device}", flush=True)
    if args.part in ("rank", "all"):
        run_rank_sweep(device)
    if args.part in ("ablations", "all"):
        run_ablations(device)
    if args.part in ("regions", "all"):
        run_region_sweep(device)
    print("\n[SECTION 6 SUITE COMPLETE]", flush=True)


if __name__ == "__main__":
    main()

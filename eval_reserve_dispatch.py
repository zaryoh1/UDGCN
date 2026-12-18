"""Operational Spinning-Reserve & Intra-Hour Dispatch Impact Evaluation (NREL East & West).

Uses EXISTING saved checkpoints (zero retraining) to evaluate how fleet-level 90% PIs
translate into intra-hour spinning-reserve sizing, upward deficit risk (cloud-ramp shortfall),
expected unserved ramp power, and asymmetric ISO reserve-plus-imbalance operating cost:

  R_up  = mu_fl - L_fl     (upward spinning reserve, covers unexpected PV drops)
  R_dn  = U_fl - mu_fl     (downward reserve, covers unexpected PV surges)
  S_up  = max(0, L_fl - y_fl)   (unserved upward deficit -> fast-start / scarcity penalty)
  S_dn  = max(0, y_fl - U_fl)   (excess upward surge -> inverter curtailment / imbalance)

Asymmetric ISO dispatch cost ($/h):
  c_res    = $10 / (MW*h)   spinning reserve capacity holding price
  c_pen_up = $200 / (MW*h)  upward deficit emergency penalty (20x holding; also sweep 10x & 40x)
  c_pen_dn = $50 / (MW*h)   downward excess / curtailment penalty (5x holding)

Also evaluates a static utility heuristic (Fixed +/-10% of scheduled fleet PV output)
on top of UDGCN's point forecast as an operational engineering benchmark.
"""
from __future__ import annotations

import gc
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import torch

PROJ_ROOT = Path(__file__).resolve().parent
CODE_ROOT = PROJ_ROOT
BASELINES_ROOT = PROJ_ROOT / "baselines"
DATA_ROOT = CODE_ROOT / "data"

sys.path.insert(0, str(CODE_ROOT))

from src.data import FastTensorLoader, load_split
from src.metrics import Z90
from src.model import UDGCN, fleet_variance, marginal_variance

C_RES = 10.0       # $/MWh reserve holding
C_PEN_UP = 200.0   # $/MWh upward deficit penalty (default 20x)
C_PEN_DN = 50.0    # $/MWh downward excess/curtailment penalty (5x)


def load_baseline_builder(folder_name: str):
    model_py = BASELINES_ROOT / folder_name / "model.py"
    mod_name = f"res_baseline_{folder_name}"
    spec = importlib.util.spec_from_file_location(mod_name, str(model_py))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    spec.loader.exec_module(mod)
    return mod.build_model


def load_udgcn_v5(region: str, device: torch.device) -> UDGCN:
    out_dir = CODE_ROOT / "runs" / f"{region}_v5_fair"
    ck = torch.load(out_dir / "best.pt", map_location=device, weights_only=False)
    cfg = ck.get("config", {})
    corr = ck["corr"]
    static_adj = torch.from_numpy(np.clip(corr, 0.0, None)).float()
    static_adj.fill_diagonal_(0.0)
    rc = np.load(out_dir / "region_clusters.npz")
    model = UDGCN(
        n_nodes=int(ck["n_nodes"]),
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
        use_region=True,
        n_regions=int(cfg.get("n_regions", 12)),
        region_assign=torch.from_numpy(rc["assign"]).long(),
        region_adj=torch.from_numpy(rc["region_adj"]).float(),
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
    model.load_state_dict(ck["model"])
    model.eval()
    return model


def summarize_dispatch(
    name: str,
    y_fl: np.ndarray,
    mu_fl: np.ndarray,
    lo_fl: np.ndarray,
    hi_fl: np.ndarray,
    active_mask: np.ndarray,
    ramp_mask: np.ndarray,
) -> dict:
    """All inputs shape [W, H] in MW; active_mask [W, H], ramp_mask [W, H]."""
    def _calc(m: np.ndarray) -> dict:
        y = y_fl[m]
        mu = mu_fl[m]
        lo = lo_fl[m]
        hi = hi_fl[m]
        r_up = np.maximum(0.0, mu - lo)
        r_dn = np.maximum(0.0, hi - mu)
        s_up = np.maximum(0.0, lo - y)
        s_dn = np.maximum(0.0, y - hi)

        cost_20 = C_RES * (r_up + r_dn) + 200.0 * s_up + C_PEN_DN * s_dn
        cost_10 = C_RES * (r_up + r_dn) + 100.0 * s_up + C_PEN_DN * s_dn
        cost_40 = C_RES * (r_up + r_dn) + 400.0 * s_up + C_PEN_DN * s_dn

        return {
            "n_steps": int(m.sum()),
            "R_up_MW": round(float(r_up.mean()), 2),
            "R_dn_MW": round(float(r_dn.mean()), 2),
            "R_tot_MW": round(float((r_up + r_dn).mean()), 2),
            "P_def_up_pct": round(float(100.0 * (s_up > 1e-6).mean()), 2),
            "P_def_any_pct": round(float(100.0 * ((s_up > 1e-6) | (s_dn > 1e-6)).mean()), 2),
            "E_def_up_MW": round(float(s_up.mean()), 2),
            "E_def_tot_MW": round(float((s_up + s_dn).mean()), 2),
            "Max_def_up_MW": round(float(s_up.max()), 1),
            "Cost_10x_USD_h": round(float(cost_10.mean()), 1),
            "Cost_20x_USD_h": round(float(cost_20.mean()), 1),
            "Cost_40x_USD_h": round(float(cost_40.mean()), 1),
        }

    return {
        "model": name,
        "all_daylight": _calc(active_mask),
        "cloud_ramp": _calc(active_mask & ramp_mask),
    }


@torch.no_grad()
def eval_region(region: str, device: torch.device) -> list[dict]:
    npz_path = DATA_ROOT / region / "dataset.npz"
    va = load_split(npz_path, "val", 16, 16)
    te = load_split(npz_path, "test", 16, 16)
    va_loader = FastTensorLoader(va, 128, device, shuffle=False)
    te_loader = FastTensorLoader(te, 128, device, shuffle=False)

    cap_d = torch.from_numpy(te.capacity).to(device=device, dtype=torch.float64)
    total_cap = float(te.capacity.sum())
    fleet_thresh = 0.01 * total_cap

    # Precompute true test y_fl [W, H] and cloud-ramp mask [W, H] (same as run_v5_experiment.py)
    y_norm_te = te.data[te.idx[:, None] + np.arange(1, 17)[None, :]]  # [W, H, N]
    y_mw_te = y_norm_te.astype(np.float64) * te.capacity[None, None, :]
    y_fl_all = y_mw_te.sum(axis=-1)  # [W, H] in MW
    active_mask = y_fl_all > fleet_thresh

    y_fl_frac = y_fl_all / total_cap
    active_win = y_fl_frac.mean(axis=-1) > 0.01
    vol_fl = np.std(np.diff(y_fl_frac, axis=1), axis=1)
    q75 = float(np.quantile(vol_fl[active_win], 0.75))
    ramp_win = active_win & (vol_fl >= q75)
    ramp_mask = np.broadcast_to(ramp_win[:, None], y_fl_all.shape)

    results = []

    # 1. External representative baselines (same exact val calibration as Table 5)
    baselines = [
        ("iTransformer", "03_iTransformer_2024", "deterministic"),
        ("PhysTrans",    "20_PhysTrans_2025",    "deterministic"),
        ("PV-EDA",       "18_PVEDA_2025",        "deterministic"),
        ("UQGNN",        "16_UQGNN_2025",        "gaussian"),
        ("Prob-GNN",     "09_ProbGNN_2023",      "gaussian"),
    ]
    for name, folder, kind in baselines:
        ckpt_path = BASELINES_ROOT / folder / "runs" / region / "best.pt"
        ck = torch.load(ckpt_path, map_location=device, weights_only=False)
        corr = torch.from_numpy(np.clip(ck["corr"], 0.0, None)).float()
        corr.fill_diagonal_(0.0)
        build_fn = load_baseline_builder(folder)
        model = build_fn(n_nodes=int(ck["n_nodes"]), seq_len=16, horizon=16, static_adj=corr).to(device)
        model.load_state_dict(ck["model"])
        model.eval()

        # Val calibration (exact NREL rule: y_mw > 0.5 MW)
        sigma_per_h = None
        tau_day = 1.0
        if kind == "deterministic":
            res_h = [[] for _ in range(16)]
            for x, y in va_loader:
                mu = model(x).clamp(0.0, 1.0)
                y_mw = y.double() * cap_d[None, None, :]
                err = (y - mu).abs()
                for h in range(16):
                    m = y_mw[:, h] > 0.5
                    if m.any():
                        res_h[h].append(err[:, h][m].cpu())
            sig_list = [float(np.quantile(torch.cat(r).numpy(), 0.90)) / Z90 for r in res_h]
            sigma_per_h = torch.tensor(sig_list, dtype=torch.float32, device=device)[None, :, None]
        else:
            ratios = []
            for x, y in va_loader:
                mu, var = model(x)
                mu = mu.clamp(0.0, 1.0)
                sig = var.clamp_min(1e-12).sqrt()
                m = (y.double() * cap_d[None, None, :]) > 0.5
                if m.any():
                    ratios.append(((y - mu).abs() / sig)[m].cpu())
            tau_day = float(np.quantile(torch.cat(ratios).numpy(), 0.90)) / Z90

        mu_list, lo_list, hi_list = [], [], []
        for x, y in te_loader:
            if kind == "deterministic":
                mu_c = model(x).clamp(0.0, 1.0)
                var = (sigma_per_h.expand_as(mu_c)) ** 2
            else:
                mu_r, var_r = model(x)
                mu_c = mu_r.clamp(0.0, 1.0)
                var = var_r * (tau_day ** 2)
            mu_fl = (mu_c.double() * cap_d[None, None, :]).sum(dim=-1)
            sig_fl = (var.double() * (cap_d * cap_d)[None, None, :]).sum(dim=-1).clamp_min(1e-12).sqrt()
            lo_f = (mu_fl - Z90 * sig_fl).clamp_min(0.0)
            hi_f = (mu_fl + Z90 * sig_fl).clamp_max(1.05 * total_cap)
            mu_list.append(mu_fl.cpu().numpy())
            lo_list.append(lo_f.cpu().numpy())
            hi_list.append(hi_f.cpu().numpy())

        results.append(summarize_dispatch(
            name, y_fl_all, np.concatenate(mu_list), np.concatenate(lo_list), np.concatenate(hi_list),
            active_mask, ramp_mask,
        ))
        del model
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    # 2. UDGCN v5: Full Joint, Diag-Only (R=0), and Static Utility Rule (+/-10% of scheduled PV)
    udgcn = load_udgcn_v5(region, device)
    ratios_full, ratios_diag = [], []
    for x, y in va_loader:
        mu, u, d = udgcn(x)
        mu_c = mu.clamp(0.0, 1.0)
        dm = (y.double() * cap_d[None, None, :]) > 0.5
        if dm.any():
            sig_f = marginal_variance(u, d).clamp_min(1e-12).sqrt()
            sig_d = d.clamp_min(1e-12).sqrt()
            ratios_full.append(((y - mu_c).abs() / sig_f)[dm].cpu())
            ratios_diag.append(((y - mu_c).abs() / sig_d)[dm].cpu())
    tau_full = float(np.quantile(torch.cat(ratios_full).numpy(), 0.90)) / Z90
    tau_diag = float(np.quantile(torch.cat(ratios_diag).numpy(), 0.90)) / Z90

    mu_l, lo_full_l, hi_full_l, lo_diag_l, hi_diag_l = [], [], [], [], []
    for x, y in te_loader:
        mu, u, d = udgcn(x)
        mu_c = mu.clamp(0.0, 1.0)
        mu_fl = (mu_c.double() * cap_d[None, None, :]).sum(dim=-1)
        sig_fl_full = fleet_variance((u * tau_full).double(), (d * (tau_full ** 2)).double(), cap_d).clamp_min(1e-12).sqrt()
        sig_fl_diag = fleet_variance(torch.zeros_like(u).double(), (d * (tau_diag ** 2)).double(), cap_d).clamp_min(1e-12).sqrt()
        mu_l.append(mu_fl.cpu().numpy())
        lo_full_l.append((mu_fl - Z90 * sig_fl_full).clamp_min(0.0).cpu().numpy())
        hi_full_l.append((mu_fl + Z90 * sig_fl_full).clamp_max(1.05 * total_cap).cpu().numpy())
        lo_diag_l.append((mu_fl - Z90 * sig_fl_diag).clamp_min(0.0).cpu().numpy())
        hi_diag_l.append((mu_fl + Z90 * sig_fl_diag).clamp_max(1.05 * total_cap).cpu().numpy())

    mu_ud = np.concatenate(mu_l)
    # Static utility rule: +/- 10% of scheduled PV output (or +/- 5% of total capacity)
    lo_static10 = np.maximum(0.0, 0.90 * mu_ud)
    hi_static10 = np.minimum(1.05 * total_cap, 1.10 * mu_ud)
    results.append(summarize_dispatch(
        "Static Rule (±10% PV)", y_fl_all, mu_ud, lo_static10, hi_static10, active_mask, ramp_mask
    ))
    results.append(summarize_dispatch(
        "UDGCN (Diag-Only, R=0)", y_fl_all, mu_ud, np.concatenate(lo_diag_l), np.concatenate(hi_diag_l), active_mask, ramp_mask
    ))
    results.append(summarize_dispatch(
        "UDGCN (Full Joint)", y_fl_all, mu_ud, np.concatenate(lo_full_l), np.concatenate(hi_full_l), active_mask, ramp_mask
    ))
    del udgcn
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return results


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    all_res = {}
    for reg in ("eastern", "western"):
        res = eval_region(reg, device)
        all_res[reg] = res
        print(f"\n{'=' * 116}")
        print(f"OPERATIONAL SPINNING-RESERVE DISPATCH EVALUATION: NREL {reg.upper()}")
        print(f"{'=' * 116}")
        hdr = (
            f"{'Model':23s} | {'R_tot':>6s} | {'P_up%':>6s} | {'E_up':>6s} | {'Ramp_Eup':>8s} | "
            f"{'Cost10x':>8s} | {'Cost20x':>8s} | {'Cost40x':>8s} | {'RampC20x':>8s}"
        )
        print(hdr)
        print("-" * len(hdr))
        for r in res:
            a, rm = r["all_daylight"], r["cloud_ramp"]
            print(
                f"{r['model']:23s} | {a['R_tot_MW']:6.1f} | {a['P_def_up_pct']:5.2f}% | {a['E_def_up_MW']:6.2f} | "
                f"{rm['E_def_up_MW']:8.2f} | {a['Cost_10x_USD_h']:8.1f} | {a['Cost_20x_USD_h']:8.1f} | "
                f"{a['Cost_40x_USD_h']:8.1f} | {rm['Cost_20x_USD_h']:8.1f}"
            )
    out_path = CODE_ROOT / "runs" / "reserve_dispatch_eval.json"
    out_path.write_text(json.dumps(all_res, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n[SAVED] {out_path}")


if __name__ == "__main__":
    main()

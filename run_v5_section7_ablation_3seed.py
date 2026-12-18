"""HANDOFF.md Section 7.3: 3-Seed Mean±Std + Iso-Parameter Replacement Ablations (UDGCN v5).

Strictly preserves the exact v5_fair protocol (zero GPS, pure 24h MSE Stage A with val_mse ES,
frozen Stage B with Joint-NLL ES, C=32, heads=4, Ka=12, topk=8, N_R=12, R=4, lr=1e-3, bs=64,
stride=4, ep=40+20, patience=5):

  1. Full UDGCN (Ours)              : seed=42 (reuses runs/{reg}_v5_fair), seed=43, seed=44
  2. Random Partition Super-Nodes   : iso-parameter control (exact same 88,277/85,241 params;
                                      replaces spectral clustering with balanced random partition)
                                      across seeds 42, 43, 44
  3. Uniform-Gate MoE               : iso-parameter control (keeps all 4 experts E0-E3; replaces
                                      drift-aware router with fixed uniform 1/4 weights)
                                      across seeds 42, 43, 44

Merges 3-seed mean & std alongside the untouched single-seed high-gap ablations
(w/o Interleaved ST & PhysInp, Single-Stage Joint, Diag-Only R=0, 24h Cal) from
v5_ablation_summary.json into:
  runs/v5_ablation_3seed_summary.json
"""
from __future__ import annotations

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

from run_v5_experiment import V5_UNIFORM_CFG, canonical_evaluate_v5  # noqa: E402

REGIONS = ["eastern", "western"]
SEEDS = [42, 43, 44]

METRICS = [
    "H4_MAE", "H8_MAE", "H16_MAE", "ALL_MAE", "ALL_RMSE", "CloudRamp_MAE",
    "ALL_CRPS", "ALL_PICP90", "ALL_Winkler90",
    "Fleet_MAE", "Fleet_CRPS", "Fleet_PICP90", "Fleet_MPIW", "Fleet_Winkler90",
    "Joint_NLL", "Corr_Alignment_r",
]


def _build_cmd(region: str, out_dir: Path, seed: int, overrides: dict) -> list[str]:
    cfg = {**V5_UNIFORM_CFG, **overrides, "seed": seed}
    cmd = [
        sys.executable,
        str(ROOT / "train.py"),
        "--region", region,
        "--out-dir", str(out_dir),
        "--stage", "both",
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
        "--seed", str(seed),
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
        "random_region_partition": "--random-region-partition",
        "uniform_moe_gate": "--uniform-moe-gate",
    }
    for k, flg in flag_map.items():
        if cfg.get(k, False):
            cmd.append(flg)
    return cmd


def _run_dir_for(region: str, tag: str, seed: int) -> Path:
    if tag == "full_v5" and seed == 42:
        return ROOT / "runs" / f"{region}_v5_fair"
    return ROOT / "runs" / f"{region}_v5_{tag}_s{seed}"


def _train_if_needed(region: str, tag: str, label: str, seed: int, overrides: dict) -> Path:
    out_dir = _run_dir_for(region, tag, seed)
    if (out_dir / "best.pt").exists():
        print(f"[SKIP TRAIN] {label} | {region} | seed={seed} -> {out_dir / 'best.pt'}", flush=True)
        return out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    cmd = _build_cmd(region, out_dir, seed, overrides)
    print(f"\n{'#' * 78}\n[TRAIN {label}] region={region} seed={seed} -> {out_dir}\n{'#' * 78}", flush=True)
    t0 = time.time()
    proc = subprocess.run(cmd, cwd=str(ROOT))
    if proc.returncode != 0:
        raise RuntimeError(f"Training failed: {label}/{region}/s{seed} (rc={proc.returncode})")
    print(f"[DONE TRAIN {label}] {region} seed={seed} in {time.time() - t0:.1f}s", flush=True)
    return out_dir


def _eval_cached(region: str, tag: str, label: str, seed: int, out_dir: Path, device: torch.device) -> dict:
    eval_json = out_dir / "canonical_eval.json"
    if tag == "full_v5" and seed == 42:
        # Reuse verified canonical metrics from v5_ablation_summary.json
        ab_rows = json.loads((ROOT / "runs" / "v5_ablation_summary.json").read_text(encoding="utf-8"))
        for r in ab_rows:
            if r["region"] == region and r["tag"] == "full_v5":
                rec = dict(r)
                rec["seed"] = 42
                return rec
    if eval_json.exists():
        return json.loads(eval_json.read_text(encoding="utf-8"))

    res = canonical_evaluate_v5(region, out_dir, device)
    rec = {
        "region": region,
        "tag": tag,
        "variant": label,
        "seed": seed,
        "Params": int(res["efficiency"]["Params"]),
        "Infer_ms": float(res["efficiency"]["Infer_ms_per_batch64"]),
        "Peak_VRAM_MB": float(res["efficiency"]["Peak_VRAM_MB"]),
        "tau_day": float(res["tau_day"]),
        "H4_MAE": float(res["horizons"]["H4"]["MAE"]),
        "H8_MAE": float(res["horizons"]["H8"]["MAE"]),
        "H16_MAE": float(res["horizons"]["H16"]["MAE"]),
        "ALL_MAE": float(res["horizons"]["ALL"]["MAE"]),
        "ALL_RMSE": float(res["horizons"]["ALL"]["RMSE"]),
        "CloudRamp_MAE": float(res["regimes"]["CloudRamp"]["MAE"]),
        "ALL_CRPS": float(res["horizons"]["ALL"]["CRPS"]),
        "ALL_PICP90": float(res["horizons"]["ALL"]["PICP90"]),
        "ALL_Winkler90": float(res["horizons"]["ALL"]["Winkler90_MW"]),
        "Fleet_MAE": float(res["fleet"]["Fleet_MAE_MW"]),
        "Fleet_CRPS": float(res["fleet"]["Fleet_CRPS_MW"]),
        "Fleet_PICP90": float(res["fleet"]["Fleet_PICP90_pct"]),
        "Fleet_MPIW": float(res["fleet"]["Fleet_MPIW_MW"]),
        "Fleet_Winkler90": float(res["fleet"]["Fleet_Winkler90_MW"]),
        "Joint_NLL": float(res["fleet"]["Joint_NLL_nats"]),
        "Corr_Alignment_r": float(res["fleet"]["Corr_Alignment_r"]),
    }
    eval_json.write_text(json.dumps(rec, indent=2), encoding="utf-8")
    gc.collect()
    torch.cuda.empty_cache()
    return rec


def _aggregate_3seed(region: str, tag: str, label: str, seed_recs: list[dict]) -> dict:
    agg = {
        "region": region,
        "tag": tag,
        "variant": label,
        "n_seeds": len(seed_recs),
        "seeds": [r["seed"] for r in seed_recs],
        "Params": int(seed_recs[0]["Params"]),
        "per_seed": seed_recs,
    }
    for m in METRICS:
        vals = np.array([float(r[m]) for r in seed_recs], dtype=np.float64)
        dec = 5 if m == "ALL_CRPS" else (4 if m in ("H4_MAE", "H8_MAE", "H16_MAE", "ALL_MAE", "ALL_RMSE", "CloudRamp_MAE", "ALL_Winkler90", "Corr_Alignment_r") else 2)
        agg[m] = round(float(vals.mean()), dec)
        agg[f"{m}_std"] = round(float(vals.std(ddof=1)) if len(vals) > 1 else 0.0, dec)
    return agg


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    specs = [
        ("full_v5",        "Full UDGCN (Ours)",            {}),
        ("ab_rand_region", "Random Partition Super-Nodes", {"random_region_partition": True}),
        ("ab_uniform_moe", "Uniform-Gate MoE",             {"uniform_moe_gate": True, "moe_aux_weight": 0.0}),
    ]

    out_path = ROOT / "runs" / "v5_ablation_3seed_summary.json"
    ab_v6_path = ROOT / "runs" / "v5_ablation_summary.json"
    v6_rows = json.loads(ab_v6_path.read_text(encoding="utf-8")) if ab_v6_path.exists() else []

    three_seed_rows: list[dict] = []
    for tag, label, overrides in specs:
        for reg in REGIONS:
            seed_recs = []
            for seed in SEEDS:
                od = _train_if_needed(reg, tag, label, seed, overrides)
                rec = _eval_cached(reg, tag, label, seed, od, device)
                seed_recs.append(rec)
                print(
                    f"  [3SEED {reg:7s} | {label:28s} | s{seed}] "
                    f"MAE={rec['ALL_MAE']:.4f} Ramp={rec['CloudRamp_MAE']:.4f} "
                    f"CRPS={rec['ALL_CRPS']:.5f} FlPICP={rec['Fleet_PICP90']:.2f}% "
                    f"FlWink={rec['Fleet_Winkler90']:.2f} NLL={rec['Joint_NLL']:.2f} "
                    f"r={rec['Corr_Alignment_r']:.4f} Params={rec['Params']:,}",
                    flush=True,
                )
            agg = _aggregate_3seed(reg, tag, label, seed_recs)
            three_seed_rows.append(agg)
            print(
                f"  >>> [MEAN±STD {reg:7s} | {label:28s}] "
                f"MAE={agg['ALL_MAE']:.4f}±{agg['ALL_MAE_std']:.4f} | "
                f"Ramp={agg['CloudRamp_MAE']:.4f}±{agg['CloudRamp_MAE_std']:.4f} | "
                f"CRPS={agg['ALL_CRPS']:.5f}±{agg['ALL_CRPS_std']:.5f} | "
                f"FlWink={agg['Fleet_Winkler90']:.2f}±{agg['Fleet_Winkler90_std']:.2f} | "
                f"NLL={agg['Joint_NLL']:.2f}±{agg['Joint_NLL_std']:.2f}",
                flush=True,
            )
            # Save incremental checkpoint after each completed (variant, region)
            payload = {
                "three_seed_summary": three_seed_rows,
                "single_seed_high_gap": [
                    r for r in v6_rows
                    if r["tag"] in ("ab_no_st_phys", "ab_no_region", "ab_no_moe", "ab_single_stage", "ab_diag_only", "ab_cal24h")
                ],
            }
            out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    print(f"\n[ALL 3-SEED ISO-PARAM ABLATIONS DONE] Saved {out_path}", flush=True)


if __name__ == "__main__":
    main()

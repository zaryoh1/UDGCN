"""Prepare official NREL 2006 5-minute DPV CSVs into UDGCN's dataset.npz format.

Official Dataset Source (NREL Solar Power Data for Integration Studies):
  - Main Portal : https://www.nlr.gov/grid/solar-power-data
                  (legacy URL: https://www.nrel.gov/grid/solar-power-data.html)
  - Example Zip : https://www.nlr.gov/docs/libraries/grid/al-pv-2006.zip (Alabama, 103 DPV sites)

Usage
-----
1. Download the official state-level 2006 5-minute PV zip archive(s) from NREL above.
2. Run this script on either a directory of `Actual_*_DPV_*_5_Min.csv` files or a `.zip` file:

    python scripts/prepare_nrel_data.py \
        --input /path/to/nrel_eastern_csvs_or_zip \
        --out-dir data/eastern \
        --max-sites 228 \
        --seq-len 16 --horizon 16 --split 0.8 0.1 0.1
"""
from __future__ import annotations

import argparse
import csv
import io
import json
import re
import zipfile
from pathlib import Path

import numpy as np

FNAME_RE = re.compile(
    r"Actual_(?P<lat>-?\d+\.\d+)_(?P<lon>-?\d+\.\d+)_2006_DPV_(?P<cap>\d+(?:\.\d+)?)MW_5_Min\.csv$",
    re.IGNORECASE,
)


def _load_from_zip(zip_path: Path, max_sites: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    with zipfile.ZipFile(zip_path, "r") as zf:
        entries = []
        for idx, zname in enumerate(zf.namelist()):
            base = Path(zname).name
            m = FNAME_RE.match(base)
            if m:
                entries.append((float(m.group("cap")), idx, zname, base, float(m.group("lat")), float(m.group("lon"))))
        entries.sort(key=lambda x: (x[0], x[1]))
        if max_sites > 0:
            entries = entries[:max_sites]
        if not entries:
            raise RuntimeError(f"No Actual_*_DPV_*_5_Min.csv files found in {zip_path}")

        n_sites = len(entries)
        caps = np.array([e[0] for e in entries], dtype=np.float64)
        lats = np.array([e[4] for e in entries], dtype=np.float64)
        lons = np.array([e[5] for e in entries], dtype=np.float64)
        sids = np.array([e[3] for e in entries], dtype=object)

        data_mw, times = None, None
        for j, (_, _, zname, _, _, _) in enumerate(entries):
            text = zf.read(zname).decode("utf-8", errors="ignore")
            reader = csv.reader(io.StringIO(text))
            next(reader, None)
            ts, vals = [], []
            for row in reader:
                if len(row) >= 2:
                    ts.append(row[0])
                    vals.append(float(row[1]))
            if data_mw is None:
                data_mw = np.zeros((len(vals), n_sites), dtype=np.float32)
                times = np.array(ts, dtype=object)
            data_mw[:, j] = np.asarray(vals, dtype=np.float32)
    return data_mw, times, caps, lats, lons, sids


def _load_from_dir(csv_dir: Path, max_sites: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    entries = []
    for idx, p in enumerate(sorted(csv_dir.rglob("Actual_*_DPV_*_5_Min.csv"))):
        m = FNAME_RE.match(p.name)
        if m:
            entries.append((float(m.group("cap")), idx, p, p.name, float(m.group("lat")), float(m.group("lon"))))
    entries.sort(key=lambda x: (x[0], x[1]))
    if max_sites > 0:
        entries = entries[:max_sites]
    if not entries:
        raise RuntimeError(f"No Actual_*_DPV_*_5_Min.csv files found under {csv_dir}")

    n_sites = len(entries)
    caps = np.array([e[0] for e in entries], dtype=np.float64)
    lats = np.array([e[4] for e in entries], dtype=np.float64)
    lons = np.array([e[5] for e in entries], dtype=np.float64)
    sids = np.array([e[3] for e in entries], dtype=object)

    data_mw, times = None, None
    for j, (_, _, p, _, _, _) in enumerate(entries):
        with p.open("r", encoding="utf-8", errors="ignore") as f:
            reader = csv.reader(f)
            next(reader, None)
            ts, vals = [], []
            for row in reader:
                if len(row) >= 2:
                    ts.append(row[0])
                    vals.append(float(row[1]))
        if data_mw is None:
            data_mw = np.zeros((len(vals), n_sites), dtype=np.float32)
            times = np.array(ts, dtype=object)
        data_mw[:, j] = np.asarray(vals, dtype=np.float32)
    return data_mw, times, caps, lats, lons, sids


def main() -> None:
    p = argparse.ArgumentParser(description="Build UDGCN dataset.npz from official NREL 2006 5-min DPV files.")
    p.add_argument("--input", required=True, help="Path to a .zip archive or folder containing Actual_*_DPV_*_5_Min.csv")
    p.add_argument("--out-dir", required=True, help="Output directory (e.g., data/eastern)")
    p.add_argument("--max-sites", type=int, default=0, help="Limit to first N DPV sites sorted by capacity (0 = all)")
    p.add_argument("--seq-len", type=int, default=16)
    p.add_argument("--horizon", type=int, default=16)
    p.add_argument("--split", type=float, nargs=3, default=[0.8, 0.1, 0.1], help="Chronological train/val/test ratios")
    args = p.parse_args()

    src = Path(args.input)
    if src.is_file() and src.suffix.lower() == ".zip":
        data_mw, times, caps, lats, lons, sids = _load_from_zip(src, args.max_sites)
    elif src.is_dir():
        data_mw, times, caps, lats, lons, sids = _load_from_dir(src, args.max_sites)
    else:
        raise FileNotFoundError(f"Input must be an existing .zip file or directory: {src}")

    data_norm = np.clip(data_mw / np.maximum(caps[None, :], 1e-6), 0.0, 1.0).astype(np.float32)
    n_steps, n_sites = data_norm.shape
    r_tr, r_va, _ = args.split
    n_tr = int(n_steps * r_tr)
    n_va = int(n_steps * r_va)

    idx_tr = np.arange(args.seq_len - 1, n_tr - args.horizon, dtype=np.int64)
    idx_va = np.arange(n_tr + args.seq_len - 1, n_tr + n_va - args.horizon, dtype=np.int64)
    idx_te = np.arange(n_tr + n_va + args.seq_len - 1, n_steps - args.horizon, dtype=np.int64)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_dir / "dataset.npz",
        data=data_norm,
        idx_train=idx_tr,
        idx_val=idx_va,
        idx_test=idx_te,
        times=times,
        capacity=caps,
        site_ids=sids,
        latitude=lats,
        longitude=lons,
    )
    meta = {
        "source": "NREL Solar Power Data for Integration Studies (https://www.nlr.gov/grid/solar-power-data)",
        "n_sites": int(n_sites),
        "n_timesteps": int(n_steps),
        "total_capacity_mw": round(float(caps.sum()), 2),
        "seq_len": args.seq_len,
        "horizon": args.horizon,
        "split_ratio": args.split,
        "window_counts": {"train": int(len(idx_tr)), "val": int(len(idx_va)), "test": int(len(idx_te))},
    }
    (out_dir / "dataset_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"[OK] Saved {out_dir / 'dataset.npz'} | sites={n_sites} | steps={n_steps} | cap={caps.sum():.1f} MW")


if __name__ == "__main__":
    main()

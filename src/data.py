"""Data pipeline for capacity-normalized multi-site PV forecasting (PV -> PV).

Tensor contract
---------------
    X : [B, T, N, 1]   historical capacity-normalized PV power in [0, 1]
    Y : [B, H, N]      future capacity-normalized PV power in [0, 1]
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import sys

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

# Compatibility shim: allow NumPy 1.x to load .npz pickles created under NumPy 2.x
if "numpy._core" not in sys.modules:
    try:
        import numpy._core  # noqa: F401
    except ModuleNotFoundError:
        sys.modules["numpy._core"] = np.core
        sys.modules["numpy._core.multiarray"] = np.core.multiarray
        sys.modules["numpy._core.umath"] = np.core.umath
        sys.modules["numpy._core._multiarray_umath"] = np.core._multiarray_umath


@dataclass
class SplitData:
    data: np.ndarray            # [T_total, N]
    idx: np.ndarray             # origin indices
    times: np.ndarray
    capacity: np.ndarray        # [N] in MW
    site_ids: np.ndarray
    latitude: np.ndarray
    longitude: np.ndarray
    seq_len: int
    horizon: int


def load_split(
    npz_path: str | Path, split: str, seq_len: int = 16, horizon: int = 16
) -> SplitData:
    if split not in ("train", "val", "test"):
        raise ValueError(f"Unknown split: {split}")
    d = np.load(npz_path, allow_pickle=True)
    return SplitData(
        data=d["data"].astype(np.float32),
        idx=d[f"idx_{split}"],
        times=d["times"],
        capacity=d["capacity"].astype(np.float64),
        site_ids=d["site_ids"],
        latitude=d["latitude"],
        longitude=d["longitude"],
        seq_len=seq_len,
        horizon=horizon,
    )


class PVWindowDataset(Dataset):
    """Standard PyTorch Dataset for sliding-window multi-site PV data."""

    def __init__(
        self,
        sd: SplitData,
        stride: int = 1,
        max_windows: int | None = None,
    ):
        self.sd = sd
        idx = sd.idx
        if stride > 1:
            idx = idx[::stride]
        if max_windows is not None and max_windows > 0:
            idx = idx[:max_windows]
        self.idx = idx

    def __len__(self) -> int:
        return int(self.idx.size)

    def __getitem__(self, i: int):
        sd = self.sd
        t = int(self.idx[i])
        x = sd.data[t - sd.seq_len + 1 : t + 1]   # [T, N]
        y = sd.data[t + 1 : t + sd.horizon + 1]   # [H, N]
        x_t = torch.from_numpy(np.ascontiguousarray(x)).float().unsqueeze(-1)
        y_t = torch.from_numpy(np.ascontiguousarray(y)).float()
        return x_t, y_t


class FastTensorLoader:
    """In-memory / GPU-resident vectorized window loader (much faster than DataLoader)."""

    def __init__(
        self,
        sd: SplitData,
        batch_size: int,
        device: torch.device,
        shuffle: bool = False,
        stride: int = 1,
        max_windows: int | None = None,
    ):
        idx = sd.idx
        if stride > 1:
            idx = idx[::stride]
        if max_windows is not None and max_windows > 0:
            idx = idx[:max_windows]
        self.data = torch.from_numpy(np.ascontiguousarray(sd.data, dtype=np.float32)).to(device)
        self.idx = torch.from_numpy(np.ascontiguousarray(idx, dtype=np.int64)).to(device)
        self.seq_len = sd.seq_len
        self.horizon = sd.horizon
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.device = device
        self._x_off = torch.arange(-self.seq_len + 1, 1, device=device)
        self._y_off = torch.arange(1, self.horizon + 1, device=device)

    def __len__(self) -> int:
        return (self.idx.numel() + self.batch_size - 1) // self.batch_size

    @property
    def num_windows(self) -> int:
        return int(self.idx.numel())

    def __iter__(self):
        n = self.idx.numel()
        order = torch.randperm(n, device=self.device) if self.shuffle else torch.arange(n, device=self.device)
        for start in range(0, n, self.batch_size):
            origins = self.idx[order[start : start + self.batch_size]]   # [B]
            x_idx = origins[:, None] + self._x_off[None, :]              # [B, T]
            y_idx = origins[:, None] + self._y_off[None, :]              # [B, H]
            x = self.data[x_idx].unsqueeze(-1)                           # [B, T, N, 1]
            y = self.data[y_idx]                                         # [B, H, N]
            yield x, y


def make_loader(
    sd: SplitData,
    batch_size: int,
    shuffle: bool = False,
    stride: int = 1,
    max_windows: int | None = None,
    num_workers: int = 0,
) -> DataLoader:
    ds = PVWindowDataset(sd, stride=stride, max_windows=max_windows)
    return DataLoader(
        ds, batch_size=batch_size, shuffle=shuffle, num_workers=num_workers, drop_last=False
    )


def train_segment_correlation(sd: SplitData) -> np.ndarray:
    """Leak-free Pearson correlation matrix computed strictly on training target times."""
    offsets = np.arange(1, sd.horizon + 1)
    target_rows = np.unique((sd.idx[:, None] + offsets[None, :]).reshape(-1))
    seg = sd.data[target_rows].astype(np.float64)
    seg = seg - seg.mean(axis=0, keepdims=True)
    std = seg.std(axis=0, keepdims=True)
    std = np.where(std < 1e-8, 1.0, std)
    z = seg / std
    corr = (z.T @ z) / max(z.shape[0] - 1, 1)
    corr = np.clip(corr, -1.0, 1.0).astype(np.float32)
    np.fill_diagonal(corr, 0.0)
    return corr


def build_region_clusters(
    sd: SplitData,
    corr: np.ndarray,
    n_regions: int = 12,
    geo_weight: float = 0.5,
    seed: int = 42,
    random_partition: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Leak-free spectral clustering of PV sites into macro-regions (HEDGODE Sec. 4.2).

    Combines positive training-split Pearson correlation with Gaussian geographic
    proximity to form a symmetric affinity matrix S, then partitions the N sites
    into n_regions spatially & radiatively coherent macro-nodes.

    Returns
    -------
    region_assign : [N] int64 cluster index in {0, ..., n_regions - 1}
    region_adj    : [n_regions, n_regions] float32 row-normalized inter-region affinity
    """
    from sklearn.cluster import SpectralClustering

    n = corr.shape[0]
    k = max(2, min(int(n_regions), n // 2))

    corr_pos = np.clip(corr.astype(np.float64), 0.0, 1.0)
    np.fill_diagonal(corr_pos, 1.0)

    if geo_weight <= 0.0:
        sim = corr_pos.copy()
    else:
        # Geographic Gaussian affinity via approximate km distance from lat/lon
        lat = np.asarray(sd.latitude, dtype=np.float64)
        lon = np.asarray(sd.longitude, dtype=np.float64)
        dlat = (lat[:, None] - lat[None, :]) * 111.0
        dlon = (lon[:, None] - lon[None, :]) * 111.0 * np.cos(np.deg2rad(0.5 * (lat[:, None] + lat[None, :])))
        dist_km = np.sqrt(dlat ** 2 + dlon ** 2)
        nz = dist_km[dist_km > 0]
        sigma_d = float(np.median(nz) * 0.25) if nz.size > 0 else 1.0
        sigma_d = max(sigma_d, 1e-3)
        geo_aff = np.exp(-0.5 * (dist_km / sigma_d) ** 2)
        sim = (1.0 - geo_weight) * corr_pos + geo_weight * geo_aff
    sim = 0.5 * (sim + sim.T)
    np.fill_diagonal(sim, 1.0)

    if random_partition:
        # Iso-parameter control: balanced random partition of N sites into K regions
        rng = np.random.default_rng(seed)
        perm = rng.permutation(n)
        labels = np.empty(n, dtype=np.int64)
        labels[perm] = np.arange(n, dtype=np.int64) % k
    else:
        sc = SpectralClustering(
            n_clusters=k,
            affinity="precomputed",
            assign_labels="kmeans",
            random_state=seed,
            n_init=10,
        )
        labels = sc.fit_predict(sim).astype(np.int64)

    # Construct inter-region macro adjacency A_R = row-norm(P_agg S P_agg^T)
    p = np.zeros((n, k), dtype=np.float64)
    p[np.arange(n), labels] = 1.0
    counts = np.maximum(p.sum(axis=0, keepdims=True), 1.0)
    p_agg = (p / counts).T  # [K, N]
    r_adj = p_agg @ sim @ p_agg.T
    r_adj = r_adj / np.maximum(r_adj.sum(axis=-1, keepdims=True), 1e-8)
    return labels, r_adj.astype(np.float32)

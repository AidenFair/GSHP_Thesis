"""Leakage-aware CORE18 time-window data preparation for the new DPM.

The inputs are the same eighteen measured/derived columns as the existing DPM.
No knowledge-base rules, clipping rules, labels, or physics losses enter X.
All imputation and scaling statistics are fitted on source training rows only.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset


ROOT = Path(__file__).resolve().parent.parent
CORE = [
    "平均低级电机负载", "平均高级电机负载", "冷凝器制冷剂压力", "蒸发器制冷剂压力",
    "HS压缩机制冷剂排放温度", "LS压缩机制冷剂排放温度",
    "冷冻水进水温度", "冷冻水出水温度", "冷凝水进水温度", "冷凝水出水温度",
    "ΔT_chw", "ΔT_cdw", "ΔP_ref", "load_mean", "load_imbalance",
    "superheat_proxy", "subcool_proxy", "is_running",
]


def resolve_csv(unit_or_path: str | int | Path) -> Path:
    """Resolve 303/304 to the existing noisy-label data, or use an explicit CSV."""
    spec = str(unit_or_path)
    if spec in {"303", "304"}:
        path = ROOT / "Data" / f"{spec}_修正版" / f"热泵{spec}数据_修正版_噪声.csv"
    else:
        path = Path(spec).expanduser()
        if not path.is_absolute() and not path.is_file():
            path = ROOT / path
    path = path.resolve()
    if not path.is_file():
        raise FileNotFoundError(f"CSV not found: {path}")
    return path


def _numeric_features(frame: pd.DataFrame) -> np.ndarray:
    missing = [c for c in CORE if c not in frame.columns]
    if missing:
        raise ValueError(f"Missing required CORE18 features: {missing}")
    try:
        values = frame.loc[:, CORE].apply(pd.to_numeric, errors="raise").to_numpy(dtype=np.float64)
    except (ValueError, TypeError) as exc:
        raise ValueError("CORE18 features must be numeric; NaNs may be imputed") from exc
    if np.isinf(values).any():
        raise ValueError("CORE18 features contain infinity; correct the input data")
    return values


def _integer_labels(frame: pd.DataFrame, column: str) -> np.ndarray:
    if column not in frame.columns:
        raise ValueError(f"Missing required label column: {column}")
    try:
        values = pd.to_numeric(frame[column], errors="raise").to_numpy(dtype=np.float64)
    except (ValueError, TypeError) as exc:
        raise ValueError(f"{column} must contain integer class IDs") from exc
    if not np.isfinite(values).all() or (values != np.floor(values)).any() or (values < 0).any():
        raise ValueError(f"{column} must contain finite non-negative integer class IDs")
    return values.astype(np.int64)


def load_frame(spec: str | int | Path) -> pd.DataFrame:
    """Validate and chronologically sort a CSV, retaining its zero-based row IDs."""
    path = resolve_csv(spec)
    frame = pd.read_csv(path, encoding="utf-8-sig")
    if frame.empty:
        raise ValueError(f"CSV has no rows: {path}")
    if frame.columns.duplicated().any():
        raise ValueError("CSV contains duplicate column names")
    if "Timestamp" not in frame.columns:
        raise ValueError("Missing required Timestamp column")
    if "original_row_id" in frame.columns:
        raise ValueError("original_row_id is reserved for input CSV row provenance")
    try:
        frame["Timestamp"] = pd.to_datetime(frame["Timestamp"], errors="raise")
    except (ValueError, TypeError) as exc:
        raise ValueError("Timestamp contains unparseable dates") from exc
    if frame["Timestamp"].isna().any():
        raise ValueError("Timestamp contains missing dates")
    if frame["Timestamp"].duplicated().any():
        raise ValueError("Duplicate timestamps are ambiguous; resolve duplicates before training")
    _numeric_features(frame)
    frame["label_id"] = _integer_labels(frame, "label_id")
    if "label_id_clean" in frame.columns:
        frame["label_id_clean"] = _integer_labels(frame, "label_id_clean")
    frame["original_row_id"] = np.arange(len(frame), dtype=np.int64)
    frame = frame.sort_values("Timestamp", kind="stable").reset_index(drop=True)
    frame.attrs["csv_path"] = str(path)
    return frame


def chronological_split(
    frame: pd.DataFrame,
    train_fraction: float = 0.6,
    val_fraction: float = 0.2,
    gap: int = 30,
) -> dict[str, pd.DataFrame]:
    """Split chronologically, dropping ``gap`` rows at the start of val and test.

    With boundaries a=floor(N*train_fraction), b=floor(N*(train+val)),
    partitions are [0,a), [a+gap,b), [b+gap,N). Window construction happens
    separately within each partition; no history crosses a partition boundary.
    """
    if not (0 < train_fraction < 1 and 0 < val_fraction < 1 and train_fraction + val_fraction < 1):
        raise ValueError("Split fractions must be positive and sum to less than one")
    if isinstance(gap, bool) or int(gap) != gap or gap < 0:
        raise ValueError("gap must be a non-negative integer")
    if "Timestamp" not in frame or frame["Timestamp"].isna().any():
        raise ValueError("Timestamp must be present and non-missing")
    if not frame["Timestamp"].is_monotonic_increasing or frame["Timestamp"].duplicated().any():
        raise ValueError("chronological_split requires strictly increasing timestamps")
    n = len(frame)
    a, b = int(n * train_fraction), int(n * (train_fraction + val_fraction))
    bounds = {"train": (0, a), "val": (a + int(gap), b), "test": (b + int(gap), n)}
    parts = {}
    for name, (start, stop) in bounds.items():
        if start >= stop:
            raise ValueError(f"Partition {name} is empty after a {gap}-row gap; provide more data")
        part = frame.iloc[start:stop].copy().reset_index(drop=True)
        part.attrs.update(frame.attrs)
        part.attrs.update(partition=name, positional_start=start, positional_stop=stop, gap_rows=int(gap))
        parts[name] = part
    return parts


class Preprocessor:
    """Median imputation and population-standard-deviation scaling."""

    def fit(self, train_frame: pd.DataFrame) -> "Preprocessor":
        values = _numeric_features(train_frame)
        if not len(values):
            raise ValueError("Cannot fit preprocessing on an empty training frame")
        all_missing = np.isnan(values).all(axis=0)
        if all_missing.any():
            raise ValueError(f"Source training features entirely missing: {np.array(CORE)[all_missing].tolist()}")
        self.medians = np.nanmedian(values, axis=0)
        filled = np.where(np.isnan(values), self.medians, values)
        self.mean = filled.mean(axis=0)
        self.std = filled.std(axis=0)
        self.std[self.std < 1e-8] = 1.0
        self.n_fit_rows = len(values)
        return self

    def transform(self, frame: pd.DataFrame) -> np.ndarray:
        if not hasattr(self, "medians"):
            raise RuntimeError("Preprocessor.fit must run on source training data first")
        values = _numeric_features(frame)
        values = np.where(np.isnan(values), self.medians, values)
        transformed = ((values - self.mean) / self.std).astype(np.float32)
        if not np.isfinite(transformed).all():
            raise ValueError("Preprocessed features overflow float32")
        return transformed

    def to_dict(self) -> dict[str, Any]:
        if not hasattr(self, "medians"):
            raise RuntimeError("Cannot serialize an unfitted Preprocessor")
        return {"features": list(CORE), "medians": self.medians.tolist(),
                "mean": self.mean.tolist(), "std": self.std.tolist(),
                "n_fit_rows": int(self.n_fit_rows)}

    @classmethod
    def from_dict(cls, state: dict[str, Any]) -> "Preprocessor":
        if state.get("features") != CORE:
            raise ValueError("Saved feature order does not match CORE18")
        obj = cls()
        for name in ("medians", "mean", "std"):
            value = np.asarray(state[name], dtype=np.float64)
            if value.shape != (len(CORE),) or not np.isfinite(value).all():
                raise ValueError(f"Invalid saved preprocessing vector: {name}")
            setattr(obj, name, value)
        if (obj.std <= 0).any():
            raise ValueError("Saved standard deviations must be positive")
        obj.n_fit_rows = int(state["n_fit_rows"])
        return obj


class WindowDataset(Dataset):
    """Causal windows that never bridge missing-time intervals.

    ``x``, ``y``, ``y_clean`` have one entry per *frame row*. ``endpoints``
    selects valid local row indices; __getitem__ yields (window, y, endpoint).
    y maps source training classes to 0..K-1, retaining unseen classes as -1.
    y_clean retains raw clean IDs (or label_id when no clean column exists).
    Explicit endpoint subsets are validated against the same continuity rules.
    """

    def __init__(
        self, frame: pd.DataFrame, preprocessor: Preprocessor,
        classes: Sequence[int], window: int = 30, stride: int = 1,
        max_gap_minutes: float = 2.0, endpoints: Sequence[int] | None = None,
    ) -> None:
        if isinstance(window, bool) or int(window) != window or window < 1:
            raise ValueError("window must be a positive integer")
        if isinstance(stride, bool) or int(stride) != stride or stride < 1:
            raise ValueError("stride must be a positive integer")
        if not np.isfinite(max_gap_minutes) or max_gap_minutes <= 0:
            raise ValueError("max_gap_minutes must be finite and positive")
        self.frame = frame.reset_index(drop=True)
        self.window, self.stride = int(window), int(stride)
        self.max_gap_minutes = float(max_gap_minutes)
        self.classes = np.asarray(classes, dtype=np.int64)
        if not len(self.classes) or len(np.unique(self.classes)) != len(self.classes) or (self.classes < 0).any():
            raise ValueError("classes must be non-empty unique non-negative source training IDs")
        self.x = preprocessor.transform(self.frame)
        self.y_raw = _integer_labels(self.frame, "label_id")
        self.y_clean = _integer_labels(self.frame, "label_id_clean" if "label_id_clean" in self.frame else "label_id")
        mapping = {int(label): i for i, label in enumerate(self.classes)}
        self.y = np.array([mapping.get(int(v), -1) for v in self.y_raw], dtype=np.int64)
        if "Timestamp" not in self.frame:
            raise ValueError("Missing required Timestamp column")
        timestamps = pd.to_datetime(self.frame["Timestamp"], errors="raise")
        if timestamps.isna().any():
            raise ValueError("Window timestamps contain missing values")
        minutes = timestamps.diff().dt.total_seconds().to_numpy() / 60.0
        bad = (minutes <= 0) | (minutes > self.max_gap_minutes)
        bad[0:1] = False
        prefix = np.cumsum(bad, dtype=np.int64)
        candidates = np.arange(self.window - 1, len(frame), dtype=np.int64)
        valid = candidates[prefix[candidates] - prefix[candidates - self.window + 1] == 0]
        self.valid_window_count = len(valid)
        if endpoints is None:
            self.endpoints = valid[(valid - self.window + 1) % self.stride == 0]
        else:
            supplied = np.asarray(endpoints)
            if supplied.ndim != 1 or (supplied.size and not np.issubdtype(supplied.dtype, np.integer)):
                raise ValueError("endpoints must be a one-dimensional integer sequence")
            supplied = supplied.astype(np.int64)
            if len(np.unique(supplied)) != len(supplied) or not np.isin(supplied, valid).all():
                raise ValueError("endpoints contain duplicates or invalid/discontinuous windows")
            self.endpoints = supplied

    def __len__(self) -> int:
        return len(self.endpoints)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        endpoint = int(self.endpoints[index])
        x = torch.from_numpy(self.x[endpoint - self.window + 1:endpoint + 1])
        return x, torch.tensor(self.y[endpoint], dtype=torch.long), torch.tensor(endpoint, dtype=torch.long)

    def audit(self) -> dict[str, Any]:
        return audit_frame(self.frame, self)


def audit_frame(frame: pd.DataFrame, dataset: WindowDataset | None = None) -> dict[str, Any]:
    """JSON-safe row, timestamp, class and window accounting."""
    def counts(values: Sequence[int]) -> dict[str, int]:
        labels, n = np.unique(values, return_counts=True)
        return {str(int(k)): int(v) for k, v in zip(labels, n)}

    meta = {"rows": len(frame),
            "time_start": str(frame["Timestamp"].min()) if len(frame) else None,
            "time_end": str(frame["Timestamp"].max()) if len(frame) else None,
            "label_counts": counts(_integer_labels(frame, "label_id")),
            "clean_label_available": "label_id_clean" in frame,
            "clean_label_counts": counts(_integer_labels(frame, "label_id_clean" if "label_id_clean" in frame else "label_id")),
            "missing_feature_values": int(np.isnan(_numeric_features(frame)).sum()),
            "provenance": {k: v for k, v in frame.attrs.items() if k in {"csv_path", "partition", "positional_start", "positional_stop", "gap_rows"}}}
    if dataset is not None:
        chosen = dataset.endpoints
        meta.update(window=dataset.window, stride=dataset.stride,
                    max_gap_minutes=dataset.max_gap_minutes,
                    valid_windows_before_stride=int(dataset.valid_window_count),
                    selected_windows=len(dataset),
                    endpoint_label_counts=counts(dataset.y_raw[chosen]),
                    endpoint_clean_label_counts=counts(dataset.y_clean[chosen]),
                    unknown_label_windows=int((dataset.y[chosen] < 0).sum()),
                    unknown_clean_label_windows=int((~np.isin(dataset.y_clean[chosen], dataset.classes)).sum()))
    return meta

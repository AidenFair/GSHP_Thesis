"""Inference adapter for explicit, chronologically valid windows.

The original row-wise DPM API cannot safely be reused for a sequence classifier.
This adapter does not modify Code/agent.py or call an LLM.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from .data import CORE, Preprocessor, WindowDataset, load_frame
from .model import DualBranchClassifier, ModelConfig


class SequencePredictor:
    """Load only trusted local checkpoints produced by run_experiment."""

    def __init__(self, checkpoint, device="cpu"):
        saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if saved["features"] != CORE:
            raise ValueError("Checkpoint feature order differs from this experiment")
        self.config = ModelConfig(**saved["model_config"])
        self.model = DualBranchClassifier(self.config).to(device)
        self.model.load_state_dict(saved["state_dict"])
        self.model.eval()
        self.preprocessor = Preprocessor.from_dict(saved["preprocessor"])
        self.classes_ = np.asarray(saved["classes"], dtype=np.int64)
        self.temperature = float(saved["temperature"])
        self.max_gap_minutes = float(saved["max_gap_minutes"])
        self.device = device

    @torch.no_grad()
    def predict_windows(self, standardized_windows):
        """Input B,L,18 after saved source preprocessing; returns B,C probabilities."""
        x = torch.as_tensor(standardized_windows, dtype=torch.float32, device=self.device)
        if x.ndim != 3 or tuple(x.shape[1:]) != (self.config.window, self.config.n_features):
            raise ValueError("Expected (batch, saved_window, 18) standardized history")
        if not torch.isfinite(x).all():
            raise ValueError("Non-finite standardized input")
        return torch.softmax(self.model(x) / self.temperature, dim=-1).cpu().numpy()

    def predict_frame(self, frame, batch_size=128):
        """Features + timestamps suffice; dummy labels are never used for inference.

        Returns one row per valid window endpoint. Early rows and windows crossing
        data gaps are omitted, never padded with future measurements.
        """
        frame = frame.copy()
        # Inference must not depend on the presence, values, or validity of labels.
        frame["label_id"] = int(self.classes_[0])
        frame = frame.drop(columns=["label_id_clean"], errors="ignore")
        if "original_row_id" not in frame:
            frame["original_row_id"] = np.arange(len(frame))
        if "Timestamp" not in frame:
            raise ValueError("Timestamp is required")
        frame["Timestamp"] = pd.to_datetime(frame["Timestamp"], errors="raise")
        frame = frame.sort_values("Timestamp", kind="stable").reset_index(drop=True)
        if frame["Timestamp"].isna().any() or frame["Timestamp"].duplicated().any():
            raise ValueError("Missing or duplicate timestamps")
        ds = WindowDataset(frame, self.preprocessor, self.classes_, window=self.config.window,
                           stride=1, max_gap_minutes=self.max_gap_minutes)
        result = frame.iloc[ds.endpoints][["original_row_id", "Timestamp"]].copy()
        if not len(ds):
            for col in ["prediction", "confidence"] + [f"prob_{c}" for c in self.classes_]:
                result[col] = pd.Series(dtype=float)
            return result
        probabilities = np.concatenate([self.predict_windows(x)
                                        for x, _, _ in DataLoader(ds, batch_size=batch_size)])
        result["prediction"] = self.classes_[probabilities.argmax(axis=1)]
        result["confidence"] = probabilities.max(axis=1)
        for i, c in enumerate(self.classes_):
            result[f"prob_{c}"] = probabilities[:, i]
        return result.reset_index(drop=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--csv", required=True, help="303/304 shorthand or a CSV path")
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    ap.add_argument("--threads", type=int, default=4)
    args = ap.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    torch.set_num_threads(args.threads)
    if args.csv in ("303", "304"):
        frame = load_frame(args.csv)
    else:
        frame = pd.read_csv(args.csv, encoding="utf-8-sig")
    result = SequencePredictor(args.checkpoint, args.device).predict_frame(frame)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(args.output, index=False, encoding="utf-8-sig")
    print(f"Saved {len(result)} valid endpoints to {args.output}")


if __name__ == "__main__":
    main()

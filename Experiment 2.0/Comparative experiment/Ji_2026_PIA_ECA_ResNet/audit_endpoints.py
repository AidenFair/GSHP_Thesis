"""Independent recount from CSV timestamps and clean label IDs."""
from pathlib import Path
import json
import numpy as np
import pandas as pd

here = Path(__file__).resolve().parent
report = {}
for unit in ("303", "304"):
    csv = here.parents[1] / "Data" / f"{unit}_修正版" / f"热泵{unit}数据_修正版_噪声.csv"
    frame = pd.read_csv(csv, encoding="utf-8-sig", usecols=["Timestamp","label_id_clean","label_clean"])
    frame["Timestamp"] = pd.to_datetime(frame.Timestamp, errors="raise")
    frame = frame.sort_values("Timestamp", kind="stable").reset_index(drop=True)
    class_maps = frame[["label_id_clean","label_clean"]].drop_duplicates().sort_values("label_id_clean")
    if class_maps.label_id_clean.duplicated().any():
        raise ValueError("Ambiguous clean class names")
    group = frame.groupby("label_id_clean")
    test_row = (group.cumcount() >= (group.Timestamp.transform("size")*.8).astype(int))
    closed_set = frame.label_id_clean.between(0,5)
    row_valid = (test_row & closed_set).rolling(30).sum().eq(30)
    good_gap = frame.Timestamp.diff().dt.total_seconds().between(1,120)
    continuous = good_gap.rolling(29).sum().eq(29)
    endpoints = frame.index[row_valid & continuous].to_numpy()
    with np.load(here / "gshp_data" / unit / "test.npz") as cached:
        if not np.array_equal(endpoints, cached["endpoint"]):
            raise ValueError(f"Unit {unit} computed endpoints differ")
        if not np.array_equal(frame.label_id_clean.iloc[endpoints], cached["label"]):
            raise ValueError(f"Unit {unit} labels differ")
    report[unit] = dict(window=30, max_gap_seconds=120, clean_labels={
        str(k): v for k, v in class_maps.itertuples(index=False,name=None)}, holdout=len(endpoints),
        class_counts=frame.label_id_clean.iloc[endpoints].value_counts().sort_index().to_dict(),
        equals_cached_endpoints=True, equals_cached_labels=True)
path = here / "gshp_data" / "independent_audit.json"
path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

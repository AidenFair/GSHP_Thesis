"""Prepare traceable, steady RP-1043 records from the public original workbooks."""

import csv
import hashlib
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path, PurePosixPath
from xml.etree import ElementTree
from zipfile import ZipFile

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "reader"))
import xlrd

SOURCE = ROOT / "sources" / "ashrae"
OUTPUT = SOURCE / "prepared"
LABELS = ["Normal", "RCW", "REW", "EO", "RL", "RO", "CF", "NC"]
NORMAL = [
    "normal1", "normal", "normal2", "normal r", "normal r1", "normal eo",
    "normal cf", "normal cf2", "normal cf3", "normal cf4", "normal cf5",
    "normal cf6", "normal nc",
]
RUNS = [
    NORMAL, [f"fwc{i}" for i in (10, 20, 30, 40)],
    [f"fwe{i}" for i in (10, 20, 30, 40)],
    ["eo14", "eo32", "eo50", "eo68--unsteady test1"],
    [f"rl{i}" for i in (10, 20, 30, 40)], [f"ro{i}" for i in (10, 20, 30, 40)],
    ["cf12", "cf20", "cf30", "cf45"], ["nc1", "nc2", "nc3", "nc5"],
]

# Ji et al. specify the variables and filter family, but do not publish these
# numerical settings. They are fixed before fitting or evaluating any model.
HALF_LIFE_SECONDS = 60
VARIANCE_LIMIT_F2 = 0.25
END_WINDOW_SECONDS = 25 * 60
LOCAL_TOLERANCE = np.array([3.0, 4.0, 15.0])  # TEO (F), TCI (F), Evap Tons
BENCHMARK_TOLERANCE = np.array([4.0, 5.0, 25.0])
CONTROL = ["TEO", "TCI", "Evap Tons"]


def table_s2():
    ns = {"w": "http://schemas.openxmlformats.org/wordprocessingml/2006/main"}
    with ZipFile(ROOT / "sources" / "mmc1.docx") as doc:
        body = ElementTree.fromstring(doc.read("word/document.xml"))
    table = body.findall(".//w:tbl", ns)[1]
    return ["".join(t.text or "" for t in row.findall("w:tc", ns)[1].findall(".//w:t", ns)).strip()
            for row in table.findall("w:tr", ns)[1:]]


def numbers(sheet, columns):
    """BIFF errors and blanks retain their row position but become missing."""
    data = np.empty((sheet.nrows - 1, len(columns)), dtype=np.float64)
    for j, column in enumerate(columns):
        values = sheet.col_values(column, 1)
        kinds = sheet.col_types(column, 1)
        data[:, j] = [v if t == xlrd.XL_CELL_NUMBER else np.nan for v, t in zip(values, kinds)]
    return data


def operating_trials(book):
    # Each row of the archive's Steady States sheet is an average of five
    # Reduced Data Set records spaced two minutes apart. Recover its time anchor
    # from the recorded values, independently per file (not a guessed schedule).
    reduced = book.sheet_by_name("Reduced Data Set")
    steady = book.sheet_by_name("Steady States")
    water = ["TEI", "TWEI", "TEO", "TWEO", "TCI", "TWCI"]
    reduced_columns = reduced.row_values(0)
    steady_columns = steady.row_values(0)
    observations = numbers(reduced, [reduced_columns.index(k) for k in water])
    target = numbers(steady, [steady_columns.index(k) for k in water])
    running_means = np.lib.stride_tricks.sliding_window_view(observations, 5, axis=0).mean(axis=-1)
    squared_error = np.square(target[:, None, :] - running_means).mean(axis=2)
    squared_error[~np.isfinite(squared_error)] = np.inf
    matched = np.argmin(squared_error, axis=1)
    errors = np.sqrt(squared_error[np.arange(len(target)), matched])
    seconds = numbers(reduced, [0])[:, 0][matched + 4] * 60
    if len(seconds) != 27 or not np.all(np.diff(seconds) > 0) or np.max(errors) > 1e-5:
        raise ValueError(f"Cannot verify the 27 chronological test anchors, RMSE {errors.tolist()}")
    centers = numbers(steady, [steady_columns.index(k) for k in CONTROL])
    return seconds, centers, float(np.max(errors))


def smooth_variance(times, values):
    variance = np.full_like(values, np.inf)
    mean = None
    for i, value in enumerate(values):
        if not np.all(np.isfinite(value)) or not np.isfinite(times[i]):
            mean = None
            continue
        dt = times[i] - times[i - 1] if i else 0
        if mean is None or not 0 < dt <= 25:
            mean = value.copy()
            state = np.zeros_like(value)
            start = times[i]
            continue
        decay = 2 ** (-dt / HALF_LIFE_SECONDS)
        residual = value - mean
        state = decay * (state + (1 - decay) * np.square(residual))
        mean += (1 - decay) * residual
        if times[i] - start >= 3 * HALF_LIFE_SECONDS:
            variance[i] = state
    return variance


def write_csv(name, rows):
    with (OUTPUT / name).open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def prepare():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    features = table_s2()
    archive = SOURCE / "ASHRAE_RP-1043.zip"
    if hashlib.md5(archive.read_bytes()).hexdigest() != "390f7619c61c43b05f425f10c249aba8":
        raise ValueError("Unexpected source ZIP digest")
    file_rows, group_rows = [], []
    stores = defaultdict(list)
    with ZipFile(archive) as z:
        members = {PurePosixPath(n).stem: n for n in z.namelist() if n.endswith(".xls")}
        for class_id, stems in enumerate(RUNS):
            for rank, stem in enumerate(stems, start=1):
                severity = rank if class_id else 0
                file_id = len(file_rows)
                book = xlrd.open_workbook(file_contents=z.read(members[stem]), on_demand=True)
                anchors, centers, error = operating_trials(book)
                if file_id == 0:
                    benchmark = centers.copy()  # source index identifies normal1 as the reference test
                sheet = book.sheet_by_name("Complete Data Set")
                header = [str(c).strip() for c in sheet.row_values(0)]
                # The two early runs abbreviate this label. The next column is
                # the separately stored fractional Heat Balance% in both formats.
                if stem in {"fwc30", "fwc40"} and header[41:43] == ["Heat Balance", "Heat Balance%"]:
                    header[41] = "Heat Balance (kW)"
                if header[2:] != features:
                    raise ValueError(f"{stem}: measured fields differ from Table S2")
                raw = numbers(sheet, list(range(len(header))))
                x = raw[:, 2:]
                time = raw[:, 0]
                actual = x[:, [features.index(k) for k in CONTROL]]
                temps = x[:, [features.index(k) for k in ("TWEI", "TWEO", "TWCI")]]
                ok = np.isfinite(raw).all(axis=1)
                ok &= (x[:, features.index("Unit Status")] == 20)
                ok &= (x[:, features.index("kW")] > 0) & (x[:, features.index("kW")] < 250)
                ok &= (x[:, features.index("FWE")] > 0) & (x[:, features.index("FWC")] > 0)
                ok &= (actual[:, 2] > 0) & (actual[:, 2] <= 150)
                ok &= ((temps > 30) & (temps < 115)).all(axis=1)
                ok &= (smooth_variance(time, temps) <= VARIANCE_LIMIT_F2).all(axis=1)
                count = 0
                for group, end in enumerate(anchors):
                    keep = ok & (time > end - END_WINDOW_SECONDS) & (time <= end + 0.05)
                    keep &= (np.abs(actual - centers[group]) <= LOCAL_TOLERANCE).all(axis=1)
                    keep &= (np.abs(actual - benchmark[group]) <= BENCHMARK_TOLERANCE).all(axis=1)
                    # Archive test notes explicitly identify these as compromised.
                    excluded = ((stem.startswith("eo68") and group == 0)
                                or (stem == "normal cf3" and group == 15))
                    if excluded:
                        keep[:] = False
                    selected = np.flatnonzero(keep)
                    row = selected + 2  # one-based Excel row including header
                    stores["x"].append(x[selected].astype("float32"))
                    stores["y"].append(np.full(len(row), class_id, dtype="int8"))
                    stores["severity"].append(np.full(len(row), severity, dtype="int8"))
                    stores["group"].append(np.full(len(row), group, dtype="int8"))
                    stores["file_id"].append(np.full(len(row), file_id, dtype="int16"))
                    stores["row"].append(row.astype("int32"))
                    stores["time_seconds"].append(time[selected])
                    stores["index"].append(file_id * 1000000 + row)
                    group_rows.append(dict(file_id=file_id, class_name=LABELS[class_id], severity=severity,
                                           group=group, original_test=group+1, end_seconds=round(end, 3),
                                           mean_TEO_F=round(centers[group, 0], 3),
                                           mean_TCI_F=round(centers[group, 1], 3),
                                           mean_Evap_Tons=round(centers[group, 2], 3),
                                           archive_warning_excluded=int(excluded), selected_before_dedup=len(row)))
                    count += len(row)
                file_rows.append(dict(file_id=file_id, source=members[stem], sheet="Complete Data Set",
                                      class_name=LABELS[class_id], severity=severity, original_rows=len(x),
                                      max_anchor_RMSE_F=error, selected_before_dedup=count))
                book.release_resources()
    arrays = {k: np.concatenate(v) for k, v in stores.items()}
    ids = arrays["index"]
    if np.unique(ids).size != ids.size:
        raise ValueError("Overlapping trial intervals produced duplicate physical rows")

    # Use the exact 64 values as delivered to the model. Discard every instance
    # with conflicting labels, otherwise keep the first occurrence deterministically.
    matrix = arrays["x"].copy(order="C")
    matrix[matrix == 0] = 0  # canonicalize signed zeros
    keytype = np.dtype((np.void, matrix.dtype.itemsize * matrix.shape[1]))
    keys = matrix.view(keytype).ravel()
    _, first, inv, counts = np.unique(keys, return_index=True, return_inverse=True, return_counts=True)
    lower = np.full(len(first), len(LABELS), dtype=np.int8)
    upper = np.full(len(first), -1, dtype=np.int8)
    np.minimum.at(lower, inv, arrays["y"])
    np.maximum.at(upper, inv, arrays["y"])
    conflicting = lower != upper
    keep = np.sort(first[~conflicting])
    arrays = {k: v[keep] for k, v in arrays.items()}
    if not all(np.isfinite(v).all() for v in arrays.values()):
        raise ValueError("Retained nonfinite entries")
    row_counts = Counter(zip(arrays["file_id"].tolist(), arrays["group"].tolist()))
    file_counts = Counter(arrays["file_id"].tolist())
    for info in file_rows:
        info["retained"] = file_counts[info["file_id"]]
    for info in group_rows:
        info["retained"] = row_counts[info["file_id"], info["group"]]
    by_class = {}
    for class_id, label in enumerate(LABELS):
        selected = arrays["y"] == class_id
        by_class[label] = {
            "count": int(selected.sum()),
            "conditions": np.unique(arrays["group"][selected]).tolist(),
            "severity_counts": dict(Counter(arrays["severity"][selected].astype(int).tolist())),
            **{k: dict(Counter(arrays["x"][selected, features.index(k)].astype(float).tolist()))
               for k in ["Unit Status", "Active Fault"]},
        }
    audit = dict(source_doi="10.6084/m9.figshare.28435232.v1", features=features,
                 class_order=LABELS, class_summary=by_class, retained=len(keep),
                 input_rows=sum(f["original_rows"] for f in file_rows),
                 eligible_before_dedup=len(keys), exact_duplicate_groups=int(sum(counts > 1)),
                 duplicate_surplus_rows=int(np.sum(counts - 1)),
                 conflicting_class_groups=int(np.sum(conflicting)),
                 conflicting_class_rows=int(np.sum(counts[conflicting])),
                 excluded_members=sorted(name for name in members.values() if name not in
                                         {f["source"] for f in file_rows}))
    write_csv("files.csv", file_rows)
    write_csv("conditions.csv", group_rows)
    (OUTPUT / "audit.json").write_text(json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary = OUTPUT / "raw.incomplete.npz"
    np.savez_compressed(temporary, **arrays, columns=np.array(features))
    temporary.replace(OUTPUT / "raw.npz")
    print(json.dumps({k: v["count"] for k, v in by_class.items()}), flush=True)


if __name__ == "__main__":
    prepare()

"""Reproduce the case design, label transformation and audit the published test matrix."""

from collections import Counter
import csv
from itertools import product
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parent

# Class supports after Eq. (15), from Table 6 (simulation) and Table 7 (laboratory).
SIMULATED_COUNTS = {
    "EA": 136, "EA+LL": 32, "LL": 352, "NF": 380, "OC": 352, "OC+EA": 32,
    "OC+EA+LL": 36, "OC+LL": 372, "UC": 352, "UC+EA": 32,
    "UC+EA+LL": 36, "UC+LL": 372,
}
LAB_COUNTS = {"EA": 11, "LL": 19, "NF": 36, "OC": 5, "OC+LL": 6, "UC": 10, "UC+LL": 9}

# Table 3 triplets are refrigerant charge, evaporator airflow and LL fault severity (%).
FAULT_LEVELS = {
    "UC": ([70, 80, 90], [100], [0]),
    "UC+LL": ([70, 85], [100], [20, 30]),
    "UC+EA": ([70, 85], [70, 80], [0]),
    "UC+EA+LL": ([70, 85], [70, 80], [20, 30]),
    "OC": ([110, 120, 130], [100], [0]),
    "OC+EA": ([115, 130], [70, 80], [0]),
    "OC+LL": ([115, 130], [100], [20, 30]),
    "OC+EA+LL": ([115, 130], [70, 80], [20, 30]),
    "LL": ([100], [100], [10, 20, 30]),
    "EA": ([100], [50, 60, 70, 80, 90], [0]),
    "EA+LL": ([100], [70, 80], [20, 30]),
    "NF": ([100], [100], [0]),
}


def operating_grid(imposed):
    if imposed == "NF":
        return range(22, 29), [25, 30, 35, 40], range(30, 91, 10)
    members = imposed.split("+")
    if len(members) == 3:
        return [22, 25, 28], [25, 32.5, 40], [30, 60, 90]
    humidity = [30, 60, 90] if len(members) == 2 else [30, 50, 70, 90]
    return [22, 24, 26, 28], [25, 30, 35, 40], humidity


def relabel(imposed, airflow, tei, relative_humidity):
    # Eq. (15). An EA fault remains actionable below the boundary for 8% COP loss.
    threshold = 103.89 - 0.947 * tei - 0.242 * relative_humidity
    members = imposed.split("+")
    if airflow >= threshold and "EA" in members:
        members.remove("EA")
    return "+".join(members) or "NF"


def build_design():
    rows = []
    for imposed, levels in FAULT_LEVELS.items():
        for charge, airflow, ll, tei, tci, rh in product(*levels, *operating_grid(imposed)):
            rows.append({
                "case_id": f"sim-{len(rows) + 1:04d}", "imposed": imposed,
                "charge_pct_nominal": charge, "EA_pct_nominal": airflow, "LL_pct": ll,
                "Tei_C": tei, "Tci_C": tci, "RHei_pct": rh,
                "target": relabel(imposed, airflow, tei, rh),
            })
    counts = Counter(row["target"] for row in rows)
    if len(rows) != 2484 or counts != SIMULATED_COUNTS:
        raise ValueError(f"Condition expansion differs from Tables 3 and 6: {counts}")
    return rows


def audit_matrix(figure, names, diagram, expected):
    # The paper uses rows = predicted, columns = target for both figures.
    predicted_counts = [sum(row) for row in diagram]
    actual_counts = [sum(col) for col in zip(*diagram)]
    if dict(zip(names, actual_counts)) != expected:
        raise ValueError(f"Fig. {figure} counts differ from reported class supports.")
    diagonal = [row[i] for i, row in enumerate(diagram)]
    total = sum(actual_counts)
    balanced_accuracy = sum(tp / n for tp, n in zip(diagonal, actual_counts)) / len(names)
    weighted_f1 = sum(2 * tp * n / (n + pred) for tp, n, pred in
                      zip(diagonal, actual_counts, predicted_counts)) / total
    return {
        "source": f"Transcription of published Fig. {figure}, no locally trained predictions",
        "rows": "predicted", "columns": "actual", "classes": names, "counts": diagram,
        "n": total, "accuracy": sum(diagonal) / total,
        "balanced_accuracy": balanced_accuracy, "weighted_f1": weighted_f1,
    }


def audit_figure8():
    names = ["UC+LL", "UC+EA+LL", "UC+EA", "UC", "OC+LL", "OC+EA+LL",
             "OC+EA", "OC", "NF", "LL", "EA+LL", "EA"]
    counts = [
        [372, 32, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
        [0, 4, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
        [0, 0, 20, 0, 0, 0, 0, 0, 0, 0, 0, 0],
        [0, 0, 11, 352, 0, 0, 0, 0, 0, 0, 0, 0],
        [0, 0, 0, 0, 362, 0, 0, 2, 0, 0, 0, 0],
        [0, 0, 0, 0, 1, 34, 0, 0, 0, 0, 0, 0],
        [0, 0, 0, 0, 3, 2, 30, 0, 0, 1, 0, 0],
        [0, 0, 0, 0, 6, 0, 0, 349, 0, 0, 0, 0],
        [0, 0, 0, 0, 0, 0, 0, 0, 371, 0, 0, 84],
        [0, 0, 0, 0, 0, 0, 2, 1, 0, 351, 4, 0],
        [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 28, 0],
        [0, 0, 1, 0, 0, 0, 0, 0, 9, 0, 0, 52],
    ]
    return audit_matrix(8, names, counts, SIMULATED_COUNTS)


def audit_figure9():
    names = ["UC+LL", "UC", "OC+LL", "OC", "NF", "LL", "EA"]
    counts = [
        [9, 5, 0, 0, 0, 0, 0],
        [0, 5, 0, 0, 0, 0, 1],
        [0, 0, 6, 0, 0, 0, 0],
        [0, 0, 0, 5, 0, 0, 0],
        [0, 0, 0, 0, 36, 0, 7],
        [0, 0, 0, 0, 0, 19, 0],
        [0, 0, 0, 0, 0, 0, 3],
    ]
    return audit_matrix(9, names, counts, LAB_COUNTS)


if __name__ == "__main__":
    plan = build_design()
    with (ROOT / "simulation_design.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=plan[0])
        writer.writeheader()
        writer.writerows(plan)
    report = {
        "status": "Design and published metrics checked. Author feature tables unavailable.",
        "local_model_training": False,
        "simulated_design_rows": len(plan),
        "simulated_relabelled_supports": dict(Counter(case["target"] for case in plan)),
        "published_figure8_audit": audit_figure8(),
        "published_figure9_audit": audit_figure9(),
    }
    out = json.dumps(report, indent=2, allow_nan=False)
    (ROOT / "verification.json").write_text(out + "\n", encoding="utf-8")
    print(out)

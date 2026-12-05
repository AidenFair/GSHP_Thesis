"""Verify published field examples and reconcile the four independent fixture replays."""
import csv
import gzip
import json
import re
import zipfile
from collections import Counter
from math import prod

from replay import LEVELS, RESULTS, ROOT, aggregate, limits


def check_pnnl_cases():
    with zipfile.ZipFile(ROOT / "aircx-visualization.zip") as archive:
        unit_tests = archive.read("volttron-AIRCx-visualization-main/client/src/constants/filters.test.js").decode()
    pattern = r'filters\.aggregate\(([\d .*-]+),\s*([\d .*-]+), "(high|normal|low)"\)\.name\)\.toEqual\(filters\.parse\("(\w+)"\)'
    cases = re.findall(pattern, unit_tests)
    assert len(cases) == unit_tests.count("expect(filters.aggregate(")
    assert len(cases) > 0

    def count(expression):
        terms = [prod(float(factor) for factor in term.split("*")) for term in expression.split("-")]
        value = terms[0] - sum(terms[1:])
        assert value.is_integer()
        return int(value)

    for faults, passes, level, expected in cases:
        assert aggregate(count(faults), count(passes), level) == expected, (faults, passes, level, expected)
    return len(cases)


def field_example(faults, eligible):
    return {
        "faults": faults,
        "eligible_observations": eligible,
        "fault_fraction": faults / eligible,
        "threshold_counts_high_normal_low": list(limits(eligible)),
        "decisions": {s: aggregate(faults, eligible - faults, s) for s in LEVELS},
    }


def fixture_totals(summary):
    directory = RESULTS / summary["fixture"][:-4]
    with gzip.open(directory / "events.csv.gz", "rt", encoding="utf8", newline="") as stream:
        observed = Counter(r["diagnostic"] for r in csv.DictReader(stream))
    assert dict(observed) == summary["by_diagnostic"]
    with gzip.open(directory / "energy_impact.csv.gz", "rt", encoding="utf8", newline="") as stream:
        energy_rows = sum(1 for _ in csv.DictReader(stream))
    assert energy_rows == summary["energy_impact_rows"]
    with (directory / "periods.csv").open(encoding="utf8", newline="") as stream:
        periods = list(csv.DictReader(stream))
    assert len(periods) == summary["aggregate_rows"]
    for period in ("daily", "weekly", "monthly"):
        for level in LEVELS:
            rows = [r for r in periods if r["period"] == period and r["sensitivity"] == level]
            event_count = sum(int(r[state]) for r in rows for state in ("fault", "okay", "inconclusive", "off"))
            assert event_count == sum(observed.values())
    return sum(observed.values()), len(periods), energy_rows


if __name__ == "__main__":
    examples = {"figure_7_weekly": field_example(26, 52), "figure_8_monthly": field_example(133, 226)}
    assert all(example["decisions"]["high"] == "fault" for example in examples.values())
    assert limits(50) == (18, 25, 32)
    summaries = json.loads((RESULTS / "summary.json").read_text(encoding="utf8"))
    counts = [fixture_totals(s) for s in summaries]
    output = {
        "pnnl_published_aggregation_test_cases_matched": check_pnnl_cases(),
        "published_figures": examples,
        "figure_1_n50": {"paper_text_high_normal_low": [17, 25, 33],
                         "pnnl_discrete_quantiles_high_normal_low": list(limits(50))},
        "four_public_fixtures": {
            "input_rows": sum(s["input_rows"] for s in summaries),
            "rows_without_time": sum(s["no_timestamp"] for s in summaries),
            "timestamped_rows": sum(s["input_rows"] - s["no_timestamp"] for s in summaries),
            "events": sum(count[0] for count in counts),
            "period_diagnostic_sensitivity_rows": sum(count[1] for count in counts),
            "energy_impact_rows": sum(count[2] for count in counts),
        },
    }
    payload = json.dumps(output, indent=2)
    (RESULTS / "verification.json").write_text(payload, encoding="utf8")
    print(payload)

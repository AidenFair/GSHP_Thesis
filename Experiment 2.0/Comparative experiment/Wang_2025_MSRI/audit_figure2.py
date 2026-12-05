"""Read the printed Fig. 2(b) scores and compare Eq. (1) to printed Fig. 2(c)."""
import csv
from decimal import Decimal
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE / "Output"
D = Decimal

# Entries are transcribed from the publisher's figure, page 148.
# Retain the printed precision, including IG #31's three decimal places.
ROWS = {
    "MI": "32 1.0000;39 0.9087;21 0.8749;7 0.7594;11 0.5920;17 0.2261;31 0.2250;20 0.1965;36 0.1476;42 0.0361;33 0.0194",
    "IG": "32 1.0000;39 0.9087;21 0.8749;7 0.7594;11 0.5920;17 0.2261;31 0.225;20 0.1965;36 0.1476;42 0.0361;33 0.0194",
    "GR": "35 1.0000;39 0.6450;37 0.4071;21 0.3948;11 0.2245;40 0.1321;25 0.1066;17 0.0578;19 0.0395;24 0.0161;34 0.0029",
    "GI": "39 1.0000;32 0.9889;21 0.8672;14 0.6745;11 0.4551;31 0.1442;26 0.1402;20 0.1276;19 0.0898;42 0.0238;33 0.0096",
    "CS": "39 1.0000;32 0.9926;21 0.9075;14 0.7569;11 0.5566;31 0.2021;26 0.1969;19 0.1803;18 0.1291;42 0.0353;33 0.0143",
    "RF": "32 1.0000;30 0.5304;21 0.4513;29 0.4374;23 0.1600;2 0.0115;24 0.0110;27 0.0031;38 0.0008;34 0.0001;35 0.0000",
}
PRINTED_COMPOSITE = (
    "21 4.3618;32 4.1512;39 3.7187;11 2.0168;31 0.5308;7 0.5063;14 0.4771;35 0.3333;17 0.2550;"
    "19 0.1737;20 0.1310;26 0.1124;36 0.0984;30 0.0902;29 0.0740;18 0.0729;37 0.0679;33 0.0418;"
    "42 0.0328;23 0.0251;40 0.0220;25 0.0178;24 0.0089;2 0.0017;34 0.0010;27 0.0005;38 0.0001"
)


def pairs(values):
    return {int(feature): D(value) for feature, value in
            (pair.split() for pair in values.split(";"))}


def rounding_radius(x):
    return D(10) ** x.as_tuple().exponent / 2


def main():
    stage_two = {method: pairs(data) for method, data in ROWS.items()}
    reported = pairs(PRINTED_COMPOSITE)
    assert all(len(x) == 11 for x in stage_two.values())
    assert set(reported) == set().union(*stage_two.values())
    results = []
    for paper_rank, (feature, published) in enumerate(reported.items(), 1):
        kept = {m: scores[feature] for m, scores in stage_two.items() if feature in scores}
        m = len(kept)
        score = sum(kept.values()) * m / 6
        delta = score - published
        radius = sum(map(rounding_radius, kept.values())) * m / 6 + rounding_radius(published)
        row = dict(feature=feature, paper_rank=paper_rank, retained_count=m)
        row.update({method: kept.get(method, "") for method in ROWS})
        row.update(published=published, recalculated=score, delta=delta, rounding_bound=radius,
                   within_rounding=abs(delta) <= radius)
        results.append(row)
    for rank, row in enumerate(sorted(results, key=lambda x: -x["recalculated"]), 1):
        row["recalculated_rank"] = rank
    OUT.mkdir(exist_ok=True)
    with (OUT / "Fig2_recalculation.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=results[0])
        writer.writeheader()
        writer.writerows(results)
    summary = dict(rows=len(results), within_display_rounding=sum(r["within_rounding"] for r in results),
                   outside_display_rounding=[r["feature"] for r in results if not r["within_rounding"]],
                   same_rank=sum(r["paper_rank"] == r["recalculated_rank"] for r in results),
                   top_four=[r["feature"] for r in results if r["recalculated_rank"] <= 4])
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

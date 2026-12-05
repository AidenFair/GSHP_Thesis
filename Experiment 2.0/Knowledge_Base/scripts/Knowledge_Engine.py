"""Deterministic single-sample matching against KB2; no fitting or temporal input.

Two equally weighted blocks: relative feature agreement and intuitive-evidence
P10-P90 membership. Scores are heuristic matches, NOT calibrated probabilities.
Defaults are declared engineering choices, not tuned on experiment labels.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
import re

BASE = Path(__file__).resolve().parents[1]
LEVELS = {"低于正常值很多": -2, "低于正常值": -1, "正常范围内": 0,
          "高于正常值": 1, "高于正常值很多": 2}
NUMBER = r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)"


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def finite(value):
    try:
        number = float(value)
        return number if math.isfinite(number) else None
    except (ValueError, TypeError):
        return None


class KnowledgeEngine:
    def __init__(self, base=BASE, min_score=.6, min_margin=.1, min_coverage=.5, use_fixed=True):
        self.base = Path(base)
        self.settings = dict(min_score=min_score, min_margin=min_margin, min_coverage=min_coverage)
        if any(not 0 <= v <= 1 for v in self.settings.values()):
            raise ValueError("Thresholds must be between zero and one")
        source = self.base / "Knowledge_Base.jsonl"
        self.hashes = {source.name: hashlib.sha256(source.read_bytes()).hexdigest()}
        self.use_fixed = use_fixed
        fixed = self.base / "固定阈值先验经验.json"
        self.fixed = read_json(fixed)["rules_by_unit"] if use_fixed else {}
        if use_fixed:
            self.hashes[fixed.name] = hashlib.sha256(fixed.read_bytes()).hexdigest()
        self.baselines, self.cards = {}, {}
        for unit in ("303", "304"):
            path = self.base / f"_analysis/相对高低_{unit}.json"
            self.baselines[unit] = read_json(path)["variables"]
            self.hashes[str(path.relative_to(self.base))] = hashlib.sha256(path.read_bytes()).hexdigest()
            self.cards[unit] = {}
        records = [json.loads(line) for line in source.read_text(encoding="utf-8-sig").splitlines() if line.strip()]
        for record in records:
            match = re.fullmatch(r"(303|304)_(data|evidence)_class_(\d+)", record["id"])
            if not match:
                continue
            unit, kind, label = match.groups()
            card = self.cards[unit].setdefault(int(label), {})
            if kind in card:
                raise ValueError(f"Duplicate record: {record['id']}")
            if kind == "data":
                features = {}
                for line in record["content"].splitlines()[1:]:
                    field, level = line.rstrip("。").split("：", 1)
                    if level not in LEVELS or field not in self.baselines[unit]:
                        raise ValueError(f"Unrecognized feature/level: {line}")
                    features[field] = level
                if not features:
                    raise ValueError("Empty feature record")
                card[kind] = dict(id=record["id"], features=features)
            else:
                evidence = []
                for line in record["content"].splitlines()[1:]:
                    field = re.search(r"\*\*(.+?)\*\*", line)
                    interval = re.search(rf"P10[–—-]P90为({NUMBER})[–—-]({NUMBER})", line)
                    if not field or not interval:
                        raise ValueError(f"Unparsed evidence: {line}")
                    low, high = map(float, interval.groups())
                    if low > high:
                        raise ValueError("Reversed evidence range")
                    evidence.append(dict(variable=field[1], low=low, high=high, source_text=line))
                if not evidence:
                    raise ValueError("Empty evidence record")
                card[kind] = dict(id=record["id"], evidence=evidence)
        for cards in self.cards.values():
            if not cards or any(set(card) != {"data", "evidence"} for card in cards.values()):
                raise ValueError("Missing class knowledge")

    def level(self, unit, field, value):
        baseline = self.baselines[str(unit)][field]
        low, high = baseline["normal_p10"], baseline["normal_p90"]
        # Preserve the existing boundary convention, including negative ranges.
        very_low = low - .2 * abs(low)
        very_high = high + .2 * abs(high)
        code = -2 if value < very_low else -1 if value < low else 0 if value <= high else 1 if value <= very_high else 2
        return next(name for name, number in LEVELS.items() if number == code)

    def predict(self, row, unit, candidates=None):
        unit = str(unit)
        if unit not in self.cards:
            raise ValueError("unit must be 303 or 304")
        labels = sorted(self.cards[unit]) if candidates is None else list(candidates)
        if not labels or len(labels) != len(set(labels)) or any(type(k) is not int or k not in self.cards[unit] for k in labels):
            raise ValueError("Candidates must be distinct class IDs present in the target unit")
        fixed_match = None
        if self.use_fixed:
            for rule in sorted(self.fixed[unit], key=lambda rule: rule["priority"]):
                if rule["target_label_id"] not in labels:
                    continue
                groups = [rule["all"]] if "all" in rule else rule["any_groups"]
                for group in groups:
                    checks = []
                    for condition in group:
                        value = finite(row.get(condition["field"]))
                        op, threshold = condition["op"], condition["value"]
                        if op not in ("<=", ">=", "<", ">", "==", "between"):
                            raise ValueError(f"Unknown fixed-rule operator: {op}")
                        matched = False if value is None else (
                            threshold[0] <= value <= threshold[1] if op == "between" else
                            value <= threshold if op == "<=" else value >= threshold if op == ">=" else
                            value < threshold if op == "<" else value > threshold if op == ">" else value == threshold)
                        checks.append(dict(**condition, observed=value, matched=matched))
                    if all(check["matched"] for check in checks):
                        fixed_match = dict(rule_id=rule["id"], label_id=rule["target_label_id"], checks=checks,
                                           knowledge_id=f"{unit}_fixed_prior", historical_confidence=rule["confidence"])
                        break
                if fixed_match:
                    break
        values = {field: finite(row.get(field)) for field in self.baselines[unit]}
        actual = {field: self.level(unit, field, value) for field, value in values.items() if value is not None}
        rankings = []
        for label in labels:
            card = self.cards[unit][label]
            checks, feature_scores, interval_scores = [], [], []
            for field, expected in card["data"]["features"].items():
                observed = actual.get(field)
                if observed is None:
                    score = None
                else:
                    a, b = LEVELS[observed], LEVELS[expected]
                    score = 1.0 if a == b else .5 if a * b > 0 else 0.0
                    feature_scores.append(score)
                checks.append(dict(knowledge_id=card["data"]["id"], variable=field,
                                   value=values[field], observed_level=observed, expected_level=expected,
                                   normal_range=[self.baselines[unit][field]["normal_p10"], self.baselines[unit][field]["normal_p90"]], match=score))
            for evidence in card["evidence"]["evidence"]:
                value = finite(row.get(evidence["variable"]))
                score = None if value is None else float(evidence["low"] <= value <= evidence["high"])
                if score is not None:
                    interval_scores.append(score)
                checks.append(dict(knowledge_id=card["evidence"]["id"], variable=evidence["variable"], value=value,
                                   class_range=[evidence["low"], evidence["high"]], match=score,
                                   note="P10-P90 typical range; outside is a mismatch, not proof excluding the class"))
            feature_coverage = len(feature_scores) / len(card["data"]["features"])
            interval_coverage = len(interval_scores) / len(card["evidence"]["evidence"])
            feature_score = sum(feature_scores) / len(feature_scores) if feature_scores else 0.0
            interval_score = sum(interval_scores) / len(interval_scores) if interval_scores else 0.0
            # Missing blocks do not transfer their weight to the other block.
            score = .5 * feature_score + .5 * interval_score
            rankings.append(dict(label_id=label, score=score, feature_score=feature_score,
                                 interval_score=interval_score, feature_coverage=feature_coverage,
                                 evidence_coverage=interval_coverage, checks=checks))
        rankings.sort(key=lambda result: (-result["score"], result["label_id"]))
        best = rankings[0]
        margin = best["score"] - rankings[1]["score"] if len(rankings) > 1 else None
        enough = min(best["feature_coverage"], best["evidence_coverage"]) >= self.settings["min_coverage"]
        accepted = enough and best["score"] >= self.settings["min_score"] and (margin is None or (margin > 0 and margin >= self.settings["min_margin"]))
        reason = "证据覆盖不足" if not enough else "知识匹配程度不足" if best["score"] < self.settings["min_score"] else "候选之间区分不足" if not accepted else "相对特征与直观证据区间的综合匹配最高"
        return dict(unit_id=unit, label_id=fixed_match["label_id"] if fixed_match else best["label_id"] if accepted else None, suggested_label=best["label_id"],
                    state="fixed_rule" if fixed_match else "matched" if accepted else "uncertain",
                    reason=f"固定阈值经验命中：{fixed_match['rule_id']}" if fixed_match else reason,
                    fixed_match=fixed_match, use_fixed=self.use_fixed, margin=margin,
                    score_kind="heuristic knowledge match, not probability", settings=self.settings,
                    knowledge_sha256=self.hashes, rankings=rankings,
                    unused_fields=sorted(str(k) for k in row if k not in self.baselines[unit]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--unit", required=True, choices=("303", "304"))
    parser.add_argument("--sample", required=True, type=Path, help="JSON object of current measurements")
    parser.add_argument("--candidates", nargs="+", type=int, help="Optional candidate IDs, e.g. VTMamba Top-4")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = KnowledgeEngine().predict(read_json(args.sample), args.unit, args.candidates)
    text = json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text + "\n", encoding="utf-8")
    else:
        print(text)


if __name__ == "__main__":
    main()

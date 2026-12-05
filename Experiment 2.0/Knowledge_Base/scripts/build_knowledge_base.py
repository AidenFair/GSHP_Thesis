"""Build human-readable and retrieval views from the six current Markdown files."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import re

BASE = Path(__file__).resolve().parents[1]
KINDS = ("机组特征", "数据特征", "直观变量证据", "固定阈值先验经验")
SOURCE_BYTES = {
    (unit, kind): (BASE / f"{kind}_{unit}.md").read_bytes()
    for unit in ("303", "304") for kind in KINDS
}


def read_source(unit, kind):
    return SOURCE_BYTES[unit, kind].decode("utf-8-sig").replace("\r\n", "\n").replace("\r", "\n").strip()


def read_table(text):
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    assert all(line.startswith("|") and line.endswith("|") for line in lines)
    rows = [[cell.strip() for cell in re.split(r"(?<!\\)\|", line)[1:-1]] for line in lines]
    assert all(len(row) == len(rows[0]) for row in rows)
    assert all(re.fullmatch(r":?-{3,}:?", cell) for cell in rows[1])
    return rows[0], rows[2:]


def class_identity(text):
    match = re.fullmatch(r"(\d+)\s*[：:]\s*(.+)", text)
    assert match, text
    return match.group(1), match.group(2)


def build():
    sections = ["# Knowledge Base"]
    records = []
    for unit in ("303", "304"):
        profile = read_source(unit, "机组特征")
        profile_lines = profile.splitlines()
        if re.fullmatch(rf"{unit}机组(?:的)?典型画像[：:]", profile_lines[0].strip()):
            profile = "\n".join(profile_lines[1:]).strip()
        data = read_source(unit, "数据特征")
        evidence = read_source(unit, "直观变量证据")
        fixed = read_source(unit, "固定阈值先验经验")
        sections.extend([
            f"## {unit}机组", "### 机组特征", profile,
            "### 数据特征", data, "### 直观证据变量", evidence,
            "### 固定阈值先验经验", fixed,
        ])
        records.append({"id": f"{unit}_profile", "unit_id": unit,
                        "knowledge_type": "机组特征", "content": profile})
        records.append({"id": f"{unit}_fixed_prior", "unit_id": unit,
                        "knowledge_type": "固定阈值先验经验", "content": fixed})
        header, variable_rows = read_table(data)
        classes = [class_identity(label) for label in header[1:]]
        assert len({label for label, _ in classes}) == len(classes)
        assert len({row[0] for row in variable_rows}) == len(variable_rows)
        allowed_levels = {"低于正常值很多", "低于正常值", "正常范围内", "高于正常值", "高于正常值很多"}
        assert all(cell in allowed_levels for row in variable_rows for cell in row[1:])
        for column, (label, name) in enumerate(classes, 1):
            content = [f"{unit}机组，类别{label}：{name}（label_id_clean={label}）的数据特征："]
            content += [f"{row[0]}：{row[column]}。" for row in variable_rows]
            records.append({"id": f"{unit}_data_class_{label}", "unit_id": unit,
                            "knowledge_type": "数据特征", "content": "\n".join(content)})
        evidence_header, evidence_rows = read_table(evidence)
        assert len(evidence_header) == 4
        assert [class_identity(row[0]) for row in evidence_rows] == classes
        for row in evidence_rows:
            label, name = class_identity(row[0])
            items = [cell for cell in row[1:] if cell not in {"", "—", "-"}]
            assert 1 <= len(items) <= 3
            content = [f"{unit}机组，类别{label}：{name}（label_id_clean={label}）的直观证据变量："]
            content += [f"{number}. {item}" for number, item in enumerate(items, 1)]
            records.append({"id": f"{unit}_evidence_class_{label}", "unit_id": unit,
                            "knowledge_type": "直观证据变量", "content": "\n".join(content)})

    assert len({r["id"] for r in records}) == len(records)
    assert all(list(r) == ["id", "unit_id", "knowledge_type", "content"] for r in records)
    assert all(isinstance(value, str) and value for r in records for value in r.values())
    # Fail before writing if a source was edited during this build.
    for (unit, kind), original in SOURCE_BYTES.items():
        assert (BASE / f"{kind}_{unit}.md").read_bytes() == original
    markdown = "\n\n".join(sections) + "\n"
    jsonl = "\n".join(json.dumps(r, ensure_ascii=False) for r in records) + "\n"
    (BASE / "Knowledge_Base.md").write_text(markdown, encoding="utf-8")
    (BASE / "Knowledge_Base.jsonl").write_text(jsonl, encoding="utf-8")
    decoded = [json.loads(line) for line in (BASE / "Knowledge_Base.jsonl").read_text(encoding="utf-8").splitlines()]
    assert decoded == records
    report = {
        "sources": {f"{kind}_{unit}.md": hashlib.sha256(raw).hexdigest()
                    for (unit, kind), raw in SOURCE_BYTES.items()},
        "outputs": {name: hashlib.sha256((BASE / name).read_bytes()).hexdigest()
                    for name in ("Knowledge_Base.md", "Knowledge_Base.jsonl")},
        "record_count": len(records),
        "records_by_unit": dict(Counter(r["unit_id"] for r in records)),
        "records_by_type": dict(Counter(r["knowledge_type"] for r in records)),
        "record_characters": {"min": min(len(r["content"]) for r in records),
                              "max": max(len(r["content"]) for r in records)},
        "chunking": "One profile per unit, one complete data-feature record per class, one evidence record per class.",
    }
    (BASE / "_analysis/knowledge_base_build.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps({key: value for key, value in report.items() if key not in {"sources", "outputs"}}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    build()

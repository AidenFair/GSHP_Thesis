"""Check persisted vectors, unit filtering and two observation-only example queries."""
from datetime import datetime, timezone

import numpy as np
from qdrant_client import QdrantClient, models

from kb_common import BASE, DATABASE, DIMENSION, point_id, write_json
from retrieve_knowledge import KnowledgeRetriever

QUERIES = {
    "303": "低级电机负载保持较高水平，高级电机负载接近零，两级负载明显不对称，冷凝器制冷剂压力约119。",
    "304": "两级电机负载都接近零，HS压缩机排气温度很低，冷冻水出水温度明显偏高。",
}


def main():
    examples = {}
    report = {"checked_at_utc": datetime.now(timezone.utc).isoformat(), "checks": {}}
    with KnowledgeRetriever() as retriever:
        collection = retriever.collection
        records, cursor = retriever.client.scroll(collection, limit=1000, with_vectors=True)
        expected = {r["id"]: r for r in retriever.knowledge}
        assert cursor is None and len(records) == len(expected)
        assert {r.payload["id"]: r.payload for r in records} == expected
        assert all(str(r.id) == point_id(r.payload["id"]) for r in records)
        vectors = np.asarray([r.vector for r in records], dtype=np.float32)
        assert vectors.shape == (len(expected), DIMENSION) and np.isfinite(vectors).all()
        assert np.allclose(np.linalg.norm(vectors, axis=1), 1, atol=1e-5)
        assert all(r.payload["knowledge_type"] != "机组特征" for r in records)
        report["checks"].update(payload_matches_source=True, unique_stable_ids=True,
                                 vectors_finite_and_normalized=True, profiles_excluded=True)
        for unit, query in QUERIES.items():
            result = retriever.retrieve(unit, query)
            assert result["fixed_profile"] == retriever.profiles[unit]
            assert len(result["matches"]) == 4
            assert all(hit["unit_id"] == unit and hit["knowledge_type"] != "机组特征"
                       for hit in result["matches"])
            examples[unit] = result
            evidence = retriever.retrieve(unit, query, 2, "直观证据变量")
            assert all(hit["knowledge_type"] == "直观证据变量" for hit in evidence["matches"])
        query_vectors = {unit: retriever.encoder.encode_query(query, normalize_embeddings=True).tolist()
                         for unit, query in QUERIES.items()}
        report["checks"].update(unit_filter=True, type_filter=True, correct_fixed_profile=True)
    # Reopen the database after the first client closes, then repeat the same searches.
    client = QdrantClient(path=str(DATABASE))
    try:
        for unit, vector in query_vectors.items():
            hits = client.query_points(collection, query=vector, limit=4,
                query_filter=models.Filter(must=[models.FieldCondition(
                    key="unit_id", match=models.MatchValue(value=unit))]), with_payload=True).points
            assert [hit.payload["id"] for hit in hits] == [hit["id"] for hit in examples[unit]["matches"]]
            assert np.allclose([hit.score for hit in hits], [hit["score"] for hit in examples[unit]["matches"]], atol=1e-5)
    finally:
        client.close()
    report["checks"]["reopen_and_repeat_search"] = True
    report["vector_count"] = len(expected)
    report["dimension"] = DIMENSION
    report["queries"] = {unit: {"query": QUERIES[unit], "results": [
        {key: hit[key] for key in ("id", "knowledge_type", "score")} for hit in result["matches"]]}
        for unit, result in examples.items()}
    report["note"] = "检索功能验证；不是故障诊断准确率评估。查询只含变量观测，不含类别标签。"
    output = BASE / "verification"
    output.mkdir(exist_ok=True)
    for unit, result in examples.items():
        write_json(output / f"retrieval_example_{unit}.json", result)
        (output / f"llm_context_{unit}.txt").write_text(result["llm_context"] + "\n", encoding="utf-8")
    write_json(output / "verification_report.json", report)
    print(f"PASS: {len(expected)} persisted vectors; both units retrieved; fixed profiles correct.")
    for unit, result in examples.items():
        print(unit, [(hit["id"], round(hit["score"], 4)) for hit in result["matches"]])


if __name__ == "__main__":
    main()

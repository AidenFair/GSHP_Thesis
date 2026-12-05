"""Retrieve class knowledge and attach the correct fixed profile for an LLM."""
import argparse
import json
from pathlib import Path

from qdrant_client import QdrantClient, models

from kb_common import (BASE, DATABASE, DIMENSION, RETRIEVAL_TYPES, read_source,
                       model_fingerprint, load_encoder, encode, write_json, sha256)


class KnowledgeRetriever:
    def __init__(self, db=DATABASE, device="cpu", threads=4):
        self.db = Path(db)
        self.manifest = json.loads((self.db / "index_manifest.json").read_text(encoding="utf-8"))
        self.source_path = BASE / self.manifest["source"]
        _, self.profiles, self.knowledge, source_hash = read_source(self.source_path)
        if source_hash != self.manifest["source_sha256"]:
            raise ValueError("Knowledge_Base.jsonl changed: rebuild the vector index before retrieving")
        model_dir = BASE / self.manifest["embedding"]["model_dir"]
        fingerprint = model_fingerprint(model_dir)
        if any(fingerprint[key] != self.manifest["embedding"][key] for key in fingerprint):
            raise ValueError("Embedding model differs from the model used to build the database")
        self.encoder = load_encoder(model_dir, device, threads)
        self.client = QdrantClient(path=str(self.db))
        try:
            self.collection = self.manifest["collection"]
            info = self.client.get_collection(self.collection)
            if info.config.params.vectors.size != DIMENSION:
                raise ValueError("Database vector dimension mismatch")
            if info.config.params.vectors.distance != models.Distance.COSINE:
                raise ValueError("Database distance must be Cosine")
            if self.client.count(self.collection, exact=True).count != self.manifest["vector_count"]:
                raise ValueError("Database record count mismatch")
        except Exception:
            self.client.close()
            raise

    def retrieve(self, unit_id, query, top_k=4, knowledge_type=None):
        if sha256(self.source_path) != self.manifest["source_sha256"]:
            raise ValueError("Knowledge source changed: rebuild the index and reopen the retriever")
        unit_id = str(unit_id)
        if unit_id not in self.profiles:
            raise ValueError(f"Unknown unit: {unit_id}")
        if not query.strip() or top_k < 1:
            raise ValueError("Query must be nonempty and top_k must be positive")
        if knowledge_type is not None and knowledge_type not in RETRIEVAL_TYPES:
            raise ValueError("Only class knowledge can be retrieved; profiles are fixed context")
        vectors, _ = encode(self.encoder, [query], query=True)
        must = [models.FieldCondition(key="unit_id", match=models.MatchValue(value=unit_id))]
        if knowledge_type:
            must.append(models.FieldCondition(key="knowledge_type", match=models.MatchValue(value=knowledge_type)))
        hits = self.client.query_points(
            collection_name=self.collection, query=vectors[0].tolist(),
            query_filter=models.Filter(must=must), limit=top_k,
            search_params=models.SearchParams(exact=True), with_payload=True,
        ).points
        matches = [{"score": float(hit.score), **hit.payload} for hit in hits]
        profile = self.profiles[unit_id]
        context = [f"【{unit_id}机组画像：固定提供】", profile["content"],
                   "【当前样本观测】", query, "【检索到的参考知识】"]
        for match in matches:
            context += [f"来源：{match['id']}；类型：{match['knowledge_type']}", match["content"]]
        return {"unit_id": unit_id, "query": query, "fixed_profile": profile,
                "matches": matches, "score_meaning": "余弦相似度，非故障概率",
                "llm_context": "\n\n".join(context)}

    def close(self):
        self.client.close()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--unit", required=True, choices=["303", "304"])
    parser.add_argument("--query", required=True)
    parser.add_argument("--top-k", type=int, default=4)
    parser.add_argument("--type", choices=sorted(RETRIEVAL_TYPES))
    parser.add_argument("--db", type=Path, default=DATABASE)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    with KnowledgeRetriever(args.db, args.device) as retriever:
        result = retriever.retrieve(args.unit, args.query, args.top_k, args.type)
    if args.output:
        write_json(args.output, result)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

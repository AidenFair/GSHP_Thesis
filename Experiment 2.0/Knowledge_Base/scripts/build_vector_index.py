"""Build a persistent Qdrant database, excluding the fixed unit profiles."""
import argparse
from collections import Counter
from datetime import datetime, timezone
import importlib.metadata
import os
from pathlib import Path
import uuid

from qdrant_client import QdrantClient, models

from kb_common import (BASE, SOURCE, DATABASE, MODEL_DIR, COLLECTION, DIMENSION,
                       read_source, sha256, write_json, point_id, model_fingerprint,
                       load_encoder, encode)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=SOURCE)
    parser.add_argument("--db", type=Path, default=DATABASE)
    parser.add_argument("--model-dir", type=Path, default=MODEL_DIR)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    # Any directory rename stays inside this explicitly named project knowledge folder.
    database = args.db.resolve()
    if not database.is_relative_to(BASE.resolve()) or database == BASE.resolve():
        raise ValueError("Database must be a subdirectory of Knowledge_Base 2.0")
    records, profiles, knowledge, source_hash = read_source(args.source)
    fingerprint = model_fingerprint(args.model_dir)
    print(f"Encoding {len(knowledge)} records; {len(profiles)} profiles remain fixed context", flush=True)
    encoder = load_encoder(args.model_dir, args.device, args.threads)
    vectors, lengths = encode(encoder, [r["content"] for r in knowledge], show_progress=True)
    stage = database.with_name(f".{database.name}.building-{uuid.uuid4().hex[:8]}")
    if not stage.resolve().is_relative_to(BASE.resolve()):
        raise ValueError("Invalid staging path")
    client = QdrantClient(path=str(stage))
    try:
        client.create_collection(COLLECTION, vectors_config=models.VectorParams(
            size=DIMENSION, distance=models.Distance.COSINE))
        client.upsert(COLLECTION, points=[
            models.PointStruct(id=point_id(record["id"]), vector=vector.tolist(), payload=record)
            for record, vector in zip(knowledge, vectors)
        ], wait=True)
        if client.count(COLLECTION, exact=True).count != len(knowledge):
            raise RuntimeError("Stored point count mismatch")
    finally:
        client.close()
    # A fresh connection reads from disk and confirms complete payload preservation.
    reopened = QdrantClient(path=str(stage))
    try:
        points, next_page = reopened.scroll(COLLECTION, limit=len(knowledge) + 1, with_vectors=True)
        actual = {point.payload["id"]: point.payload for point in points}
        if next_page is not None or actual != {r["id"]: r for r in knowledge}:
            raise RuntimeError("Persisted payload differs from source")
    finally:
        reopened.close()
    if sha256(args.source) != source_hash:
        raise RuntimeError("Knowledge source changed during indexing; previous database preserved")
    manifest = {
        "database_name": "Knowledge_Victor_Base", "collection": COLLECTION,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "source": os.path.relpath(args.source.resolve(), BASE).replace("\\", "/"),
        "source_sha256": source_hash, "source_record_count": len(records),
        "vector_count": len(knowledge), "fixed_profile_ids": [r["id"] for r in profiles.values()],
        "vectors_by_unit": dict(Counter(r["unit_id"] for r in knowledge)),
        "vectors_by_type": dict(Counter(r["knowledge_type"] for r in knowledge)),
        "embedding": {**fingerprint, "dimension": DIMENSION, "normalized": True,
                      "model_dir": os.path.relpath(args.model_dir.resolve(), BASE).replace("\\", "/"),
                      "document_method": "encode_document", "query_method": "encode_query",
                      "max_input_tokens": max(lengths), "truncated": False},
        "storage": {"engine": "Qdrant", "mode": "local_persistent",
                    "distance": "Cosine", "search": "exact dense vector scan (local mode)",
                    "payload_fields": ["id", "unit_id", "knowledge_type", "content"]},
        "versions": {name: importlib.metadata.version(name) for name in (
            "qdrant-client", "sentence-transformers", "transformers", "torch", "numpy",
            "huggingface-hub", "tokenizers")},
    }
    write_json(stage / "index_manifest.json", manifest)
    # Preserve an earlier database when rebuilding; do not recursively delete any files.
    backup = None
    if database.exists():
        backup = database.with_name(f"{database.name}.backup-{uuid.uuid4().hex[:8]}")
        if not backup.resolve().is_relative_to(BASE.resolve()):
            raise ValueError("Invalid backup path")
        database.rename(backup)
    try:
        stage.rename(database)
    except Exception:
        if backup is not None:
            backup.rename(database)
        raise
    print(f"Ready: {database} ({len(knowledge)} vectors, {DIMENSION} dimensions)", flush=True)
    if backup:
        print(f"Previous database preserved at: {backup}", flush=True)


if __name__ == "__main__":
    main()

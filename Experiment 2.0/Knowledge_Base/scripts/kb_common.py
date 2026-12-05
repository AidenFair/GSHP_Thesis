"""Shared source validation, paths and BGE-M3 encoding for the knowledge database."""
import hashlib
import json
import os
from pathlib import Path
import uuid

import numpy as np

BASE = Path(__file__).resolve().parents[1]
SOURCE = BASE / "Knowledge_Base.jsonl"
DATABASE = BASE / "Knowledge_Victor_Base"
MODEL_DIR = BASE / "models/bge-m3"
COLLECTION = "Knowledge_Victor_Base"
MODEL_ID = "BAAI/bge-m3"
DIMENSION = 1024
FIELDS = {"id", "unit_id", "knowledge_type", "content"}
RETRIEVAL_TYPES = {"数据特征", "直观证据变量"}


def sha256(path):
    checksum = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            checksum.update(chunk)
    return checksum.hexdigest()


def write_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def read_source(path=SOURCE):
    raw = Path(path).read_bytes()
    records = [json.loads(line) for line in raw.decode("utf-8-sig").splitlines() if line.strip()]
    ids, profiles, knowledge = set(), {}, []
    for record in records:
        if set(record) != FIELDS or not all(isinstance(v, str) and v.strip() for v in record.values()):
            raise ValueError("Every knowledge record must have exactly four nonempty string fields")
        if record["id"] in ids:
            raise ValueError(f"Duplicate ID: {record['id']}")
        ids.add(record["id"])
        unit = record["unit_id"]
        if record["knowledge_type"] == "机组特征":
            if unit in profiles:
                raise ValueError(f"More than one profile for unit {unit}")
            profiles[unit] = record
        elif record["knowledge_type"] in RETRIEVAL_TYPES:
            knowledge.append(record)
        else:
            raise ValueError(f"Unknown knowledge_type: {record['knowledge_type']}")
    if not knowledge or set(profiles) != {r["unit_id"] for r in knowledge}:
        raise ValueError("Each unit must have exactly one profile and retrievable knowledge")
    return records, profiles, knowledge, hashlib.sha256(raw).hexdigest()


def point_id(record_id):
    return str(uuid.uuid5(uuid.NAMESPACE_URL, f"gshp-knowledge-v2:{record_id}"))


def model_fingerprint(model_dir):
    download = json.loads((Path(model_dir) / "download_manifest.json").read_text(encoding="utf-8"))
    if download["model_id"] != MODEL_ID:
        raise ValueError("Unexpected embedding model")
    return {
        "model_id": download["model_id"], "revision": download["revision"],
        "files_sha256": {name: sha256(Path(model_dir) / name) for name in download["files"]},
    }


def load_encoder(model_dir=MODEL_DIR, device="cpu", threads=4):
    # All inference is local. Model downloading is an explicit, separate operation.
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    from sentence_transformers import SentenceTransformer
    import torch
    torch.set_num_threads(threads)
    encoder = SentenceTransformer(str(model_dir), device=device, local_files_only=True,
                                  trust_remote_code=False)
    if encoder.get_sentence_embedding_dimension() != DIMENSION:
        raise ValueError("Embedding dimension must be 1024")
    encoder.eval()
    return encoder


def encode(encoder, texts, *, query=False, show_progress=False):
    lengths = [len(encoder.tokenizer(text, truncation=False)["input_ids"]) for text in texts]
    if any(length > encoder.max_seq_length for length in lengths):
        raise ValueError("Input exceeds the encoder limit; refusing silent truncation")
    method = encoder.encode_query if query else encoder.encode_document
    vectors = method(texts, batch_size=2, normalize_embeddings=True,
                     convert_to_numpy=True, show_progress_bar=show_progress)
    vectors = np.asarray(vectors, dtype=np.float32)
    if vectors.shape != (len(texts), DIMENSION) or not np.isfinite(vectors).all():
        raise ValueError("Invalid embedding shape or values")
    if not np.allclose(np.linalg.norm(vectors, axis=1), 1.0, atol=1e-5):
        raise ValueError("Embeddings are not unit normalized")
    return vectors, lengths

"""Download the pinned official BGE-M3 dense encoder; never upload knowledge."""
import argparse
import hashlib
import json
from pathlib import Path
import time
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

BASE = Path(__file__).resolve().parents[1]
MODEL_ID = "BAAI/bge-m3"
REVISION = "5617a9f61b028005a4858fdac845db406aefb181"
FILES = [
    "config.json", "config_sentence_transformers.json", "modules.json",
    "sentence_bert_config.json", "1_Pooling/config.json", "pytorch_model.bin",
    "sentencepiece.bpe.model", "special_tokens_map.json", "tokenizer.json",
    "tokenizer_config.json", "README.md",
]


def digest(path, info):
    if "lfs" in info:
        checksum = hashlib.sha256()
    else:
        checksum = hashlib.sha1()
        checksum.update(f"blob {path.stat().st_size}\0".encode())
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            checksum.update(chunk)
    return checksum.hexdigest()


def download_file(session, model_dir, name, info):
    target = model_dir / name
    target.parent.mkdir(parents=True, exist_ok=True)
    expected_hash = info["lfs"]["sha256"] if "lfs" in info else info["blobId"]
    expected_size = info.get("size") or info.get("lfs", {}).get("size")
    if target.exists() and digest(target, info) == expected_hash:
        print(f"Verified existing file: {name}", flush=True)
        return
    partial = target.with_name(target.name + ".part")
    for attempt in range(1, 7):
        offset = partial.stat().st_size if partial.exists() else 0
        if expected_size and offset == expected_size and digest(partial, info) == expected_hash:
            partial.replace(target)
            return
        try:
            headers = {"Range": f"bytes={offset}-"} if offset else {}
            url = f"https://huggingface.co/{MODEL_ID}/resolve/{REVISION}/{name}"
            with session.get(url, headers=headers, params={"download": "true", "t": str(time.time_ns())},
                             stream=True, timeout=(30, 90)) as response:
                response.raise_for_status()
                if offset and response.status_code == 206:
                    if not response.headers.get("Content-Range", "").startswith(f"bytes {offset}-"):
                        raise RuntimeError("Incorrect download range")
                else:
                    offset = 0
                written = offset
                last_report = time.monotonic()
                with partial.open("ab" if offset else "wb") as stream:
                    for chunk in response.iter_content(1024 * 1024):
                        stream.write(chunk)
                        written += len(chunk)
                        if time.monotonic() - last_report > 15:
                            print(f"{name}: {written / 1024**2:.0f} MiB downloaded", flush=True)
                            last_report = time.monotonic()
            if expected_size and partial.stat().st_size != expected_size:
                raise RuntimeError("Downloaded size differs from official metadata")
            if digest(partial, info) != expected_hash:
                # This is a task-created incomplete download, never a user source file.
                partial.write_bytes(b"")
                raise RuntimeError("Checksum differs from official metadata")
            partial.replace(target)
            print(f"Downloaded and verified: {name}", flush=True)
            return
        except (requests.RequestException, RuntimeError) as exc:
            # Do not print signed redirect URLs or proxy credentials from exception strings.
            print(f"Retry {attempt}/6 for {name}: {type(exc).__name__}", flush=True)
            if attempt == 6:
                raise RuntimeError(f"Download failed for {name}; rerun to resume") from None
            time.sleep(2)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, default=BASE / "models/bge-m3")
    args = parser.parse_args()
    session = requests.Session()
    session.mount("https://", HTTPAdapter(max_retries=Retry(total=5, backoff_factor=1,
                  status_forcelist=[429, 500, 502, 503, 504])))
    response = session.get(f"https://huggingface.co/api/models/{MODEL_ID}/revision/{REVISION}",
                           params={"blobs": "true"}, timeout=(30, 60))
    response.raise_for_status()
    metadata = response.json()
    if metadata["sha"] != REVISION:
        raise RuntimeError("Model revision mismatch")
    files_info = {item["rfilename"]: item for item in metadata["siblings"]}
    for name in sorted(FILES, key=lambda item: item != "pytorch_model.bin"):
        download_file(session, args.model_dir, name, files_info[name])
    missing = [name for name in FILES if not (args.model_dir / name).is_file()]
    if missing:
        raise RuntimeError(f"Model download incomplete: {missing}")
    (args.model_dir / "download_manifest.json").write_text(
        json.dumps({"model_id": MODEL_ID, "revision": REVISION,
                    "files": {name: files_info[name] for name in FILES}},
                   ensure_ascii=False, indent=2) + "\n", encoding="utf-8",
    )
    print(f"Model ready: {args.model_dir}", flush=True)


if __name__ == "__main__":
    main()

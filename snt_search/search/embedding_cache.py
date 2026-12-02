import json
from collections.abc import Callable
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from snt_search.chunks import LOCAL_RESULTS_DIR, Chunk


DEFAULT_CACHE_ROOT = LOCAL_RESULTS_DIR / "embeddings" / "e5"
CACHE_VERSION = 1


@dataclass(frozen=True)
class EmbeddingCache:
    directory: Path
    vectors: np.ndarray
    truncated_count: int
    hit: bool


def _digest(value: object) -> str:
    serialized = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return sha256(serialized.encode("utf-8")).hexdigest()


def _valid_vectors(vectors: object, row_count: int) -> bool:
    return (
        isinstance(vectors, np.ndarray)
        and vectors.ndim == 2
        and vectors.shape[0] == row_count
        and vectors.shape[1] > 0
        and vectors.dtype == np.float32
        and bool(np.isfinite(vectors).all())
    )


def load_or_build_embeddings(
    chunks: list[Chunk],
    encoder_settings: dict[str, int | str],
    encode_passages: Callable[[list[str]], tuple[np.ndarray, int]],
    cache_root: Path = DEFAULT_CACHE_ROOT,
) -> EmbeddingCache:
    if not chunks:
        raise ValueError("Корпус для векторизации пуст.")
    chunk_ids = [chunk["chunk_id"] for chunk in chunks]
    if len(set(chunk_ids)) != len(chunk_ids):
        raise ValueError("В корпусе повторяются ID фрагментов.")

    identity = {
        "version": CACHE_VERSION,
        "chunk_ids": chunk_ids,
        "corpus_sha256": _digest(chunks),
        "encoder": dict(encoder_settings),
    }
    directory = cache_root / _digest(identity)
    metadata_path = directory / "metadata.json"
    vectors_path = directory / "vectors.npy"

    try:
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        if isinstance(metadata, dict) and all(metadata.get(k) == v for k, v in identity.items()):
            truncated = metadata.get("truncated_count")
            with vectors_path.open("rb") as file:
                vectors = np.load(file, allow_pickle=False)
            if (
                _valid_vectors(vectors, len(chunks))
                and list(vectors.shape) == metadata.get("shape")
                and type(truncated) is int
                and 0 <= truncated <= len(chunks)
            ):
                return EmbeddingCache(directory, vectors, truncated, hit=True)
    except (OSError, ValueError, EOFError):
        # A missing or unreadable cache is rebuilt from the input.
        pass

    vectors, truncated = encode_passages([chunk["text"] for chunk in chunks])
    if (
        not _valid_vectors(vectors, len(chunks))
        or type(truncated) is not int
        or not 0 <= truncated <= len(chunks)
    ):
        raise ValueError("Энкодер вернул некорректную матрицу или число обрезанных фрагментов.")

    metadata = {**identity, "shape": list(vectors.shape), "truncated_count": truncated}
    directory.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=directory) as temp:
        staged_vectors = Path(temp) / vectors_path.name
        staged_metadata = Path(temp) / metadata_path.name
        np.save(staged_vectors, vectors, allow_pickle=False)
        staged_metadata.write_text(
            json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        staged_vectors.replace(vectors_path)
        staged_metadata.replace(metadata_path)
    return EmbeddingCache(directory, vectors, truncated, hit=False)

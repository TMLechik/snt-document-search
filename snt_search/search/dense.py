from functools import cache

import numpy as np

from snt_search.chunks import Chunk
from snt_search.search import Search, SearchResult
from snt_search.search.bm25 import tokenize
from snt_search.search.e5 import (
    DEFAULT_BATCH_SIZE,
    DEFAULT_MAX_TOKENS,
    DEFAULT_MODEL,
    E5Encoder,
    prepare_encoder,
)
from snt_search.search.embedding_cache import load_or_build_embeddings


def rank_vectors(
    corpus: list[Chunk],
    vectors: np.ndarray,
    query_vector: np.ndarray,
    top_k: int = 5,
    source: str | None = None,
) -> list[SearchResult]:
    """Rank unit vectors whose rows follow the order of the chunks in corpus."""
    if top_k < 1:
        raise ValueError("top_k должен быть положительным целым числом")
    if query_vector.ndim != 1 or vectors.shape != (len(corpus), query_vector.size):
        raise ValueError("Формы матрицы, вектора запроса и корпуса не совпадают.")

    scores = vectors @ query_vector
    if not np.isfinite(scores).all():
        raise ValueError("Оценки dense должны быть конечными числами.")
    results: list[SearchResult] = [
        {**chunk, "score": float(score)}
        for chunk, score in zip(corpus, scores, strict=True)
        if source is None or source in (chunk["source_type"], chunk["source_id"])
    ]
    results.sort(key=lambda result: (-result["score"], result["chunk_id"]))
    return results[:top_k]


def make_dense_search(
    corpus: list[Chunk],
    *,
    model: str = DEFAULT_MODEL,
    device: str = "cpu",
    batch_size: int = DEFAULT_BATCH_SIZE,
    max_tokens: int = DEFAULT_MAX_TOKENS,
) -> Search:
    corpus = list(corpus)

    @cache
    def load_index() -> tuple[np.ndarray, E5Encoder]:
        settings, load_encoder = prepare_encoder(model, device, batch_size, max_tokens)
        embeddings = load_or_build_embeddings(
            corpus, settings, lambda texts: load_encoder().encode_passages(texts)
        )
        return embeddings.vectors, load_encoder()

    def search(
        query: str, top_k: int = 5, source: str | None = None
    ) -> list[SearchResult]:
        if top_k < 1:
            raise ValueError("top_k должен быть положительным целым числом")
        if not corpus or not tokenize(query):
            return []
        if source is not None and not any(
            source in (chunk["source_type"], chunk["source_id"]) for chunk in corpus
        ):
            return []
        vectors, encoder = load_index()
        query_vectors, _ = encoder.encode_queries([query])
        return rank_vectors(corpus, vectors, query_vectors[0], top_k, source)

    return search

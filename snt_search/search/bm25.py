import re
import unicodedata
from collections import Counter
from collections.abc import Iterable
from math import log1p

from snt_search.chunks import Chunk


TOKEN = re.compile(r"[^\W_]+")
K1 = 1.2
B = 0.75


class SearchResult(Chunk):
    score: float


def tokenize(text: str) -> list[str]:
    normalized = unicodedata.normalize("NFC", text).casefold().replace("ё", "е")
    return TOKEN.findall(normalized)


def search(
    corpus: Iterable[Chunk], query: str, top_k: int = 5, source: str | None = None
) -> list[SearchResult]:
    """Rank matching chunks, optionally filtering by source type or source ID."""
    if top_k < 1:
        raise ValueError("top_k должен быть положительным целым числом")

    query_terms = sorted(set(tokenize(query)))
    if not query_terms:
        return []

    documents = [(chunk, Counter(tokenize(chunk["text"]))) for chunk in corpus]
    document_count = len(documents)
    document_frequency = {
        term: sum(term in frequencies for _, frequencies in documents)
        for term in query_terms
    }
    idf = {
        term: log1p((document_count - frequency + 0.5) / (frequency + 0.5))
        for term, frequency in document_frequency.items()
        if frequency
    }
    if not idf:
        return []

    total_length = sum(sum(frequencies.values()) for _, frequencies in documents)
    average_length = total_length / document_count
    results: list[SearchResult] = []
    for chunk, frequencies in documents:
        if source is not None and source not in (chunk["source_type"], chunk["source_id"]):
            continue

        length = sum(frequencies.values())
        length_norm = K1 * (1 - B + B * length / average_length)
        score = 0.0
        for term, weight in idf.items():
            frequency = frequencies[term]
            score += weight * frequency * (K1 + 1) / (frequency + length_norm)
        if score > 0:
            result: SearchResult = {**chunk, "score": score}
            results.append(result)

    results.sort(key=lambda result: (-result["score"], result["chunk_id"]))
    return results[:top_k]

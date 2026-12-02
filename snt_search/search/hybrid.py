from collections.abc import Iterable

from snt_search.search import Search, SearchResult


RRF_K = 60
CANDIDATE_DEPTH = 20


def reciprocal_rank_fusion(
    rankings: Iterable[Iterable[SearchResult]], top_k: int = 5, *, k: int = RRF_K
) -> list[SearchResult]:
    if top_k < 1 or k < 0:
        raise ValueError("Для RRF нужны top_k >= 1 и k >= 0.")

    combined: dict[str, SearchResult] = {}
    for ranking in rankings:
        seen: set[str] = set()
        for rank, hit in enumerate(ranking, start=1):
            chunk_id = hit["chunk_id"]
            if chunk_id in seen:
                continue
            seen.add(chunk_id)
            if chunk_id not in combined:
                combined[chunk_id] = {**hit, "score": 0.0}
            combined[chunk_id]["score"] += 1 / (k + rank)

    return sorted(
        combined.values(), key=lambda hit: (-hit["score"], hit["chunk_id"])
    )[:top_k]


def make_hybrid_search(bm25: Search, dense: Search) -> Search:
    def search(query: str, top_k: int = 5, source: str | None = None) -> list[SearchResult]:
        if top_k < 1:
            raise ValueError("top_k должен быть положительным целым числом")

        rankings = (
            bm25(query, top_k=CANDIDATE_DEPTH, source=source),
            dense(query, top_k=CANDIDATE_DEPTH, source=source),
        )
        return reciprocal_rank_fusion(rankings, top_k=top_k)

    return search

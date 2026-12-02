"""Ranking functions for prepared corpus chunks."""

from typing import Protocol

from snt_search.chunks import Chunk


class SearchResult(Chunk):
    score: float


class Search(Protocol):
    def __call__(
        self, query: str, top_k: int = 5, source: str | None = None
    ) -> list[SearchResult]: ...

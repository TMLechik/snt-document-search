import unicodedata
from collections.abc import Callable, Iterable, Sequence
from statistics import fmean
from typing import TypedDict

from snt_search.chunks import Chunk

from .labels import Evidence, Question


class RetrievalMetrics(TypedDict):
    recall_at_4: float | None
    recall_at_5: float | None
    answerable: int
    unanswerable: int


def _normalize_anchor(text: str) -> str:
    return " ".join(unicodedata.normalize("NFC", text).casefold().split())


def _matches_coordinates(evidence: Evidence, chunk: Chunk) -> bool:
    expected = evidence["coordinates"]
    actual = chunk["coordinates"]
    if evidence["source_type"] == "pdf":
        clause = expected.get("clause")
        return actual.get("page_number") == expected["page_number"] and (
            clause is None or actual.get("clause") == clause
        )

    segment = expected.get("segment_id")
    if segment is not None and actual.get("segment_id", actual.get("segment")) != segment:
        return False
    start = expected.get("line_start")
    if start is None:
        return True
    end = expected.get("line_end")
    actual_start = actual.get("line_start")
    actual_end = actual.get("line_end")
    return (
        isinstance(start, int)
        and isinstance(end, int)
        and isinstance(actual_start, int)
        and isinstance(actual_end, int)
        and actual_start <= start <= end <= actual_end
    )


def _covers(evidence: Evidence, chunk: Chunk) -> bool:
    if (
        evidence["source_id"] != chunk["source_id"]
        or evidence["source_type"] != chunk["source_type"]
        or not _matches_coordinates(evidence, chunk)
    ):
        return False
    anchor = evidence.get("anchor")
    return anchor is None or _normalize_anchor(anchor) in _normalize_anchor(chunk["text"])


def evidence_ranks(
    evidence: Iterable[Evidence], retrieved: Sequence[Chunk]
) -> list[tuple[Evidence, int | None]]:
    # Distinct anchors can mark separate witnesses at the same page and clause.
    unique_locators = {
        (
            locator["source_id"],
            locator["source_type"],
            tuple(sorted((k, v) for k, v in locator["coordinates"].items() if v is not None)),
            _normalize_anchor(locator.get("anchor") or ""),
        ): locator
        for locator in evidence
    }
    return [
        (locator, next((i for i, hit in enumerate(retrieved, 1) if _covers(locator, hit)), None))
        for locator in unique_locators.values()
    ]


def evaluate_retrieval(
    questions: Iterable[Question], retrieve: Callable[[str], Sequence[Chunk]]
) -> RetrievalMetrics:
    recalls: dict[int, list[float]] = {4: [], 5: []}
    unanswerable = 0
    for question in questions:
        evidence = question["evidence"]
        if not evidence:
            unanswerable += 1
            continue

        ranked = evidence_ranks(evidence, retrieve(question["question"])[:5])
        for cutoff, scores in recalls.items():
            scores.append(sum(rank is not None and rank <= cutoff for _, rank in ranked) / len(ranked))

    return {
        "recall_at_4": fmean(recalls[4]) if recalls[4] else None,
        "recall_at_5": fmean(recalls[5]) if recalls[5] else None,
        "answerable": len(recalls[5]),
        "unanswerable": unanswerable,
    }

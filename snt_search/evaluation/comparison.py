from collections.abc import Sequence
from pathlib import Path
from statistics import median
from typing import TypedDict, cast

from snt_search.chunks import Chunk
from snt_search.rag.comparison import SOURCES, TRANSCRIPT_KINDS, VERDICTS, Comparison, TranscriptKind, Verdict

from .labels import Evidence, Question, load_questions
from .retrieval import evidence_ranks


class ComparisonCase(Question):
    expected_status: Verdict
    expected_transcript_kind: TranscriptKind | None


def load_comparison_cases(path: Path) -> list[ComparisonCase]:
    cases = []
    for row in load_questions(path):
        status = row.get("expected_status")
        kind = row.get("expected_transcript_kind")
        sources = {e["source_type"] for e in row["evidence"]}
        if (
            status not in VERDICTS
            or "expected_transcript_kind" not in row
            or (kind not in TRANSCRIPT_KINDS if "transcript" in sources else kind is not None)
            or (status != "insufficient_evidence" and sources != set(SOURCES))
        ):
            raise ValueError(f"{path}: неверная разметка сверки для {row['question_id']}")
        cases.append(cast(ComparisonCase, row))
    return cases


def _coverage(evidence: list[Evidence], chunks: Sequence[Chunk]) -> dict:
    ranks = evidence_ranks(evidence, chunks)
    found = sum(rank is not None for _, rank in ranks)
    return {
        "found": found,
        "required": len(ranks),
        "all_found": found == len(ranks) if ranks else None,
        "locators": [{**evidence, "rank": rank} for evidence, rank in ranks],
    }


def check_comparison(case: ComparisonCase, retrieved: Sequence[Chunk], result: Comparison) -> dict:
    citations = [citation for entries in result["evidence"].values() for citation in entries]
    return {
        "retrieval": _coverage(case["evidence"], retrieved),
        "citations": _coverage(case["evidence"], citations),
        "status_matches": result["status"] == case["expected_status"],
        "transcript_kind_matches": result["transcript_kind"] == case["expected_transcript_kind"],
    }


def summarize_comparisons(rows: list[dict], review: list[dict] | None = None) -> dict:
    grades = {}
    if review is not None:
        for item in review:
            key = (item["question_id"], item["mode"])
            if key in grades or item.get("rating") not in ("pass", "fail"):
                raise ValueError(f"Нужна одна ручная оценка pass/fail для {key}.")
            grades[key] = item["rating"] == "pass"
        if set(grades) != {(row["question_id"], row["mode"]) for row in rows}:
            raise ValueError("ID вопросов и режимы в ручной оценке должны совпадать с прогоном.")

    summary = {}
    for mode in ("fixed", "agent"):
        cases = [row for row in rows if row["mode"] == mode]
        if not cases:
            raise ValueError(f"В прогоне нет результатов для режима {mode}.")
        pair_counts = {}
        for field in ("retrieval", "citations"):
            coverage = [row["checks"][field]["all_found"] for row in cases]
            count = sum(value is True for value in coverage)
            total = sum(value is not None for value in coverage)
            pair_counts[field] = {"cases": count, "total": total, "fraction": count / total if total else None}
        stats = {
            "questions": len(cases),
            "all_evidence_found": pair_counts["retrieval"],
            "all_evidence_cited": pair_counts["citations"],
            "status_matches": sum(row["checks"]["status_matches"] for row in cases),
            "transcript_kind_matches": sum(row["checks"]["transcript_kind_matches"] for row in cases),
            "model_errors": sum(row["result"]["status"] == "model_error" for row in cases),
            "median_seconds": median(row["elapsed_seconds"] for row in cases),
        }
        if mode == "agent":
            stats["tool_attempts"] = sum(row["tool_attempts"] for row in cases)
            stats["tool_searches"] = sum(row["tool_searches"] for row in cases)
            stats["limit_cases"] = [row["question_id"] for row in cases if row["tool_limit_reached"]]
        if review is not None:
            refusals = [row for row in cases if row["expected_status"] == "insufficient_evidence"]
            passed = [
                row for row in cases if grades[row["question_id"], mode]
                and row["checks"]["status_matches"] and row["checks"]["transcript_kind_matches"]
            ]
            valid_refusals = sum(row["expected_status"] == "insufficient_evidence" for row in passed)
            stats["correct_conclusions"] = {
                "cases": len(passed), "total": len(cases), "fraction": len(passed) / len(cases),
            }
            stats["justified_refusals"] = {
                "cases": valid_refusals, "total": len(refusals),
                "fraction": valid_refusals / len(refusals) if refusals else None,
            }
        summary[mode] = stats
    return summary

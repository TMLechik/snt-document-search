from typing import Literal, TypedDict

from snt_search.rag.answer import Generate, check_answer
from snt_search.search import Search

from .labels import Question
from .retrieval import evidence_ranks


ReviewStatus = Literal["pending", "pass", "fail", "not_applicable"]


class ManualReview(TypedDict):
    question_id: str
    factual_correctness: ReviewStatus
    citation_support: ReviewStatus
    refusal_justification: ReviewStatus
    notes: str


def evaluate_answer(
    case: Question, search: Search, generate: Generate, context_chunks: int
) -> dict:
    question = case["question"]
    result = check_answer(
        question, search(question, top_k=context_chunks), generate, context_chunks=context_chunks
    )
    ranked = evidence_ranks(case["evidence"], result.context)
    return {
        "question_id": case["question_id"],
        "question": question,
        "reference_answer": case["answer"],
        "retrieval": {
            "covered": sum(rank is not None for _, rank in ranked),
            "required": len(ranked),
            "evidence": [{**evidence, "rank": rank} for evidence, rank in ranked],
        },
        "context": [{**hit, "id": number} for number, hit in enumerate(result.context, 1)],
        "citation_ids_check": result.citation_check,
        "answer": result.answer,
    }


def review_template(question_id: str) -> ManualReview:
    return ManualReview(
        question_id=question_id,
        factual_correctness="pending",
        citation_support="pending",
        refusal_justification="pending",
        notes="",
    )

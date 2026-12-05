import unittest
from unittest.mock import Mock, call

from langchain_core.messages import AIMessage

from scripts.evaluate_comparison import FIXED_PER_SOURCE, run_mode
from snt_search.evaluation.comparison import check_comparison, summarize_comparisons

from tests.test_comparison import PDF, TRANSCRIPT, model_output
from tests.test_comparison_agent import tool_call


def locator(chunk):
    return {
        "source_id": chunk["source_id"], "source_type": chunk["source_type"],
        "coordinates": chunk["coordinates"], "anchor": chunk["text"],
    }


class ComparisonEvaluationTests(unittest.TestCase):
    def test_counts_full_and_partial_pairs_independently_of_manual_grades(self):
        complete = {
            "question_id": "full", "question": "Кто утвердил кандидатуру?",
            "answer": "Кандидатуру утвердило общее собрание.",
            "expected_status": "matches", "expected_transcript_kind": "decision",
            "evidence": [locator(PDF), locator(TRANSCRIPT), locator(TRANSCRIPT)],
        }
        partial = {
            "question_id": "partial", "question": "В уставе есть прямое правило?",
            "answer": "Есть свидетельство о решении собрания, для сверки нужно правило устава.",
            "expected_status": "insufficient_evidence", "expected_transcript_kind": "decision",
            "evidence": [locator(TRANSCRIPT)],
        }
        fixed_search = Mock(side_effect=[[PDF], [TRANSCRIPT]])
        full_fixed = run_mode("fixed", complete["question"], fixed_search, Mock(side_effect=[
            model_output("insufficient_evidence", [1], [], None),
            model_output("matches", [1], [2], "decision"),
        ]), Mock(), {})
        self.assertEqual(fixed_search.call_args_list, [
            call(complete["question"], FIXED_PER_SOURCE, "pdf"),
            call(complete["question"], FIXED_PER_SOURCE, "transcript"),
        ])
        self.assertEqual(full_fixed["generation_context_sizes"], [1, 2])
        partial_fixed = run_mode(
            "fixed", partial["question"], Mock(side_effect=[[], [TRANSCRIPT]]),
            Mock(return_value=model_output("insufficient_evidence", [], [1], "decision")), Mock(), {},
        )
        full_agent = run_mode(
            "agent", complete["question"], Mock(return_value=[PDF]),
            Mock(return_value=model_output("insufficient_evidence", [1], [], None)),
            Mock(side_effect=[
                AIMessage(content="", tool_calls=[tool_call(1, "pdf")]),
                AIMessage(content="Готово."),
            ]), {},
        )
        partial_agent = run_mode(
            "agent", partial["question"], Mock(return_value=[TRANSCRIPT]),
            Mock(return_value=model_output("insufficient_evidence", [], [1], "decision")),
            Mock(side_effect=[
                AIMessage(content="", tool_calls=[tool_call(1, "transcript")]),
                AIMessage(content="Готово."),
            ]), {},
        )

        rows = []
        runs = ((complete, full_fixed), (partial, partial_fixed), (complete, full_agent), (partial, partial_agent))
        for case, row in runs:
            row.update(
                question_id=case["question_id"], expected_status=case["expected_status"],
                checks=check_comparison(case, row["retrieved"], row["result"]),
            )
            rows.append(row)
        self.assertEqual(full_fixed["checks"]["retrieval"]["required"], 2)
        self.assertEqual(full_agent["checks"]["retrieval"]["found"], 1)
        self.assertTrue(partial_agent["checks"]["retrieval"]["all_found"])

        review = [{"question_id": row["question_id"], "mode": row["mode"], "rating": (
            "pass" if row["mode"] == "fixed" else "fail"
        )} for row in rows]
        summary = summarize_comparisons(rows, review)
        self.assertEqual(summary["fixed"]["all_evidence_found"]["fraction"], 1)
        self.assertEqual(summary["fixed"]["correct_conclusions"]["fraction"], 1)
        self.assertEqual(summary["fixed"]["justified_refusals"]["cases"], 1)
        self.assertEqual(summary["agent"]["all_evidence_found"]["fraction"], 0.5)
        self.assertEqual(summary["agent"]["status_matches"], 1)
        self.assertEqual(summary["agent"]["justified_refusals"]["cases"], 0)
        self.assertEqual(summary["agent"]["tool_attempts"], 2)

import json
import unittest
from pathlib import Path
from unittest.mock import Mock, call

from snt_search.rag.comparison import compare_documents


PDF = {
    "chunk_id": "pdf-chunk",
    "source_id": "charter",
    "source_type": "pdf",
    "text": "Кандидатуру утверждает общее собрание.",
    "coordinates": {"page_number": 2, "clause": "3.1"},
    "score": 1.0,
}
TRANSCRIPT = {
    "chunk_id": "transcript-chunk",
    "source_id": "meeting",
    "source_type": "transcript",
    "text": "На собрании решили утвердить кандидатуру.",
    "coordinates": {"line_start": 3, "line_end": 4},
    "score": 1.0,
}


def model_output(status, pdf_ids, transcript_ids, kind, *, rule_present=None):
    return json.dumps({
        "status": status, "explanation": "Эталонное объяснение для теста.",
        "pdf_ids": pdf_ids, "transcript_ids": transcript_ids, "transcript_kind": kind,
        "pdf_rule_present": bool(pdf_ids) if rule_present is None else rule_present,
    })


class ComparisonTests(unittest.TestCase):
    def test_complete_pairs_keep_coordinates_and_source_text(self):
        question = "Кто утвердил кандидатуру?"
        for verdict in ("matches", "differs"):
            with self.subTest(verdict=verdict):
                search = Mock(side_effect=[[PDF], [TRANSCRIPT]])
                generate = Mock(side_effect=[
                    model_output("insufficient_evidence", [1], [], None),
                    model_output(verdict, [1], [2], "decision"),
                ])
                result = compare_documents(
                    question, search, generate,
                    source_paths={"charter": Path("charter.pdf"), "meeting": Path("meeting.txt")},
                )
                self.assertEqual(search.call_args_list, [call(question, 3, "pdf"), call(question, 3, "transcript")])
                self.assertEqual(result["status"], verdict)
                self.assertEqual(result["transcript_kind"], "decision")
                for source, chunk, link in (
                    ("pdf", PDF, "charter.pdf#page=2"),
                    ("transcript", TRANSCRIPT, "meeting.txt#L3-L4"),
                ):
                    evidence, = result["evidence"][source]
                    self.assertEqual(evidence["text"], chunk["text"])
                    self.assertEqual(evidence["coordinates"], chunk["coordinates"])
                    self.assertEqual(evidence["original"], link)
                self.assertEqual(generate.call_count, 2)

    def test_missing_side_overrides_verdict_and_keeps_discussion(self):
        discussion = {**TRANSCRIPT, "text": "На собрании предложили обсудить кандидатуру."}
        search = Mock(side_effect=[[], [discussion]])
        result = compare_documents(
            "Кандидатуру утвердили?", search,
            Mock(return_value=model_output("matches", [], [1], "discussion")),
        )
        self.assertEqual(result["status"], "insufficient_evidence")
        self.assertIn("не хватает свидетельств из устава", result["explanation"])
        self.assertEqual(result["transcript_kind"], "discussion")
        self.assertEqual(result["evidence"]["pdf"], [])
        self.assertEqual(result["evidence"]["transcript"][0]["text"], discussion["text"])

    def test_missing_transcript_keeps_verified_charter_rule(self):
        generate = Mock(return_value=model_output("insufficient_evidence", [1], [], None))
        result = compare_documents(
            "Кандидатуру утвердили?", Mock(side_effect=[[PDF], []]), generate,
        )
        self.assertEqual(result["status"], "insufficient_evidence")
        self.assertIn("не хватает свидетельств из расшифровки", result["explanation"])
        self.assertEqual(result["evidence"]["pdf"][0]["text"], PDF["text"])
        self.assertEqual(result["evidence"]["transcript"], [])
        generate.assert_called_once()

    def test_rejects_nonexistent_or_wrong_source_id(self):
        for ids in ([99], [2], [True]):
            with self.subTest(ids=ids):
                result = compare_documents(
                    "Кто утвердил кандидатуру?",
                    Mock(side_effect=[[PDF], [TRANSCRIPT]]),
                    Mock(side_effect=[
                        model_output("insufficient_evidence", [1], [], None),
                        model_output("matches", ids, [2], "decision"),
                    ]),
                )
                self.assertEqual(result["status"], "model_error")
                self.assertEqual(result["evidence"], {"pdf": [], "transcript": []})

    def test_generic_pdf_reference_does_not_count_as_a_specific_rule(self):
        discussion = {**TRANSCRIPT, "text": "На собрании предложили обсудить карточную систему."}
        generate = Mock(side_effect=[
            model_output("insufficient_evidence", [1], [], None, rule_present=False),
            model_output("differs", [], [1], "discussion"),
        ])
        result = compare_documents(
            "По уставу предусмотрена карточная система?",
            Mock(side_effect=[[PDF], [discussion]]), generate,
        )
        self.assertEqual(result["status"], "insufficient_evidence")
        self.assertEqual(result["evidence"]["pdf"], [])
        self.assertEqual(result["evidence"]["transcript"][0]["text"], discussion["text"])
        payload = json.loads(generate.call_args.args[1])
        self.assertEqual([item["source_type"] for item in payload["evidence"]], ["transcript"])

    def test_source_query_and_original_transcript_order(self):
        earlier = {**TRANSCRIPT, "chunk_id": "proposal", "coordinates": {"line_start": 2, "line_end": 2}}
        search = Mock(side_effect=[[PDF], [TRANSCRIPT, earlier]])
        generate = Mock(side_effect=[
            model_output("insufficient_evidence", [1], [], None),
            model_output("matches", [1], [2, 3], "decision"),
        ])
        result = compare_documents(
            "Кандидатуру утвердили?", search, generate, per_source=2,
            source_queries={"pdf": "Порядок утверждения"},
        )
        self.assertEqual(search.call_args_list, [
            call("Порядок утверждения", 2, "pdf"), call("Кандидатуру утвердили?", 2, "transcript"),
        ])
        self.assertEqual(
            [entry["chunk_id"] for entry in result["evidence"]["transcript"]],
            ["proposal", "transcript-chunk"],
        )

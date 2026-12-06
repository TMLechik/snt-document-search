import json
import unittest
from pathlib import Path
from unittest.mock import Mock, call

from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.messages import AIMessage, ToolMessage

from snt_search.rag.comparison import validate_comparison_response
from snt_search.rag.comparison_agent import MAX_TOOL_CALLS, TOOL_NAME, compare_with_agent

from tests.test_comparison import PDF, TRANSCRIPT, model_output


QUESTION = "Кто утвердил кандидатуру?"


def tool_call(number, source, *, query="кандидатура", top_k=1, name=TOOL_NAME):
    return {
        "id": str(number), "name": name,
        "args": {"query": query, "source": source, "top_k": top_k},
    }


class ComparisonAgentTests(unittest.TestCase):
    def test_graph_callback_observes_executed_search_tool(self):
        searches = []

        class CaptureTools(BaseCallbackHandler):
            def on_tool_start(self, serialized, input_str, **kwargs):
                searches.append((serialized["name"], kwargs["inputs"]))

        search = Mock(side_effect=[[PDF], [TRANSCRIPT]])
        plan = Mock(side_effect=[
            AIMessage(content="", tool_calls=[tool_call(1, "pdf"), tool_call(2, "transcript")]),
            AIMessage(content="Готово."),
        ])
        result = compare_with_agent(
            QUESTION, search, plan, Mock(return_value=model_output("matches", [1], [2], "decision")),
            config={"callbacks": [CaptureTools()]},
        )

        self.assertEqual(result["status"], "matches")
        self.assertEqual(searches, [
            (TOOL_NAME, {"query": "кандидатура", "source": "pdf", "top_k": 1}),
            (TOOL_NAME, {"query": "кандидатура", "source": "transcript", "top_k": 1}),
        ])
        self.assertEqual(search.call_count, 2)

    def test_explicit_clause_filters_before_ranking_its_fragments(self):
        question = "Подп. № 7.4.2 устава. Кто утверждает кандидатуру?"
        direct = {
            **PDF, "text": "Общее собрание утверждает кандидатуру.",
            "coordinates": {"page_number": 2, "clause": "7.4.2"},
        }
        unrelated = [
            {**direct, "chunk_id": f"other-{index}", "text": "Срок полномочий составляет два года."}
            for index in range(3)
        ]
        neighbor = {**direct, "chunk_id": "neighbor", "coordinates": {"page_number": 2, "clause": "7.4.21"}}
        search = Mock(return_value=[TRANSCRIPT])
        plan = Mock(return_value=AIMessage(content="Готово."))
        trace = []
        result = compare_with_agent(
            question, search, plan, Mock(return_value=model_output("matches", [1], [4], "decision")),
            corpus=[neighbor, *unrelated, direct], on_tool_call=trace.append,
        )
        search.assert_called_once_with(question, 3, "transcript")
        self.assertEqual(len(trace), 2)
        self.assertEqual(trace[0]["chunk_ids"], [PDF["chunk_id"], "other-0", "other-1"])
        self.assertEqual(trace[1]["chunk_ids"], [TRANSCRIPT["chunk_id"]])
        self.assertEqual(result["status"], "matches")
        self.assertEqual(result["evidence"]["pdf"][0]["coordinates"]["clause"], "7.4.2")

    def test_missing_clause_keeps_relevant_transcript(self):
        question = "Обсудили ли на собрании правило из пункта 11.6 устава?"
        search = Mock(return_value=[TRANSCRIPT])
        result = compare_with_agent(
            question, search, Mock(return_value=AIMessage(content="Готово.")),
            Mock(return_value=model_output("matches", [], [1], "decision")), corpus=[PDF],
        )
        search.assert_called_once_with(question, 3, "transcript")
        self.assertEqual(result["status"], "insufficient_evidence")
        self.assertIn("11.6", result["explanation"])
        self.assertEqual(result["evidence"]["pdf"], [])
        self.assertEqual(result["evidence"]["transcript"][0]["chunk_id"], TRANSCRIPT["chunk_id"])

    def test_adjacent_clause_cannot_support_a_conclusive_verdict(self):
        for verdict in ("differs", "matches"):
            with self.subTest(verdict=verdict):
                result = validate_comparison_response(
                    model_output(verdict, [1], [2], "decision"),
                    {1: PDF, 2: TRANSCRIPT}, {}, required_clauses=("3.2",),
                )
                self.assertEqual(result["status"], "insufficient_evidence")
                self.assertIn("3.2", result["explanation"])
                self.assertEqual(result["evidence"]["pdf"], [])
                self.assertEqual(result["evidence"]["transcript"][0]["chunk_id"], TRANSCRIPT["chunk_id"])

    def test_batch_uses_model_queries_and_preserves_citations(self):
        search = Mock(side_effect=[[PDF], [TRANSCRIPT]])
        plan = Mock(side_effect=[
            AIMessage(content="", tool_calls=[
                tool_call(1, "pdf", query="порядок избрания"),
                tool_call(2, "transcript", query="кандидатуру утвердили", top_k=2),
            ]),
            AIMessage(content="Достаточно сведений."),
        ])
        generate = Mock(return_value=model_output("matches", [1], [2], "decision"))
        trace = []
        result = compare_with_agent(
            QUESTION, search, plan, generate, on_tool_call=trace.append,
            source_paths={"charter": Path("charter.pdf"), "meeting": Path("meeting.txt")},
        )

        self.assertEqual(search.call_args_list, [
            call("порядок избрания", 1, "pdf"), call("кандидатуру утвердили", 2, "transcript"),
        ])
        messages = plan.call_args.args[0]
        self.assertTrue(all(isinstance(message, ToolMessage) for message in messages[-2:]))
        self.assertEqual([message.tool_call_id for message in messages[-2:]], ["1", "2"])
        self.assertEqual([attempt["name"] for attempt in trace], [TOOL_NAME, TOOL_NAME])
        self.assertEqual(result["status"], "matches")
        for source, chunk, link in (
            ("pdf", PDF, "charter.pdf#page=2"),
            ("transcript", TRANSCRIPT, "meeting.txt#L3-L4"),
        ):
            citation, = result["evidence"][source]
            self.assertEqual(citation["chunk_id"], chunk["chunk_id"])
            self.assertEqual(citation["coordinates"], chunk["coordinates"])
            self.assertEqual(citation["original"], link)

    def test_invalid_args_use_budget_and_only_allowed_calls_reach_search(self):
        search = Mock(return_value=[])
        plan = Mock(side_effect=[
            AIMessage(content="", tool_calls=[tool_call(1, "audio")]),
            AIMessage(content="", tool_calls=[
                tool_call(2, "pdf", top_k=99),
                tool_call(3, "pdf", name="other_tool"),
                tool_call(4, "transcript"),
                tool_call(5, "pdf"),
            ]),
        ])
        generate = Mock()
        trace = []
        result = compare_with_agent(QUESTION, search, plan, generate, on_tool_call=trace.append)
        self.assertEqual(plan.call_count, 2)
        self.assertEqual(len([attempt for attempt in trace if attempt["status"] != "limit_exceeded"]), MAX_TOOL_CALLS)
        self.assertEqual([attempt["status"] for attempt in trace], [
            "invalid_arguments", "invalid_arguments", "invalid_arguments", "searched", "limit_exceeded",
        ])
        self.assertIn("error", json.loads(plan.call_args.args[0][-1].content))
        search.assert_called_once_with("кандидатура", 1, "transcript")
        generate.assert_not_called()
        self.assertEqual(result["status"], "insufficient_evidence")

    def test_limit_applies_to_one_message_and_deduplicates_evidence(self):
        search = Mock(return_value=[PDF])
        plan = Mock(return_value=AIMessage(
            content="", tool_calls=[tool_call(i, "pdf") for i in range(1, MAX_TOOL_CALLS + 2)],
        ))
        generate = Mock(return_value=model_output("matches", [1], [], None))
        result = compare_with_agent(QUESTION, search, plan, generate)
        self.assertEqual(search.call_count, MAX_TOOL_CALLS)
        plan.assert_called_once()
        generate.assert_called_once()
        self.assertEqual(len(json.loads(generate.call_args.args[1])["evidence"]), 1)
        self.assertEqual(result["status"], "insufficient_evidence")
        self.assertEqual(result["evidence"]["pdf"][0]["chunk_id"], PDF["chunk_id"])

    def test_rejects_nonexistent_and_wrong_source_citations(self):
        for ids in ([99], [2]):
            with self.subTest(ids=ids):
                result = compare_with_agent(
                    QUESTION, Mock(side_effect=[[PDF], [TRANSCRIPT]]),
                    Mock(side_effect=[
                        AIMessage(content="", tool_calls=[tool_call(1, "pdf"), tool_call(2, "transcript")]),
                        AIMessage(content="Готово."),
                    ]),
                    Mock(return_value=model_output("matches", ids, [2], "decision")),
                )
                self.assertEqual(result["status"], "model_error")
                self.assertEqual(result["evidence"], {"pdf": [], "transcript": []})

    def test_truncated_first_model_reply_is_a_model_error(self):
        search, generate = Mock(), Mock()
        plan = Mock(return_value=AIMessage(
            content="Сейчас сформулирую запрос", response_metadata={"done_reason": "length"},
        ))
        result = compare_with_agent(QUESTION, search, plan, generate)
        self.assertEqual(result["status"], "model_error")
        search.assert_not_called()
        generate.assert_not_called()

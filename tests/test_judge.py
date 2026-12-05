import json
import unittest
from unittest.mock import Mock

from snt_search.evaluation.judge import AXES, JudgeCase, agreement_by_axis, judge_case


def model_output(axes, statuses):
    return json.dumps({
        axis: {"status": status, "reason": "Проверка на заглушке."}
        for axis, status in zip(axes, statuses, strict=True)
    })


def example(status="answered", citations=None):
    return JudgeCase(
        case_id="case-01", question="Какую сумму назвали?", response={"status": status, "text": "Сто рублей."},
        citations=citations or [], reference={"answer": "100 рублей", "evidence": [{"text": "Назвали 100 рублей."}]},
        citation_ids_check="valid" if citations else "not_applicable", generator_model="qwen3:4b",
    )


class JudgeTests(unittest.TestCase):
    def test_parses_separate_axes_and_sends_only_cited_and_reference_evidence(self):
        case = example(citations=[{"text": "Назвали сто."}])
        generate = Mock(return_value=model_output(AXES[:2], ("pass", "fail")))
        result = judge_case(case, generate)
        self.assertEqual(result["status"], "judged")
        self.assertEqual([result["axes"][axis]["status"] for axis in AXES], ["pass", "fail", "not_applicable"])
        payload = json.loads(generate.call_args.args[1])
        self.assertEqual(payload["citations"], case.citations)
        self.assertEqual(payload["reference"], case.reference)
        self.assertNotIn("citation_ids_check", payload)

    def test_refusal_axes_include_citation_support_only_for_partial_evidence(self):
        cases = (
            (example("insufficient_evidence"), ("not_applicable", "not_applicable", "pass")),
            (example("insufficient_evidence", [{"text": "Часть свидетельства."}]),
             ("not_applicable", "pass", "pass")),
        )
        for case, statuses in cases:
            with self.subTest(statuses=statuses):
                applies = case.applicable_axes()
                raw = model_output(applies, tuple(status for status in statuses if status != "not_applicable"))
                result = judge_case(case, Mock(return_value=raw))
                self.assertEqual(result["status"], "judged")
                self.assertEqual([result["axes"][axis]["status"] for axis in AXES], list(statuses))

    def test_bad_format_counts_as_ungraded_on_applicable_axes(self):
        for raw in (
            "не JSON", "{}", model_output(AXES, ("pass", "pass", "pass")),
            model_output(AXES[:2], ("not_applicable", "fail")),
        ):
            with self.subTest(raw=raw):
                result = judge_case(example(), Mock(return_value=raw))
                self.assertEqual(result["status"], "format_error")
                manual = {"case-01": dict(zip(AXES, ("pass", "fail", "not_applicable"), strict=True))}
                summary = agreement_by_axis([{"case_id": "case-01", "judge": result}], manual)
                self.assertEqual(summary["citation_support"]["applicable"], 1)
                self.assertEqual(summary["citation_support"]["evaluated"], 0)
                self.assertEqual(summary["citation_support"]["agreement"], 0)
                self.assertEqual(summary["refusal_justification"]["applicable"], 0)

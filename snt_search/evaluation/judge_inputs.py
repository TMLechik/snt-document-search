import json
from pathlib import Path

from snt_search.chunks import Chunk
from snt_search.rag.comparison import SOURCES, VERDICTS

from .judge import AXES, RATINGS, JudgeCase
from .labels import Evidence
from .retrieval import evidence_ranks


def read_json(path: Path) -> object:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def _reference_fragments(locators: list[Evidence], corpus: list[Chunk]) -> list[dict]:
    fragments = []
    for locator, rank in evidence_ranks(locators, corpus):
        if rank is None:
            raise ValueError(f"Эталон отсутствует в корпусе. Координаты: {locator['coordinates']}")
        fragments.append({
            "source_type": locator["source_type"], "coordinates": locator["coordinates"],
            "anchor": locator.get("anchor"), "text": corpus[rank - 1]["text"],
        })
    return fragments


def _rag_citations(row: dict) -> list[dict]:
    context = {hit["id"]: hit for hit in row["context"]}
    citations = []
    for citation in row["answer"]["citations"]:
        hit = context.get(citation["id"])
        if hit is None or any(
            hit[field] != citation[field] for field in ("chunk_id", "source_id", "source_type", "coordinates")
        ):
            raise ValueError(f"{row['question_id']}: сохранённая цитата не совпадает с контекстом.")
        citations.append({**citation, "text": hit["text"]})
    return citations


def load_judge_cases(path: Path, corpus: list[Chunk]) -> list[JudgeCase]:
    report = read_json(path)
    if not isinstance(report, dict):
        raise ValueError(f"{path}: ожидался JSON с результатами прогона.")
    is_comparison = "rows" in report
    rows = report.get("rows" if is_comparison else "results")
    if not isinstance(rows, list) or not rows:
        raise ValueError(f"{path}: нужны результаты evaluate_answers или evaluate_comparison.")

    model = report.get("generation", {}).get("model")
    if is_comparison and model is None and (settings := path.with_name("settings.json")).is_file():
        model = read_json(settings)["ollama"]["model"]

    cases = []
    for row in rows:
        case_id = row["question_id"]
        question, gold = row["question"], row["reference_answer"]
        if is_comparison:
            case_id += f":{row['mode']}"
            verdict = row["result"]
            status, text = verdict["status"], verdict["explanation"]
            locators = row["checks"]["retrieval"]["locators"]
            citations = [item for source in SOURCES for item in verdict["evidence"][source]]
            response = {"status": status, "text": text, "transcript_kind": verdict["transcript_kind"]}
            reference = {
                "status": row["expected_status"], "transcript_kind": row["expected_transcript_kind"], "answer": gold,
            }
            valid_statuses = (*VERDICTS, "model_error")
        else:
            answer = row["answer"]
            status, text = answer["status"], answer["text"]
            locators = row["retrieval"]["evidence"]
            citations = _rag_citations(row)
            response = {"status": status, "text": text}
            reference = {"status": "answered" if gold is not None else "insufficient_evidence", "answer": gold}
            valid_statuses = ("answered", "insufficient_evidence", "model_error")

        citation_check = row.get("citation_ids_check", "not_checked")
        if (
            status not in valid_statuses or citation_check not in ("valid", "invalid", "not_applicable", "not_checked")
            or any(not isinstance(value, str) or not value.strip() for value in (case_id, question, text))
        ):
            raise ValueError(f"{path}: неверная запись {case_id}.")
        reference["evidence"] = _reference_fragments(locators, corpus)
        cases.append(JudgeCase(
            case_id=case_id, question=question, response=response, citations=citations, reference=reference,
            citation_ids_check=citation_check, generator_model=row.get("generator_model", model),
        ))
    return cases


def load_manual_review(path: Path, cases: list[JudgeCase]) -> dict[str, dict[str, str]]:
    review = read_json(path)
    if not isinstance(review, list):
        raise ValueError(f"{path}: ожидался список ручных оценок.")
    by_id = {}
    for item in review:
        case_id = item.get("case_id", item.get("question_id"))
        if case_id in by_id:
            raise ValueError(f"{path}: повторная оценка для {case_id}.")
        by_id[case_id] = item
    if set(by_id) != {case.case_id for case in cases}:
        raise ValueError(f"{path}: ID ручных оценок должны совпадать с ID случаев.")
    manual = {}
    for case in cases:
        applies = case.applicable_axes()
        scores = {axis: by_id[case.case_id].get(axis) for axis in AXES}
        if any(value not in (RATINGS[:2] if axis in applies else RATINGS[2:]) for axis, value in scores.items()):
            raise ValueError(f"{path}: неполная оценка или неверная применимость оси для {case.case_id}.")
        manual[case.case_id] = scores
    return manual

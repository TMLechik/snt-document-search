import json
from pathlib import Path
from typing import TypedDict


class Evidence(TypedDict):
    source_id: str
    source_type: str
    coordinates: dict[str, int | str | None]
    anchor: str | None


class Question(TypedDict):
    question_id: str
    question: str
    answer: str | None
    evidence: list[Evidence]


def _nonempty_string(value: object) -> bool:
    return isinstance(value, str) and bool(value.strip())


def _positive_int(value: object) -> bool:
    return type(value) is int and value > 0


def _validate_evidence(evidence: object) -> None:
    if not isinstance(evidence, dict) or not _nonempty_string(evidence.get("source_id")):
        raise ValueError("свидетельство должно содержать source_id")
    anchor = evidence.get("anchor")
    if anchor is not None and not _nonempty_string(anchor):
        raise ValueError("anchor должен быть непустым текстом")
    coordinates = evidence.get("coordinates")
    if not isinstance(coordinates, dict):
        raise ValueError("свидетельство должно содержать coordinates")

    source_type = evidence.get("source_type")
    if source_type == "pdf":
        if coordinates.keys() - {"page_number", "clause"}:
            raise ValueError("координаты PDF задаются через page_number и clause")
        clause = coordinates.get("clause")
        if not _positive_int(coordinates.get("page_number")) or (
            clause is not None and not _nonempty_string(clause)
        ):
            raise ValueError("у PDF нужна физическая страница и строковый пункт при наличии")
    elif source_type == "transcript":
        if coordinates.keys() - {"line_start", "line_end", "segment_id"}:
            raise ValueError("координаты расшифровки задаются через строки или segment_id")
        segment = coordinates.get("segment_id")
        start = coordinates.get("line_start")
        end = coordinates.get("line_end")
        if segment is not None and not _nonempty_string(segment):
            raise ValueError("segment_id должен быть непустой строкой")
        if start is not None or end is not None:
            if not (_positive_int(start) and _positive_int(end) and start <= end):
                raise ValueError("нужен корректный включительный диапазон строк")
        elif segment is None:
            raise ValueError("у расшифровки нужны строки или segment_id")
    else:
        raise ValueError("source_type должен быть pdf или transcript")


def load_questions(path: Path) -> list[Question]:
    questions: list[Question] = []
    seen_ids: set[str] = set()
    with path.open(encoding="utf-8-sig") as file:
        for line_number, line in enumerate(file, start=1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
                if not isinstance(record, dict) or not (
                    _nonempty_string(record.get("question_id"))
                    and _nonempty_string(record.get("question"))
                    and isinstance(record.get("evidence"), list)
                    and "answer" in record
                ):
                    raise ValueError("нужны question_id, question, answer и массив evidence")
                if record["question_id"] in seen_ids:
                    raise ValueError("повторный question_id")
                if record["evidence"]:
                    if not _nonempty_string(record["answer"]):
                        raise ValueError("вопросу со свидетельствами нужен эталонный ответ")
                elif record["answer"] is not None:
                    raise ValueError("вопрос без ответа должен иметь answer: null")
                for evidence in record["evidence"]:
                    _validate_evidence(evidence)
            except json.JSONDecodeError as error:
                raise ValueError(f"{path}:{line_number}: {error.msg}") from error
            except ValueError as error:
                raise ValueError(f"{path}:{line_number}: {error}") from error
            seen_ids.add(record["question_id"])
            questions.append(record)
    if not questions:
        raise ValueError(f"{path}: выборка пуста")
    return questions

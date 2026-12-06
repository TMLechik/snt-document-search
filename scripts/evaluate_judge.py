import argparse
import json
from collections import Counter
from dataclasses import asdict
from functools import cache
from hashlib import sha256
from pathlib import Path
from tempfile import mkdtemp

from langchain_core.runnables import RunnableLambda

from snt_search.chunks import LOCAL_RESULTS_DIR, load_chunks
from snt_search.evaluation.judge import JUDGE_MAX_TOKENS, JudgeCase, agreement_by_axis, judge_case, judge_schema
from snt_search.evaluation.judge_inputs import load_judge_cases, load_manual_review
from snt_search.rag.ollama import make_ollama_generator
from snt_search.rag.tracing import langfuse_run

from .answer_options import add_answer_options, answer_settings


RUN_ROOT = LOCAL_RESULTS_DIR / "evaluation" / "judge"


def _fingerprint(path: Path) -> dict[str, str]:
    return {"path": str(path), "sha256": sha256(path.read_bytes()).hexdigest()}


def run(args: argparse.Namespace) -> tuple[Path, dict]:
    input_paths = [args.corpus, *args.reports]
    if args.manual_review is not None:
        input_paths.append(args.manual_review)
    if args.output is not None and args.output.resolve() in {path.resolve() for path in input_paths}:
        raise ValueError("Выходной файл должен отличаться от файлов входных данных.")

    inputs = [_fingerprint(path) for path in input_paths]
    corpus = load_chunks(args.corpus)
    cases = [case for path in args.reports for case in load_judge_cases(path, corpus)]
    if len({case.case_id for case in cases}) != len(cases):
        raise ValueError("Входные прогоны содержат повторные ID случаев.")
    manual = load_manual_review(args.manual_review, cases) if args.manual_review is not None else None
    settings = answer_settings(args)

    @cache
    def generator_for(axes: tuple[str, ...]):
        return make_ollama_generator(
            settings, response_schema=judge_schema(axes), num_predict=JUDGE_MAX_TOKENS,
        )

    def evaluate(case: JudgeCase) -> dict:
        evaluated = judge_case(case, generator_for(case.applicable_axes()))
        print(f"{case.case_id} | {evaluated['status']}", flush=True)
        return {
            "case_id": case.case_id,
            "source_status": case.response["status"],
            "generator_model": case.generator_model,
            "same_generator_and_judge": case.generator_model == settings.model if case.generator_model else None,
            "citation_ids_check": case.citation_ids_check,
            "judge": evaluated,
        }

    if args.trace_langfuse:
        traced_case = RunnableLambda(evaluate)

        def evaluate_run(_: None) -> list[dict]:
            return [traced_case.invoke(case, config={"run_name": case.case_id}) for case in cases]

        with langfuse_run(run_name="snt-llm-judge") as config:
            rows = RunnableLambda(evaluate_run).invoke(None, config=config)
    else:
        rows = [evaluate(case) for case in cases]

    if inputs != [_fingerprint(path) for path in input_paths]:
        raise ValueError("Входные данные изменились во время прогона.")
    report = {
        "inputs": inputs,
        "judge_settings": {**asdict(settings), "num_predict": JUDGE_MAX_TOKENS, "temperature": 0, "reasoning": False},
        "judgment_statuses": dict(Counter(row["judge"]["status"] for row in rows)),
        "citation_ids_checks": dict(Counter(row["citation_ids_check"] for row in rows)),
        "agreement": agreement_by_axis(rows, manual) if manual is not None else None,
        "cases": rows,
    }
    if args.output is None:
        RUN_ROOT.mkdir(parents=True, exist_ok=True)
        output = Path(mkdtemp(prefix="run-", dir=RUN_ROOT)) / "results.json"
    else:
        output = args.output
        output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return output, report


def main() -> None:
    parser = argparse.ArgumentParser(description="Семантическая проверка сохранённых ответов и сверок через Ollama.")
    parser.add_argument("reports", nargs="+", type=Path, help="Один или несколько results.json")
    parser.add_argument("--corpus", required=True, type=Path, help="Корпус chunks.jsonl для текстов эталонов")
    parser.add_argument("--manual-review", type=Path, help="JSON с заранее выставленными ручными оценками")
    parser.add_argument("--output", type=Path, help="Куда сохранить JSON судьи внутри локальных результатов")
    parser.add_argument("--trace-langfuse", action="store_true", help="Отправить трассу прогона судьи в Langfuse")
    add_answer_options(parser, include_context_chunks=False)
    args = parser.parse_args()
    try:
        output, report = run(args)
    except (AttributeError, ImportError, KeyError, OSError, TypeError, ValueError) as error:
        parser.exit(2, f"Ошибка прогона судьи: {error}\n")
    if report["agreement"] is not None:
        print(json.dumps(report["agreement"], ensure_ascii=False, indent=2))
    print(f"Локальный отчёт: {output}")
    if any(status in report["judgment_statuses"] for status in ("format_error", "model_error")):
        parser.exit(2, "Часть случаев завершилась ошибкой судьи. Подробности в отчёте.\n")


if __name__ == "__main__":
    main()

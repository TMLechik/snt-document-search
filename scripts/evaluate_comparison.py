import argparse
import json
from collections.abc import Sequence
from dataclasses import asdict
from functools import partial
from hashlib import sha256
from importlib.metadata import version
from pathlib import Path
from tempfile import mkdtemp
from time import perf_counter

from snt_search.chunks import LOCAL_RESULTS_DIR, Chunk, load_chunks
from snt_search.evaluation.comparison import check_comparison, load_comparison_cases, summarize_comparisons
from snt_search.evaluation.retrieval import evidence_ranks
from snt_search.rag.answer import Generate
from snt_search.rag.comparison import COMPARISON_SCHEMA, SOURCES, compare_documents
from snt_search.rag.comparison_agent import (
    MAX_TOOL_CALLS,
    MAX_TOP_K,
    PLANNING_MAX_TOKENS,
    Plan,
    ToolAttempt,
    compare_with_agent,
    make_ollama_planner,
)
from snt_search.rag.ollama import ANSWER_MAX_TOKENS, make_ollama_generator
from snt_search.search import Search, SearchResult

from .answer_options import add_answer_options, answer_settings
from .compare_documents import comparison_source_paths
from .retrieval_options import add_encoder_options, make_searches


MODES = ("fixed", "agent")
CONTEXT_CAP = MAX_TOOL_CALLS * MAX_TOP_K
FIXED_PER_SOURCE = CONTEXT_CAP // len(SOURCES)
RUN_ROOT = LOCAL_RESULTS_DIR / "evaluation" / "document_comparison"
WARMUP_QUESTION = "Как принимают нового члена СНТ по уставу и обсуждали ли этот порядок на собрании?"


def _write_json(path: Path, value: object) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _read_json(path: Path) -> object:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def _fingerprint(path: Path) -> dict[str, str]:
    return {"path": str(path), "sha256": sha256(path.read_bytes()).hexdigest()}


def run_mode(
    mode: str, question: str, search: Search, generate: Generate, plan: Plan,
    source_paths: dict[str, Path], *, corpus: Sequence[Chunk] = (),
) -> dict:
    retrieved: dict[str, SearchResult] = {}
    trace: list[ToolAttempt] = []
    generation_context_sizes: list[int] = []

    def record_search(query: str, top_k: int, source: str | None) -> list[SearchResult]:
        hits = search(query, top_k, source)
        for hit in hits:
            retrieved.setdefault(hit["chunk_id"], hit)
        return hits

    def record_generate(system_prompt: str, payload: str) -> str:
        generation_context_sizes.append(len(json.loads(payload)["evidence"]))
        return generate(system_prompt, payload)

    start = perf_counter()
    if mode == "fixed":
        result = compare_documents(
            question, record_search, record_generate, per_source=FIXED_PER_SOURCE, source_paths=source_paths,
        )
    else:
        result = compare_with_agent(
            question, record_search, plan, record_generate, corpus=corpus,
            source_paths=source_paths, on_tool_call=trace.append,
        )
    elapsed = perf_counter() - start

    hits: list[Chunk] = list(retrieved.values())
    if mode == "agent":
        by_id = {chunk["chunk_id"]: chunk for chunk in corpus}
        by_id.update(retrieved)
        tool_ids = dict.fromkeys(chunk_id for attempt in trace for chunk_id in attempt["chunk_ids"])
        hits = [by_id[chunk_id] for chunk_id in tool_ids]
    if max([len(hits), *generation_context_sizes]) > CONTEXT_CAP:
        raise ValueError(f"{mode}: превышен общий предел в {CONTEXT_CAP} фрагментов.")

    attempts = sum(attempt["status"] != "limit_exceeded" for attempt in trace)
    return {
        "mode": mode,
        "result": result,
        "retrieved": hits,
        "generation_context_sizes": generation_context_sizes,
        "elapsed_seconds": elapsed,
        "tool_calls": trace,
        "tool_attempts": attempts,
        "tool_searches": sum(attempt["status"] == "searched" for attempt in trace),
        "tool_limit_reached": attempts >= MAX_TOOL_CALLS,
    }


def run(args: argparse.Namespace) -> None:
    inputs = {name: _fingerprint(getattr(args, name)) for name in ("corpus", "questions")}
    corpus = load_chunks(args.corpus)
    cases = load_comparison_cases(args.questions)
    source_paths = comparison_source_paths(args.corpus_dir)
    for case in cases:
        if any(
            locator["source_id"] not in source_paths or rank is None
            for locator, rank in evidence_ranks(case["evidence"], corpus)
        ):
            raise ValueError(f"Эталон {case['question_id']} отсутствует в корпусе или оригиналах.")

    settings = answer_settings(args)
    search = make_searches(corpus, ("dense",), args)["dense"]
    compare = partial(
        run_mode, search=search, generate=make_ollama_generator(settings, response_schema=COMPARISON_SCHEMA),
        plan=make_ollama_planner(settings), source_paths=source_paths, corpus=corpus,
    )
    manifest = {
        "inputs": inputs,
        "corpus_chunks": len(corpus),
        "question_ids": [case["question_id"] for case in cases],
        "e5": {name: getattr(args, name) for name in ("model", "device", "batch_size", "max_tokens")},
        "ollama": {
            **asdict(settings), "temperature": 0, "reasoning": False,
            "answer_max_tokens": ANSWER_MAX_TOKENS, "planning_max_tokens": PLANNING_MAX_TOKENS,
        },
        "versions": {
            name: version(name) for name in ("torch", "transformers", "langchain-ollama", "langgraph")
        },
        "context_cap": CONTEXT_CAP,
        "fixed_per_source": FIXED_PER_SOURCE,
        "agent_tool_calls": MAX_TOOL_CALLS,
        "agent_tool_top_k": MAX_TOP_K,
        "agent_searches_explicit_clauses_by_coordinates": True,
        "fixed_uses_original_question_for_both_sources": True,
        "warmup_question": WARMUP_QUESTION,
        "runs_per_question": 1,
        "order": "alternate fixed first and agent first by question",
    }
    args.output_root.mkdir(parents=True, exist_ok=True)
    directory = Path(mkdtemp(prefix="run-", dir=args.output_root))
    _write_json(directory / "settings.json", manifest)
    print(f"Настройки зафиксированы: {directory}", flush=True)

    warmup = {mode: compare(mode, WARMUP_QUESTION)["result"]["status"] for mode in MODES}
    print(f"Прогрев завершён. Начинаются замеры на {len(cases)} вопросах.", flush=True)
    rows = []
    for index, case in enumerate(cases):
        order = MODES if index % 2 == 0 else MODES[::-1]
        for mode in order:
            row = compare(mode, case["question"])
            row.update(
                question_id=case["question_id"], question=case["question"], reference_answer=case["answer"],
                expected_status=case["expected_status"], expected_transcript_kind=case["expected_transcript_kind"],
                checks=check_comparison(case, row["retrieved"], row["result"]),
            )
            rows.append(row)
            print(
                f"{case['question_id']} {mode} | {row['result']['status']} | {row['elapsed_seconds']:.2f} с",
                flush=True,
            )

    if inputs != {name: _fingerprint(getattr(args, name)) for name in inputs}:
        raise ValueError("Корпус или эталоны изменились во время прогона.")
    summary = summarize_comparisons(rows)
    _write_json(directory / "results.json", {"warmup_statuses": warmup, "summary": summary, "rows": rows})
    _write_json(directory / "manual_review.json", [
        {"question_id": row["question_id"], "mode": row["mode"], "rating": "pending", "notes": ""}
        for row in rows
    ])
    print(json.dumps(summary, ensure_ascii=False, indent=2))


def summarize(args: argparse.Namespace) -> None:
    report = _read_json(args.run_dir / "results.json")
    review = _read_json(args.run_dir / "manual_review.json")
    if not isinstance(report, dict) or not isinstance(report.get("rows"), list) or not isinstance(review, list):
        raise ValueError("Нужны результаты прогона и список ручных оценок.")
    summary = summarize_comparisons(report["rows"], review)
    _write_json(args.run_dir / "summary.json", summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description="Сравнение фиксированной сверки и агента на одном корпусе.")
    commands = parser.add_subparsers(required=True)
    run_parser = commands.add_parser("run", help="Прогреть оба режима и выполнить один прогон")
    run_parser.add_argument("corpus", type=Path)
    run_parser.add_argument("questions", type=Path)
    run_parser.add_argument("--corpus-dir", type=Path, default=Path("documents"))
    run_parser.add_argument("--output-root", type=Path, default=RUN_ROOT)
    add_encoder_options(run_parser)
    add_answer_options(run_parser, include_context_chunks=False)
    run_parser.set_defaults(command=run)
    review_parser = commands.add_parser("summarize", help="Подсчитать результаты после ручной проверки")
    review_parser.add_argument("run_dir", type=Path)
    review_parser.set_defaults(command=summarize)
    args = parser.parse_args()
    try:
        args.command(args)
    except (ImportError, OSError, RuntimeError, TypeError, ValueError, KeyError) as error:
        parser.exit(2, f"Ошибка сравнения: {error}\n")


if __name__ == "__main__":
    main()

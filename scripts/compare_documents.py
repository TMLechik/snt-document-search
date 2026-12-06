import argparse
from contextlib import nullcontext
from hashlib import sha256
import json
from pathlib import Path
import sys

from snt_search.chunks import load_chunks
from snt_search.rag.comparison import COMPARISON_SCHEMA, DEFAULT_PER_SOURCE, compare_documents
from snt_search.rag.ollama import make_ollama_generator
from snt_search.rag.tracing import langfuse_run

from .answer_options import add_answer_options, answer_settings
from .retrieval_options import add_encoder_options, add_reranker_options, make_searches


def comparison_source_paths(corpus_dir: Path) -> dict[str, Path]:
    originals = (
        corpus_dir / "regulation" / "Ustav.pdf",
        corpus_dir / "transcript_of_meetings" / "2026" / "audio.txt",
    )
    return {sha256(path.read_bytes()).hexdigest(): path for path in originals if path.is_file()}


def main() -> None:
    parser = argparse.ArgumentParser(description="Сверка устава и расшифровки по одному вопросу.")
    parser.add_argument("corpus", type=Path, help="Путь к chunks.jsonl")
    parser.add_argument("question", help="Что нужно сверить")
    parser.add_argument("--agent", action="store_true", help="Позволить модели самой вызывать поиск")
    parser.add_argument("--trace-tools", action="store_true", help="Печатать вызовы агента в stderr")
    parser.add_argument("--trace-langfuse", action="store_true", help="Отправить трассу агентной сверки в Langfuse")
    parser.add_argument(
        "--per-source", type=int,
        help=f"Число фрагментов на источник для фиксированной сверки (по умолчанию {DEFAULT_PER_SOURCE})",
    )
    parser.add_argument("--pdf-query", help="Отдельная формулировка для поиска по уставу")
    parser.add_argument("--transcript-query", help="Отдельная формулировка для поиска по расшифровке")
    parser.add_argument("--corpus-dir", type=Path, default=Path("documents"), help="Каталог оригиналов")
    parser.add_argument("--mode", choices=("bm25", "dense", "hybrid", "rerank"), default="dense")
    add_encoder_options(parser)
    add_reranker_options(parser)
    add_answer_options(parser, include_context_chunks=False)
    args = parser.parse_args()

    if args.agent and any(value is not None for value in (args.pdf_query, args.transcript_query, args.per_source)):
        parser.error("--pdf-query, --transcript-query и --per-source доступны для фиксированной сверки.")
    if args.trace_tools and not args.agent:
        parser.error("--trace-tools требует --agent.")
    if args.trace_langfuse and not args.agent:
        parser.error("--trace-langfuse требует --agent.")

    try:
        settings = answer_settings(args)
        corpus = load_chunks(args.corpus)
        search = make_searches(corpus, (args.mode,), args)[args.mode]
        source_paths = comparison_source_paths(args.corpus_dir)
        generate = make_ollama_generator(settings, response_schema=COMPARISON_SCHEMA)
        if args.agent:
            from snt_search.rag.comparison_agent import ToolAttempt, compare_with_agent, make_ollama_planner

            def trace(attempt: ToolAttempt) -> None:
                print(json.dumps(attempt, ensure_ascii=False), file=sys.stderr)

            with langfuse_run() if args.trace_langfuse else nullcontext() as config:
                result = compare_with_agent(
                    args.question, search, make_ollama_planner(settings), generate,
                    corpus=corpus, source_paths=source_paths,
                    on_tool_call=trace if args.trace_tools else None, config=config,
                )
        else:
            result = compare_documents(
                args.question, search, generate, source_paths=source_paths,
                per_source=DEFAULT_PER_SOURCE if args.per_source is None else args.per_source,
                source_queries={
                    "pdf": args.pdf_query or args.question,
                    "transcript": args.transcript_query or args.question,
                },
            )
    except (ImportError, OSError, RuntimeError, ValueError) as error:
        parser.exit(2, f"Ошибка сверки: {error}\n")

    print(json.dumps(result, indent=2, ensure_ascii=False))
    if result["status"] == "model_error":
        parser.exit(2)


if __name__ == "__main__":
    main()

import argparse
from hashlib import sha256
import json
from pathlib import Path

from snt_search.chunks import load_chunks
from snt_search.rag.comparison import COMPARISON_SCHEMA, DEFAULT_PER_SOURCE, compare_documents
from snt_search.rag.ollama import make_ollama_generator

from .answer_options import add_answer_options, answer_settings
from .retrieval_options import add_encoder_options, add_reranker_options, make_searches


def main() -> None:
    parser = argparse.ArgumentParser(description="Сверка устава и расшифровки по одному вопросу.")
    parser.add_argument("corpus", type=Path, help="Путь к chunks.jsonl")
    parser.add_argument("question", help="Что нужно сверить")
    parser.add_argument(
        "--per-source", type=int, default=DEFAULT_PER_SOURCE,
        help="Число фрагментов на источник (по умолчанию %(default)s)",
    )
    parser.add_argument("--pdf-query", help="Отдельная формулировка для поиска по уставу")
    parser.add_argument("--transcript-query", help="Отдельная формулировка для поиска по расшифровке")
    parser.add_argument("--corpus-dir", type=Path, default=Path("documents"), help="Каталог оригиналов")
    parser.add_argument("--mode", choices=("bm25", "dense", "hybrid", "rerank"), default="dense")
    add_encoder_options(parser)
    add_reranker_options(parser)
    add_answer_options(parser, include_context_chunks=False)
    args = parser.parse_args()

    try:
        settings = answer_settings(args)
        search = make_searches(load_chunks(args.corpus), (args.mode,), args)[args.mode]
        originals = (
            args.corpus_dir / "regulation" / "Ustav.pdf",
            args.corpus_dir / "transcript_of_meetings" / "2026" / "audio.txt",
        )
        source_paths = {sha256(path.read_bytes()).hexdigest(): path for path in originals if path.is_file()}
        generate = make_ollama_generator(settings, response_schema=COMPARISON_SCHEMA)
        result = compare_documents(
            args.question, search, generate, per_source=args.per_source, source_paths=source_paths,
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

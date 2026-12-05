import argparse
from os import getenv
from pathlib import Path

import uvicorn

from snt_search.api import create_app
from snt_search.chunks import LOCAL_RESULTS_DIR, load_chunks
from snt_search.rag.ollama import make_ollama_generator

from .answer_options import add_answer_options, answer_settings
from .retrieval_options import add_encoder_options, add_reranker_options, make_searches


def main() -> None:
    parser = argparse.ArgumentParser(description="Запуск локального API поиска и ответов.")
    parser.add_argument(
        "corpus", nargs="?", type=Path,
        default=getenv("SNT_CORPUS", LOCAL_RESULTS_DIR / "corpus" / "chunks.jsonl"),
        help="Путь к chunks.jsonl",
    )
    parser.add_argument("--host", default=getenv("SNT_API_HOST", "127.0.0.1"))
    parser.add_argument("--port", type=int, default=getenv("SNT_API_PORT", 8000))
    parser.add_argument("--mode", choices=("bm25", "dense", "hybrid", "rerank"), default="dense")
    add_encoder_options(parser)
    add_reranker_options(parser)
    add_answer_options(parser)
    args = parser.parse_args()
    if not 1 <= args.port <= 65535:
        parser.error("--port должен быть в диапазоне от 1 до 65535")

    try:
        settings = answer_settings(args)
        search = make_searches(load_chunks(args.corpus), (args.mode,), args)[args.mode]
        generate = make_ollama_generator(settings)
    except (ImportError, OSError, RuntimeError, ValueError) as error:
        parser.exit(2, f"Ошибка запуска API: {error}\n")

    app = create_app(search, generate, context_chunks=settings.context_chunks)
    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()

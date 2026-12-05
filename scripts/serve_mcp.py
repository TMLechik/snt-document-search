import argparse
import sys
from contextlib import redirect_stdout
from pathlib import Path

from snt_search.chunks import load_chunks
from snt_search.mcp_server import create_server

from .retrieval_options import add_encoder_options, add_reranker_options, make_searches


def add_server_options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("corpus", type=Path, help="Путь к chunks.jsonl")
    parser.add_argument("--mode", choices=("bm25", "dense", "hybrid", "rerank"), default="dense")
    add_encoder_options(parser)
    add_reranker_options(parser)


def main() -> None:
    parser = argparse.ArgumentParser(description="Запуск локального MCP-сервера поиска через stdio.")
    add_server_options(parser)
    args = parser.parse_args()
    try:
        with redirect_stdout(sys.stderr):
            search = make_searches(load_chunks(args.corpus), (args.mode,), args)[args.mode]
            server = create_server(search)
        server.run(transport="stdio")
    except (ImportError, OSError, RuntimeError, ValueError) as error:
        parser.exit(2, f"Ошибка MCP-сервера: {error}\n")


if __name__ == "__main__":
    main()

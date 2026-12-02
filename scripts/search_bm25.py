import argparse
from pathlib import Path

from snt_search.chunks import Chunk, load_chunks

from snt_search.search.bm25 import tokenize

from .retrieval_options import add_encoder_options, add_reranker_options, make_searches


def format_location(chunk: Chunk) -> str:
    coordinates = chunk["coordinates"]
    if chunk["source_type"] == "pdf":
        return (
            f"страница {coordinates['page_number']}, "
            f"пункт {coordinates.get('clause') or '—'}"
        )

    location = []
    line_start = coordinates.get("line_start")
    line_end = coordinates.get("line_end")
    if line_start is not None:
        if line_end is None or line_end == line_start:
            location.append(f"строка {line_start}")
        else:
            location.append(f"строки {line_start}–{line_end}")
    segment = coordinates.get("segment")
    if segment is None:
        segment = coordinates.get("segment_id")
    if segment is not None:
        location.append(f"сегмент {segment}")
    timestamp = coordinates.get("timestamp")
    if timestamp is not None:
        location.append(f"таймкод {timestamp}")
    return ", ".join(location)


def main() -> None:
    parser = argparse.ArgumentParser(description="Поиск и переранжирование по корпусу.")
    parser.add_argument("corpus", type=Path, help="Путь к chunks.jsonl")
    parser.add_argument("query", help="Поисковый запрос")
    parser.add_argument("--top-k", type=int, default=5, help="Максимум результатов")
    parser.add_argument("--source", help="Тип (pdf, transcript) или ID источника")
    parser.add_argument("--mode", choices=("bm25", "dense", "hybrid", "rerank"), default="bm25")
    add_encoder_options(parser)
    add_reranker_options(parser)
    args = parser.parse_args()
    if args.top_k < 1:
        parser.error("--top-k должен быть положительным целым числом")
    if not tokenize(args.query):
        print("Пустой запрос. Введите хотя бы одно слово или число.")
        return

    try:
        search = make_searches(load_chunks(args.corpus), (args.mode,), args)[args.mode]
        results = search(args.query, args.top_k, args.source)
    except (ImportError, OSError, RuntimeError, ValueError) as error:
        parser.exit(2, f"Ошибка поиска: {error}\n")

    if not results:
        if args.source is None:
            print("Совпадений нет.")
        else:
            print(f"Совпадений для источника {args.source} нет.")
        return

    for result in results:
        print(f"{result['source_type']} {result['source_id']} | {format_location(result)}")
        print(f"{args.mode.upper()} {result['score']:.6f} | чанк {result['chunk_id']}")
        print(result["text"])
        print()


if __name__ == "__main__":
    main()

import argparse
from pathlib import Path

from snt_search.chunks import Chunk, load_chunks
from snt_search.rag.answer import Answer, Citation, answer_question
from snt_search.rag.ollama import make_ollama_generator
from snt_search.rag.settings import RagSettings

from snt_search.search.bm25 import tokenize

from .retrieval_options import add_encoder_options, add_reranker_options, make_searches


def format_location(chunk: Chunk | Citation) -> str:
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


def print_answer(answer: Answer) -> None:
    if answer["status"] == "insufficient_evidence":
        print(f"Недостаточно свидетельств: {answer['text']}")
        return
    print(answer["text"])
    for citation in answer["citations"]:
        print(
            f"[{citation['id']}] {citation['source_type']} {citation['source_id']} | "
            f"{format_location(citation)} | чанк {citation['chunk_id']}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Поиск и ответы по корпусу.")
    parser.add_argument("corpus", type=Path, help="Путь к chunks.jsonl")
    parser.add_argument("query", help="Поисковый запрос")
    parser.add_argument("--top-k", type=int, default=5, help="Максимум результатов")
    parser.add_argument("--source", help="Тип (pdf, transcript) или ID источника")
    parser.add_argument(
        "--mode", choices=("bm25", "dense", "hybrid", "rerank"),
        help="По умолчанию bm25 для поиска и dense для ответа.",
    )
    parser.add_argument("--answer", action="store_true", help="Сформировать ответ через Ollama")
    parser.add_argument("--ollama-model", default=RagSettings.model)
    parser.add_argument("--ollama-url", default=RagSettings.base_url)
    parser.add_argument("--ollama-timeout", type=float, default=RagSettings.timeout)
    parser.add_argument("--ollama-context-tokens", type=int, default=RagSettings.context_tokens)
    parser.add_argument("--context-chunks", type=int, default=RagSettings.context_chunks)
    add_encoder_options(parser)
    add_reranker_options(parser)
    args = parser.parse_args()
    if args.top_k < 1:
        parser.error("--top-k должен быть положительным целым числом")
    if not tokenize(args.query):
        print("Пустой запрос. Введите хотя бы одно слово или число.")
        return

    settings = None
    if args.answer:
        try:
            settings = RagSettings(
                model=args.ollama_model, base_url=args.ollama_url, timeout=args.ollama_timeout,
                context_tokens=args.ollama_context_tokens, context_chunks=args.context_chunks,
            )
        except ValueError as error:
            parser.error(str(error))
    mode = args.mode or ("dense" if settings is not None else "bm25")
    top_k = settings.context_chunks if settings is not None else args.top_k
    try:
        search = make_searches(load_chunks(args.corpus), (mode,), args)[mode]
        results = search(args.query, top_k, args.source)
    except (ImportError, OSError, RuntimeError, ValueError) as error:
        parser.exit(2, f"Ошибка поиска: {error}\n")

    if settings is not None:
        answer = answer_question(
            args.query, results, make_ollama_generator(settings),
            context_chunks=settings.context_chunks,
        )
        if answer["status"] == "model_error":
            parser.exit(2, f"Ошибка модели: {answer['text']}\n")
        print_answer(answer)
        return

    if not results:
        if args.source is None:
            print("Совпадений нет.")
        else:
            print(f"Совпадений для источника {args.source} нет.")
        return

    for result in results:
        print(f"{result['source_type']} {result['source_id']} | {format_location(result)}")
        print(f"{mode.upper()} {result['score']:.6f} | чанк {result['chunk_id']}")
        print(result["text"])
        print()


if __name__ == "__main__":
    main()

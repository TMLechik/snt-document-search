import argparse
from pathlib import Path

from snt_search.chunks import load_chunks
from snt_search.search.e5 import prepare_encoder

from .retrieval_options import add_encoder_options


def main() -> None:
    parser = argparse.ArgumentParser(description="Сохранение локальных векторов E5 для корпуса.")
    parser.add_argument("corpus", type=Path, help="Путь к chunks.jsonl")
    add_encoder_options(parser)
    args = parser.parse_args()
    if args.batch_size < 1 or args.max_tokens < 1:
        parser.error("--batch-size и --max-tokens должны быть положительными")

    try:
        from snt_search.search.embedding_cache import load_or_build_embeddings

        chunks = load_chunks(args.corpus)
        settings, load_encoder = prepare_encoder(
            args.model, args.device, args.batch_size, args.max_tokens
        )
        cache = load_or_build_embeddings(
            chunks, settings, lambda texts: load_encoder().encode_passages(texts)
        )
    except (ImportError, OSError, RuntimeError, ValueError) as error:
        parser.exit(2, f"Ошибка векторизации: {error}\n")

    print(f"Устройство: {args.device}")
    print(f"Кэш: {'повторно использован' if cache.hit else 'собран'}")
    print(f"Форма матрицы: {cache.vectors.shape}")
    print(
        f"Обрезано: {cache.truncated_count}/{len(chunks)} "
        f"({cache.truncated_count / len(chunks):.2%})"
    )
    print(f"Результаты: {cache.directory}")


if __name__ == "__main__":
    main()

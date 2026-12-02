import argparse
from importlib.metadata import version
from pathlib import Path

from snt_search.chunks import load_chunks
from snt_search.search.e5 import (
    DEFAULT_BATCH_SIZE,
    DEFAULT_MAX_TOKENS,
    DEFAULT_MODEL,
    E5Encoder,
    resolve_model,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Сохранение локальных векторов E5 для корпуса.")
    parser.add_argument("corpus", type=Path, help="Путь к chunks.jsonl")
    parser.add_argument("--model", default=DEFAULT_MODEL, help="HF ID или каталог")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    parser.add_argument("--max-tokens", type=int, default=DEFAULT_MAX_TOKENS)
    args = parser.parse_args()
    if args.batch_size < 1 or args.max_tokens < 1:
        parser.error("--batch-size и --max-tokens должны быть положительными")

    try:
        from snt_search.search.embedding_cache import load_or_build_embeddings

        chunks = load_chunks(args.corpus)
        model_path, model_fingerprint = resolve_model(args.model)
        settings = {
            "model": args.model,
            "model_fingerprint": model_fingerprint,
            "device": args.device,
            "batch_size": args.batch_size,
            "max_tokens": args.max_tokens,
            "torch": version("torch"),
            "transformers": version("transformers"),
        }

        def encode_passages(texts: list[str]):
            encoder = E5Encoder(
                model_path, device=args.device, batch_size=args.batch_size, max_tokens=args.max_tokens
            )
            return encoder.encode_passages(texts)

        cache = load_or_build_embeddings(chunks, settings, encode_passages)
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

import argparse
from functools import partial

from snt_search.chunks import Chunk
from snt_search.search import Search
from snt_search.search.bm25 import search as search_bm25
from snt_search.search.e5 import DEFAULT_BATCH_SIZE, DEFAULT_MAX_TOKENS, DEFAULT_MODEL


def add_encoder_options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--model", default=DEFAULT_MODEL, help="HF ID или каталог")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    parser.add_argument("--max-tokens", type=int, default=DEFAULT_MAX_TOKENS)


def make_search(corpus: list[Chunk], mode: str, args: argparse.Namespace) -> Search:
    if mode == "bm25":
        return partial(search_bm25, corpus)

    from snt_search.search.dense import make_dense_search

    return make_dense_search(
        corpus,
        model=args.model,
        device=args.device,
        batch_size=args.batch_size,
        max_tokens=args.max_tokens,
    )

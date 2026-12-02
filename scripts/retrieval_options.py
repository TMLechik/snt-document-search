import argparse
from functools import partial

from snt_search.chunks import Chunk
from snt_search.search import Search
from snt_search.search.bm25 import search as search_bm25
from snt_search.search.e5 import DEFAULT_BATCH_SIZE, DEFAULT_MAX_TOKENS, DEFAULT_MODEL
from snt_search.search.hybrid import make_hybrid_search


def add_encoder_options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--model", default=DEFAULT_MODEL, help="HF ID или каталог")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    parser.add_argument("--max-tokens", type=int, default=DEFAULT_MAX_TOKENS)


def make_searches(
    corpus: list[Chunk], modes: tuple[str, ...], args: argparse.Namespace
) -> dict[str, Search]:
    bm25 = partial(search_bm25, corpus)
    searches: dict[str, Search] = {"bm25": bm25}
    if "dense" in modes or "hybrid" in modes:
        from snt_search.search.dense import make_dense_search

        dense = make_dense_search(
            corpus,
            model=args.model,
            device=args.device,
            batch_size=args.batch_size,
            max_tokens=args.max_tokens,
        )
        searches["dense"] = dense
        if "hybrid" in modes:
            searches["hybrid"] = make_hybrid_search(bm25, dense)
    return {mode: searches[mode] for mode in modes}

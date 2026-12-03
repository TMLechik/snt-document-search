import argparse
from functools import partial
from os import getenv

from snt_search.chunks import Chunk
from snt_search.search import Search
from snt_search.search.bm25 import search as search_bm25
from snt_search.search.e5 import DEFAULT_BATCH_SIZE, DEFAULT_MAX_TOKENS, DEFAULT_MODEL
from snt_search.search.hybrid import make_hybrid_search
from snt_search.search.reranker import (
    RERANK_BATCH_SIZE,
    RERANK_TOP_N,
    make_bge_scorer,
    make_reranked_search,
)


def add_encoder_options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--model", default=getenv("SNT_E5_MODEL", DEFAULT_MODEL), help="HF ID или каталог",
    )
    parser.add_argument("--device", choices=("cpu", "cuda"), default=getenv("SNT_E5_DEVICE", "cpu"))
    parser.add_argument(
        "--batch-size", type=int, default=getenv("SNT_E5_BATCH_SIZE", DEFAULT_BATCH_SIZE),
    )
    parser.add_argument(
        "--max-tokens", type=int, default=getenv("SNT_E5_MAX_TOKENS", DEFAULT_MAX_TOKENS),
    )


def add_reranker_options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--rerank-top-n", type=int, default=RERANK_TOP_N)
    parser.add_argument("--rerank-batch-size", type=int, default=RERANK_BATCH_SIZE)
    parser.add_argument(
        "--rerank-device", choices=("cpu", "cuda"), help="Устройство reranker, по умолчанию --device"
    )


def make_searches(
    corpus: list[Chunk], modes: tuple[str, ...], args: argparse.Namespace
) -> dict[str, Search]:
    bm25 = partial(search_bm25, corpus)
    searches: dict[str, Search] = {"bm25": bm25}
    needs_hybrid = "hybrid" in modes or "rerank" in modes
    if "dense" in modes or needs_hybrid:
        from snt_search.search.dense import make_dense_search

        dense = make_dense_search(
            corpus,
            model=args.model,
            device=args.device,
            batch_size=args.batch_size,
            max_tokens=args.max_tokens,
        )
        searches["dense"] = dense
        if needs_hybrid:
            searches["hybrid"] = make_hybrid_search(bm25, dense)
    if "rerank" in modes:
        scorer = make_bge_scorer(args.rerank_device or args.device, args.rerank_batch_size)
        searches["rerank"] = make_reranked_search(
            searches["hybrid"], scorer, top_n=args.rerank_top_n
        )
    return {mode: searches[mode] for mode in modes}

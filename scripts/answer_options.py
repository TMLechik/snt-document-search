import argparse
from os import getenv

from snt_search.rag.settings import RagSettings


def add_answer_options(parser: argparse.ArgumentParser, *, include_context_chunks: bool = True) -> None:
    parser.add_argument("--ollama-model", default=getenv("SNT_OLLAMA_MODEL", RagSettings.model))
    parser.add_argument("--ollama-url", default=getenv("SNT_OLLAMA_URL", RagSettings.base_url))
    parser.add_argument(
        "--ollama-timeout", type=float, default=getenv("SNT_OLLAMA_TIMEOUT", RagSettings.timeout),
    )
    parser.add_argument(
        "--ollama-context-tokens", type=int,
        default=getenv("SNT_OLLAMA_CONTEXT_TOKENS", RagSettings.context_tokens),
    )
    if include_context_chunks:
        parser.add_argument(
            "--context-chunks", type=int, default=getenv("SNT_CONTEXT_CHUNKS", RagSettings.context_chunks),
        )


def answer_settings(args: argparse.Namespace) -> RagSettings:
    return RagSettings(
        model=args.ollama_model, base_url=args.ollama_url, timeout=args.ollama_timeout,
        context_tokens=args.ollama_context_tokens,
        context_chunks=getattr(args, "context_chunks", RagSettings.context_chunks),
    )

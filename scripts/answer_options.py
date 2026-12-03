import argparse

from snt_search.rag.settings import RagSettings


def add_answer_options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--ollama-model", default=RagSettings.model)
    parser.add_argument("--ollama-url", default=RagSettings.base_url)
    parser.add_argument("--ollama-timeout", type=float, default=RagSettings.timeout)
    parser.add_argument("--ollama-context-tokens", type=int, default=RagSettings.context_tokens)
    parser.add_argument("--context-chunks", type=int, default=RagSettings.context_chunks)


def answer_settings(args: argparse.Namespace) -> RagSettings:
    return RagSettings(
        model=args.ollama_model, base_url=args.ollama_url, timeout=args.ollama_timeout,
        context_tokens=args.ollama_context_tokens, context_chunks=args.context_chunks,
    )

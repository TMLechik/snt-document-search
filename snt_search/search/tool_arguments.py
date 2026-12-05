from typing import Literal


Source = Literal["pdf", "transcript"]
SOURCES: tuple[Source, ...] = ("pdf", "transcript")
TOOL_NAME = "search_documents"
MAX_TOP_K = 3
MAX_QUERY_LENGTH = 500


def search_arguments(args: object) -> tuple[str, Source, int] | None:
    if not isinstance(args, dict) or set(args) != {"query", "source", "top_k"}:
        return None
    query, source, top_k = args["query"], args["source"], args["top_k"]
    if (
        not isinstance(query, str) or not query.strip() or len(query) > MAX_QUERY_LENGTH
        or source not in SOURCES or type(top_k) is not int or not 1 <= top_k <= MAX_TOP_K
    ):
        return None
    return query.strip(), source, top_k

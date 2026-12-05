import argparse
import asyncio
import json
import os
import sys

from mcp import Client, MCPError, StdioServerParameters
from mcp.types import INVALID_PARAMS, TextContent

from snt_search.chunks import load_chunks
from snt_search.search.schema import SearchResponse
from snt_search.search.tool_arguments import MAX_QUERY_LENGTH, MAX_TOP_K, SOURCES, TOOL_NAME, search_arguments

from .retrieval_options import make_searches
from .serve_mcp import add_server_options


def server_parameters(args: argparse.Namespace) -> StdioServerParameters:
    command_args = ["-X", "utf8", "-m", "scripts.serve_mcp", str(args.corpus)]
    for option in (
        "mode", "model", "device", "batch_size", "max_tokens",
        "rerank_top_n", "rerank_batch_size", "rerank_device",
    ):
        value = getattr(args, option)
        if value is not None:
            command_args.extend((f"--{option.replace('_', '-')}", str(value)))
    cache_env = {
        key: os.environ[key]
        for key in ("HF_HOME", "HF_HUB_CACHE", "HF_HUB_OFFLINE", "TRANSFORMERS_CACHE")
        if key in os.environ
    }
    return StdioServerParameters(command=sys.executable, args=command_args, env=cache_env)


async def run(args: argparse.Namespace) -> dict:
    request = {"query": args.query, "source": args.source, "top_k": args.top_k}
    async with Client(server_parameters(args), read_timeout_seconds=120) as client:
        tools = [tool.name for tool in (await client.list_tools()).tools]
        if TOOL_NAME not in tools:
            raise RuntimeError(f"Сервер не зарегистрировал {TOOL_NAME}.")
        reply = await client.call_tool(TOOL_NAME, request)
        if reply.is_error:
            message = " ".join(block.text for block in reply.content if isinstance(block, TextContent))
            raise RuntimeError(message or "Ошибка поискового инструмента.")
        response = SearchResponse.model_validate(reply.structured_content)
        report = {"protocol_version": client.protocol_version, "tools": tools}
        if args.verify:
            try:
                invalid = await client.call_tool(TOOL_NAME, {**request, "source": "audio"})
            except MCPError as error:
                if error.code != INVALID_PARAMS:
                    raise
                report["invalid_filter"] = {"rejected": True, "code": error.code, "message": error.message}
            else:
                if not invalid.is_error:
                    raise RuntimeError("Инструмент принял недопустимый фильтр audio.")
                message = " ".join(block.text for block in invalid.content if isinstance(block, TextContent))
                report["invalid_filter"] = {"rejected": True, "message": message}

    if args.verify:
        search = make_searches(load_chunks(args.corpus), (args.mode,), args)[args.mode]
        direct = search(args.query.strip(), args.top_k, args.source)
        expected = [(hit["chunk_id"], hit["coordinates"]) for hit in direct]
        actual = [(hit.chunk_id, hit.coordinates) for hit in response.results]
        if actual != expected:
            raise RuntimeError("Выдача MCP отличается по ID, порядку или координатам.")
        report["matches_direct_search"] = True
        report["results"] = [{"chunk_id": chunk_id, "coordinates": coordinates} for chunk_id, coordinates in actual]
    else:
        report.update(response.model_dump(mode="json"))
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Пример локального MCP-клиента поиска.")
    add_server_options(parser)
    parser.add_argument("query", help="Поисковый запрос")
    parser.add_argument("--source", choices=SOURCES, required=True)
    parser.add_argument("--top-k", type=int, default=MAX_TOP_K)
    parser.add_argument("--verify", action="store_true", help="Сверить выдачу с прямым поиском и проверить фильтр")
    args = parser.parse_args()
    if search_arguments({"query": args.query, "source": args.source, "top_k": args.top_k}) is None:
        parser.error(f"Укажи непустой запрос до {MAX_QUERY_LENGTH} символов и --top-k от 1 до {MAX_TOP_K}.")
    try:
        report = asyncio.run(run(args))
    except (MCPError, OSError, RuntimeError, ValueError) as error:
        parser.exit(2, f"Ошибка MCP-клиента: {error}\n")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

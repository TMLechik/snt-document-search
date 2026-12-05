from threading import Lock
from typing import Annotated

from mcp.server import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from pydantic import Field

from snt_search.search import Search
from snt_search.search.schema import SearchResponse
from snt_search.search.tool_arguments import MAX_QUERY_LENGTH, MAX_TOP_K, TOOL_NAME, Source, search_arguments


def create_server(search: Search) -> MCPServer:
    server = MCPServer("snt-document-search")
    search_lock = Lock()

    @server.tool(name=TOOL_NAME, structured_output=True)
    def search_documents(
        query: Annotated[str, Field(strict=True, min_length=1, max_length=MAX_QUERY_LENGTH)],
        source: Source,
        top_k: Annotated[int, Field(strict=True, ge=1, le=MAX_TOP_K)],
    ) -> SearchResponse:
        """Find fragments in the charter (pdf) or meeting transcript (transcript)."""
        arguments = search_arguments({"query": query, "source": source, "top_k": top_k})
        if arguments is None:
            raise ToolError(f"Укажи непустой запрос, источник pdf или transcript и top_k от 1 до {MAX_TOP_K}.")
        query, source, top_k = arguments
        with search_lock:
            hits = search(query, top_k, source)
        return SearchResponse.model_validate({"results": hits})

    return server

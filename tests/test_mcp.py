import unittest
from unittest.mock import Mock

from mcp import Client

from snt_search.mcp_server import create_server
from snt_search.search.tool_arguments import TOOL_NAME


class McpSearchTests(unittest.IsolatedAsyncioTestCase):
    async def test_search_contract_and_structured_result(self):
        hit = {
            "chunk_id": "chunk",
            "source_id": "meeting",
            "source_type": "transcript",
            "text": "Решение принято.",
            "coordinates": {"line_start": 3, "line_end": 4, "timestamp": "00:20"},
            "score": 1.0,
        }
        search = Mock(return_value=[hit])
        request = {"query": " решение ", "source": "transcript", "top_k": 3}

        async with Client(create_server(search)) as client:
            tools = (await client.list_tools()).tools
            self.assertEqual([tool.name for tool in tools], [TOOL_NAME])
            self.assertIsNotNone(tools[0].output_schema)
            valid = await client.call_tool(TOOL_NAME, request)
            self.assertFalse(valid.is_error)
            self.assertEqual(valid.structured_content, {"results": [hit]})

            for invalid in ({"source": "audio"}, {"top_k": True}, {"query": "   "}):
                with self.subTest(invalid=invalid):
                    result = await client.call_tool(TOOL_NAME, {**request, **invalid})
                    self.assertTrue(result.is_error)

        search.assert_called_once_with("решение", 3, "transcript")

"""Talk to the server through a real MCP client session."""

import asyncio

from mcp.client import Client

from indic_rag_eval.mcp_server import mcp


def call(tool: str, arguments: dict):
    async def run():
        async with Client(mcp) as client:
            return await client.call_tool(tool, arguments)

    return asyncio.run(run())


def test_lists_both_tools():
    async def run():
        async with Client(mcp) as client:
            return await client.list_tools()

    assert {t.name for t in asyncio.run(run()).tools} == {"search_lessons", "get_lesson"}


def test_search_in_hindi_then_read():
    hits = call("search_lessons", {"query": "इंद्रधनुष", "limit": 2}).structured_content["result"]
    assert hits[0]["id"] == "light-2"
    lesson = call("get_lesson", {"lesson_id": hits[0]["id"]}).structured_content
    assert "seven colours" in lesson["text"]


def test_bad_input_returns_an_error_the_model_can_read():
    result = call("get_lesson", {"lesson_id": "nope"})
    assert result.is_error
    assert call("search_lessons", {"query": "ice", "limit": 99}).is_error

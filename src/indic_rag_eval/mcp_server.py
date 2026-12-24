"""MCP server that lets Claude (or any MCP client) search and read the lessons."""

from typing import Annotated

from mcp.server.mcpserver import MCPServer
from pydantic import BaseModel, Field

from .corpus import load_glossary, load_passages
from .retrieval import GlossaryBM25

mcp = MCPServer("indic-lessons")

_passages = load_passages()
_by_id = {p.id: p for p in _passages}
_retriever = GlossaryBM25(_passages, load_glossary())


class LessonHit(BaseModel):
    id: str
    topic: str
    title: str


class Lesson(LessonHit):
    text: str


@mcp.tool()
def search_lessons(
    query: Annotated[str, Field(min_length=1, max_length=500)],
    limit: Annotated[int, Field(ge=1, le=10)] = 4,
) -> list[LessonHit]:
    """Search class 6 to 8 science and maths lessons in English, Hindi or Gujarati.

    Returns ids and titles, best match first. Call get_lesson to read one. An empty list
    means no keyword matched: try again with English terms.
    """
    hits = [_by_id[pid] for pid in _retriever.rank(query)[:limit]]
    return [LessonHit(id=p.id, topic=p.topic, title=p.title) for p in hits]


@mcp.tool()
def get_lesson(lesson_id: str) -> Lesson:
    """Read the full text of one lesson, using an id from search_lessons."""
    if lesson_id not in _by_id:
        raise ValueError(f"No lesson has the id {lesson_id!r}. Use search_lessons to find ids.")
    p = _by_id[lesson_id]
    return Lesson(id=p.id, topic=p.topic, title=p.title, text=p.text)


def main() -> None:
    mcp.run()  # stdio

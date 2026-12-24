"""Answer a question from retrieved lessons, with citations, using Claude."""

import json
from dataclasses import dataclass

from pydantic import BaseModel, Field

from .corpus import Passage
from .retrieval import Retriever

DEFAULT_MODEL = "claude-opus-5-6"
FALLBACK_BETA = "server-side-fallback-2026-07-01"

SYSTEM = """You help school teachers in India by answering questions from the lessons provided.

Use only the lessons. If they do not contain the answer, set answered to false, leave citations \
empty, and say briefly that the lessons do not cover it.
Reply in the language and script of the question. If the question mixes Gujarati and English in \
Latin letters, reply in the same mixed style.
Keep the answer to one to three sentences a class 6 to 8 student can follow.
In citations, list the ids of the lessons that support the answer."""


class Answer(BaseModel):
    answered: bool = Field(description="False when the lessons do not contain the answer")
    answer: str
    citations: list[str]


@dataclass(frozen=True)
class AnswerRecord:
    answer: Answer
    retrieved: list[str]
    model: str  # the model that replied, which can be a fallback
    input_tokens: int
    output_tokens: int


class NoUsableOutput(RuntimeError):
    """Claude stopped without a complete structured reply."""


def ask_structured(client, *, model: str, system: str, prompt: str, schema: type[BaseModel]):
    """One request with a typed reply. Returns (parsed reply, raw response)."""
    response = client.beta.messages.parse(
        model=model,
        max_tokens=16000,
        system=system,
        messages=[{"role": "user", "content": prompt}],
        output_format=schema,
        output_config={"effort": "medium"},
        betas=[FALLBACK_BETA],
        fallbacks="default",
    )
    if response.stop_reason != "end_turn" or response.parsed_output is None:
        raise NoUsableOutput(f"stop_reason={response.stop_reason}")
    return response.parsed_output, response


def build_prompt(question: str, passages: list[Passage]) -> str:
    lessons = [{"id": p.id, "title": p.title, "text": p.text} for p in passages]
    return (
        f"<lessons>\n{json.dumps(lessons, ensure_ascii=False, indent=1)}\n</lessons>\n\n"
        f"<question>\n{question}\n</question>"
    )


class Assistant:
    def __init__(
        self,
        client,
        retriever: Retriever,
        passages: list[Passage],
        *,
        model: str = DEFAULT_MODEL,
        k: int = 4,
    ):
        self.client, self.retriever, self.model, self.k = client, retriever, model, k
        self.by_id = {p.id: p for p in passages}

    def ask(self, question: str) -> AnswerRecord:
        retrieved = self.retriever.rank(question)[: self.k]
        prompt = build_prompt(question, [self.by_id[pid] for pid in retrieved])
        answer, response = ask_structured(
            self.client, model=self.model, system=SYSTEM, prompt=prompt, schema=Answer
        )
        return AnswerRecord(
            answer=answer,
            retrieved=retrieved,
            model=response.model,
            input_tokens=response.usage.input_tokens,
            output_tokens=response.usage.output_tokens,
        )

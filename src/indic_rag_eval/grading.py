"""Grade answers: code checks for what code can decide, a model for correctness."""

import re

from pydantic import BaseModel, Field

from .assistant import AnswerRecord, ask_structured
from .corpus import Question

_DEVANAGARI = re.compile(r"[\u0900-\u097F]")
_GUJARATI = re.compile(r"[\u0A80-\u0AFF]")
_LATIN = re.compile(r"[A-Za-z]")
_EXPECTED_SCRIPT = {"en": "latin", "mixed": "latin", "hi": "devanagari", "gu": "gujarati"}

GRADER_SYSTEM = """You grade a school assistant's answer against a reference answer.

Mark it correct when it states the key fact in the reference and nothing that contradicts it. \
Extra true detail is fine. Judge the meaning only: ignore language, script, spelling and style."""


class Verdict(BaseModel):
    reason: str = Field(description="One sentence")
    correct: bool


def main_script(text: str) -> str | None:
    counts = {
        "devanagari": len(_DEVANAGARI.findall(text)),
        "gujarati": len(_GUJARATI.findall(text)),
        "latin": len(_LATIN.findall(text)),
    }
    best = max(counts, key=counts.get)
    return best if counts[best] else None


def code_checks(question: Question, language: str, record: AnswerRecord) -> dict[str, bool]:
    answer = record.answer
    checks = {
        "answered_when_it_should": answer.answered == (question.gold_passage is not None),
        "right_script": main_script(answer.answer) == _EXPECTED_SCRIPT[language],
        # An id that was never retrieved is an invented source.
        "citations_real": set(answer.citations) <= set(record.retrieved),
    }
    if question.gold_passage is not None:
        checks["cites_the_right_lesson"] = question.gold_passage in answer.citations
    return checks


def grade_correctness(client, question: Question, answer: str, *, model: str) -> Verdict:
    prompt = (
        f"<question>\n{question.text['en']}\n</question>\n"
        f"<reference>\n{question.reference_answer}\n</reference>\n"
        f"<answer>\n{answer}\n</answer>"
    )
    verdict, _ = ask_structured(
        client, model=model, system=GRADER_SYSTEM, prompt=prompt, schema=Verdict
    )
    return verdict

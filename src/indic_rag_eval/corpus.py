"""Load the lessons, questions and glossary."""

import json
import os
from dataclasses import dataclass
from pathlib import Path

LANGUAGES = ("en", "hi", "gu", "mixed")


@dataclass(frozen=True)
class Passage:
    id: str
    topic: str
    title: str
    text: str


@dataclass(frozen=True)
class Question:
    id: str
    gold_passage: str | None  # None means the lessons do not contain the answer
    reference_answer: str | None
    text: dict[str, str]  # language -> question


def data_dir() -> Path:
    """The data folder: INDIC_RAG_DATA if set, otherwise the one in this repository."""
    override = os.environ.get("INDIC_RAG_DATA")
    return Path(override) if override else Path(__file__).resolve().parents[2] / "data"


def _read_jsonl(name: str) -> list[dict]:
    lines = (data_dir() / name).read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in lines if line.strip()]


def load_passages() -> list[Passage]:
    return [Passage(**row) for row in _read_jsonl("passages.jsonl")]


def load_questions() -> list[Question]:
    return [
        Question(
            id=row["id"],
            gold_passage=row["gold_passage"],
            reference_answer=row["reference_answer"],
            text={language: row[language] for language in LANGUAGES},
        )
        for row in _read_jsonl("questions.jsonl")
    ]


def load_glossary() -> dict[str, list[str]]:
    return json.loads((data_dir() / "glossary.json").read_text(encoding="utf-8"))

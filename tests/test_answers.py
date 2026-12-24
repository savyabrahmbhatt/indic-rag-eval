"""The Claude client is replaced by a stand-in, so these tests are free and offline."""

import json
from types import SimpleNamespace

import pytest

from indic_rag_eval.assistant import Answer, Assistant, NoUsableOutput
from indic_rag_eval.cli import answers_table, main, run_answers, write_label_sheet
from indic_rag_eval.corpus import load_glossary, load_passages, load_questions
from indic_rag_eval.grading import Verdict, code_checks
from indic_rag_eval.retrieval import GlossaryBM25

QUESTIONS = {q.id: q for q in load_questions()}
ICE = next(q for q in QUESTIONS.values() if q.gold_passage == "water-3")
NOT_COVERED = next(q for q in QUESTIONS.values() if q.gold_passage is None)


class FakeClaude:
    def __init__(self, answer: Answer | None, correct: bool = True, stop_reason="end_turn"):
        self.requests = []
        self.reply = {Answer: answer, Verdict: Verdict(reason="matches", correct=correct)}
        self.stop_reason = stop_reason
        self.beta = SimpleNamespace(messages=SimpleNamespace(parse=self.parse))

    def parse(self, **request):
        self.requests.append(request)
        return SimpleNamespace(
            parsed_output=self.reply[request["output_format"]],
            stop_reason=self.stop_reason,
            model=request["model"],
            usage=SimpleNamespace(input_tokens=100, output_tokens=20),
        )


def assistant(client) -> Assistant:
    passages = load_passages()
    return Assistant(client, GlossaryBM25(passages, load_glossary()), passages)


GOOD = Answer(answered=True, answer="બરફ પાણી કરતાં ઓછો ઘટ્ટ છે.", citations=["water-3"])


def test_good_gujarati_answer_passes_every_check():
    record = assistant(FakeClaude(GOOD)).ask(ICE.text["gu"])
    assert all(code_checks(ICE, "gu", record).values())


def test_only_retrieved_lessons_are_sent():
    client = FakeClaude(GOOD)
    record = assistant(client).ask(ICE.text["gu"])
    prompt = client.requests[0]["messages"][0]["content"]
    assert '"water-3"' in prompt
    assert len(record.retrieved) <= 4


def test_checks_catch_wrong_script_and_invented_source():
    bad = Answer(answered=True, answer="Ice is less dense.", citations=["water-99"])
    checks = code_checks(ICE, "gu", assistant(FakeClaude(bad)).ask(ICE.text["gu"]))
    assert not checks["right_script"]
    assert not checks["citations_real"]
    assert not checks["cites_the_right_lesson"]


def test_answering_an_uncovered_question_fails():
    record = assistant(FakeClaude(GOOD)).ask(NOT_COVERED.text["gu"])
    assert not code_checks(NOT_COVERED, "gu", record)["answered_when_it_should"]


def test_cut_off_reply_is_an_error():
    with pytest.raises(NoUsableOutput):
        assistant(FakeClaude(GOOD, stop_reason="max_tokens")).ask("ice")


def test_failed_requests_count_as_failures():
    rows = run_answers(assistant(FakeClaude(GOOD, stop_reason="refusal")), [ICE], ["gu"], 2, "g")
    assert [r["passed"] for r in rows] == [False, False]
    assert "| Gujarati | 0% | 0% |" in answers_table(rows)


def test_human_and_model_grades_are_compared(tmp_path, capsys):
    rows = run_answers(assistant(FakeClaude(GOOD)), [ICE], ["gu"], 1, "grader")
    (tmp_path / "answers.jsonl").write_text(json.dumps(rows[0]), encoding="utf-8")
    sheet = tmp_path / "human_labels.csv"
    write_label_sheet(rows, sheet)
    assert "matches" not in sheet.read_text(encoding="utf-8-sig")  # verdict stays hidden

    main(["agreement", "--out", str(tmp_path)])
    assert "No labels yet" in capsys.readouterr().out

    text = sheet.read_bytes().decode("utf-8-sig")
    sheet.write_bytes((text.rstrip("\r\n") + "y\r\n").encode("utf-8-sig"))
    main(["agreement", "--out", str(tmp_path)])
    assert "Gujarati: 100% agreement" in capsys.readouterr().out

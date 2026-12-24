"""Command line: indic-rag retrieval | ask | answers | agreement | serve"""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean

from .assistant import DEFAULT_MODEL, Assistant, NoUsableOutput
from .corpus import LANGUAGES, load_glossary, load_passages, load_questions
from .grading import code_checks, grade_correctness
from .retrieval import BM25, Dense, GlossaryBM25, Hybrid, Retriever
from .stats import bootstrap_interval, cohens_kappa, recall_at, reciprocal_rank

LANGUAGE_NAMES = {"en": "English", "hi": "Hindi", "gu": "Gujarati", "mixed": "Gujarati-English"}


def build_retrievers(dense: bool) -> dict[str, Retriever]:
    passages = load_passages()
    glossary = GlossaryBM25(passages, load_glossary())
    retrievers: dict[str, Retriever] = {"BM25": BM25(passages), "BM25 + glossary": glossary}
    if dense:
        embeddings = Dense(passages)
        retrievers["Dense"] = embeddings
        retrievers["Dense + glossary (RRF)"] = Hybrid([embeddings, glossary])
    return retrievers


def evaluate_retrieval(retrievers: dict[str, Retriever]) -> list[dict]:
    questions = [q for q in load_questions() if q.gold_passage]
    rows = []
    for name, retriever in retrievers.items():
        english: list[float] = []
        for language in LANGUAGES:  # English is first, so the others can be compared with it
            ranked = [(retriever.rank(q.text[language]), q.gold_passage) for q in questions]
            top1 = [recall_at(r, gold, 1) for r, gold in ranked]
            english = english or top1
            gap = [a - b for a, b in zip(top1, english, strict=True)]
            rows.append(
                {
                    "retriever": name,
                    "language": language,
                    "questions": len(questions),
                    "recall_at_1": mean(top1),
                    "recall_at_1_ci": bootstrap_interval(top1),
                    "gap_to_english": mean(gap),
                    "gap_ci": bootstrap_interval(gap),
                    "recall_at_4": mean(recall_at(r, gold, 4) for r, gold in ranked),
                    "mrr": mean(reciprocal_rank(r, gold) for r, gold in ranked),
                    "misses_at_4": [
                        q.id
                        for q, (r, gold) in zip(questions, ranked, strict=True)
                        if gold not in r[:4]
                    ],
                }
            )
    return rows


def retrieval_table(rows: list[dict]) -> str:
    lines = [
        "| Retriever | Language | Recall@1 (95% CI) | Gap to English (95% CI) | Recall@4 | MRR |",
        "|---|---|---|---|---|---|",
    ]
    for r in rows:
        low, high = r["recall_at_1_ci"]
        gap = "n/a"
        if r["language"] != "en":
            g_low, g_high = r["gap_ci"]
            gap = f"{r['gap_to_english']:+.0%} ({g_low:+.0%} to {g_high:+.0%})"
        lines.append(
            f"| {r['retriever']} | {LANGUAGE_NAMES[r['language']]} "
            f"| {r['recall_at_1']:.0%} ({low:.0%} to {high:.0%}) | {gap} "
            f"| {r['recall_at_4']:.0%} | {r['mrr']:.2f} |"
        )
    return "\n".join(lines) + "\n"


def cmd_retrieval(args) -> None:
    rows = evaluate_retrieval(build_retrievers(args.dense))
    table = retrieval_table(rows)
    print(table)
    name = "retrieval-dense" if args.dense else "retrieval"
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{name}.md").write_text(table, encoding="utf-8")
    (out / f"{name}.json").write_text(json.dumps(rows, indent=1) + "\n", encoding="utf-8")


def make_assistant(args) -> Assistant:
    import anthropic

    retrievers = build_retrievers(args.dense)
    retriever = retrievers["Dense + glossary (RRF)" if args.dense else "BM25 + glossary"]
    return Assistant(anthropic.Anthropic(), retriever, load_passages(), model=args.model)


def cmd_ask(args) -> None:
    record = make_assistant(args).ask(args.question)
    print(record.answer.answer)
    print("Sources:", ", ".join(record.answer.citations) or "none")


def run_answers(assistant: Assistant, questions, languages, trials: int, grader: str) -> list[dict]:
    """Every question in every language, several times. Failed requests are kept as failures."""
    rows = []
    for question in questions:
        for language in languages:
            for trial in range(1, trials + 1):
                row = {"question": question.id, "language": language, "trial": trial}
                try:
                    record = assistant.ask(question.text[language])
                    checks = code_checks(question, language, record)
                    row |= {
                        "answer": record.answer.answer,
                        "served_by": record.model,
                        "input_tokens": record.input_tokens,
                        "output_tokens": record.output_tokens,
                    }
                    if question.reference_answer and record.answer.answered:
                        verdict = grade_correctness(
                            assistant.client, question, record.answer.answer, model=grader
                        )
                        checks["correct"] = verdict.correct
                        row["grader_reason"] = verdict.reason
                    row |= {"checks": checks, "passed": all(checks.values())}
                except NoUsableOutput as error:
                    row |= {"error": str(error), "checks": {}, "passed": False}
                rows.append(row)
    return rows


def answers_table(rows: list[dict]) -> str:
    lines = [
        "| Language | Attempts passed | Questions where every attempt passed |",
        "|---|---|---|",
    ]
    for language in LANGUAGES:
        by_question = defaultdict(list)
        for r in rows:
            if r["language"] == language:
                by_question[r["question"]].append(r["passed"])
        if by_question:
            attempts = [p for group in by_question.values() for p in group]
            lines.append(
                f"| {LANGUAGE_NAMES[language]} | {mean(attempts):.0%} "
                f"| {mean(all(group) for group in by_question.values()):.0%} |"
            )
    return "\n".join(lines) + "\n"


def cmd_answers(args) -> None:
    questions = load_questions()[: args.limit]
    calls = len(questions) * len(LANGUAGES) * args.trials
    print(f"Up to {calls * 2} paid requests: {calls} answers, plus grading.")
    if not args.yes and input("Continue? [y/N] ").strip().lower() != "y":
        return
    rows = run_answers(make_assistant(args), questions, LANGUAGES, args.trials, args.grader)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "answers.jsonl").write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8"
    )
    (out / "answers.md").write_text(answers_table(rows), encoding="utf-8")
    write_label_sheet(rows, out / "human_labels.csv")
    print(answers_table(rows))


def write_label_sheet(rows: list[dict], path: Path) -> None:
    """A sheet for a person to fill in. It hides the grader's verdict, so it can't sway them."""
    references = {q.id: q for q in load_questions()}
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "question",
                "language",
                "trial",
                "question_text",
                "reference",
                "answer",
                "human_correct (y/n)",
            ]
        )
        for r in rows:
            if "correct" in r["checks"]:
                q = references[r["question"]]
                writer.writerow(
                    [
                        q.id,
                        r["language"],
                        r["trial"],
                        q.text[r["language"]],
                        q.reference_answer,
                        r["answer"],
                        "",
                    ]
                )


def cmd_agreement(args) -> None:
    out = Path(args.out)
    lines = (out / "answers.jsonl").read_text(encoding="utf-8").splitlines()
    rows = [json.loads(line) for line in lines]
    grader = {
        (r["question"], r["language"], str(r["trial"])): r["checks"]["correct"]
        for r in rows
        if "correct" in r["checks"]
    }
    pairs = defaultdict(list)
    with (out / "human_labels.csv").open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            label = row["human_correct (y/n)"].strip().lower()
            if label in ("y", "n"):
                key = (row["question"], row["language"], row["trial"])
                pairs[row["language"]].append((label == "y", grader[key]))
    if not pairs:
        print("No labels yet. Fill in the last column of human_labels.csv with y or n.")
        return
    for language, both in pairs.items():
        human, model = zip(*both, strict=True)
        same = mean(h == m for h, m in both)
        kappa = cohens_kappa(list(human), list(model))
        print(f"{LANGUAGE_NAMES[language]}: {same:.0%} agreement, kappa {kappa:.2f}, n={len(both)}")


def cmd_serve(args) -> None:
    from .mcp_server import main as serve

    serve()


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="indic-rag", description=__doc__)
    commands = parser.add_subparsers(required=True)

    def add(name: str, handler, help_text: str):
        command = commands.add_parser(name, help=help_text)
        command.set_defaults(handler=handler)
        return command

    retrieval = add("retrieval", cmd_retrieval, "measure retrieval (free, no API key)")
    ask = add("ask", cmd_ask, "ask one question with Claude")
    ask.add_argument("question")
    answers = add("answers", cmd_answers, "evaluate Claude's answers (paid)")
    answers.add_argument("--trials", type=int, default=3)
    answers.add_argument("--limit", type=int, help="only the first N questions")
    answers.add_argument("--grader", default=DEFAULT_MODEL)
    answers.add_argument("--yes", action="store_true", help="skip the cost question")
    agreement = add("agreement", cmd_agreement, "compare the model grader with human labels")
    add("serve", cmd_serve, "run the MCP server over stdio")

    for command in (retrieval, ask, answers):
        command.add_argument("--dense", action="store_true", help="add multilingual embeddings")
    for command in (ask, answers):
        command.add_argument("--model", default=DEFAULT_MODEL)
    for command in (retrieval, answers, agreement):
        command.add_argument("--out", default="results")

    args = parser.parse_args(argv)
    args.handler(args)

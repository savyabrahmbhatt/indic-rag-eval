from indic_rag_eval.corpus import LANGUAGES, load_glossary, load_passages, load_questions
from indic_rag_eval.grading import main_script


def test_every_answerable_question_points_to_a_real_lesson():
    ids = {p.id for p in load_passages()}
    for q in load_questions():
        assert q.gold_passage is None or q.gold_passage in ids
        assert (q.gold_passage is None) == (q.reference_answer is None)


def test_questions_are_in_the_script_they_claim():
    expected = {"en": "latin", "hi": "devanagari", "gu": "gujarati", "mixed": "latin"}
    for q in load_questions():
        for language in LANGUAGES:
            assert main_script(q.text[language]) == expected[language], (q.id, language)


def test_ids_are_unique():
    for items in (load_passages(), load_questions()):
        assert len({i.id for i in items}) == len(items)


def test_glossary_only_adds_words_that_exist_in_the_lessons():
    from indic_rag_eval.retrieval import tokenize

    vocabulary = {t for p in load_passages() for t in tokenize(f"{p.title} {p.text}")}
    missing = {e for english in load_glossary().values() for e in english} - vocabulary
    assert not missing

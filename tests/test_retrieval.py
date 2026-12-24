from indic_rag_eval.corpus import Passage, load_glossary, load_passages
from indic_rag_eval.retrieval import BM25, GlossaryBM25, Hybrid, tokenize

PASSAGES = [
    Passage("ice", "w", "Ice", "Ice floats on water"),
    Passage("sun", "s", "Sun", "The sun is a star"),
]


def test_tokenizer_keeps_indic_words_whole():
    assert tokenize("પાણી કેમ ઉકળે?") == ["પાણી", "કેમ", "ઉકળે"]
    assert tokenize("पानी क्यों उबलता है।") == ["पानी", "क्यों", "उबलता", "है"]


def test_bm25_finds_keywords_and_returns_nothing_without_a_match():
    bm25 = BM25(PASSAGES)
    assert bm25.rank("why does ice float") == ["ice"]
    assert bm25.rank("બરફ") == []


def test_glossary_bridges_languages_and_handles_endings():
    retriever = GlossaryBM25(PASSAGES, {"બરફ": ["ice"]})
    assert retriever.rank("બરફની") == ["ice"]


def test_glossary_matches_only_at_the_start_of_a_word():
    retriever = GlossaryBM25(PASSAGES, {"રફ": ["ice"]})
    assert retriever.rank("બરફ") == []


def test_real_lessons_in_gujarati():
    retriever = GlossaryBM25(load_passages(), load_glossary())
    assert retriever.rank("મેઘધનુષ ક્યારે દેખાય?")[0] == "light-2"


class Fixed:
    def __init__(self, ids):
        self.ids = ids

    def rank(self, query):
        return self.ids


def test_fusion_rewards_agreement():
    fused = Hybrid([Fixed(["a", "b", "c"]), Fixed(["b", "d"])]).rank("anything")
    assert fused[0] == "b"
    assert set(fused) == {"a", "b", "c", "d"}

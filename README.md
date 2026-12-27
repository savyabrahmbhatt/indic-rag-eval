# indic-rag-eval

[![CI](https://github.com/savyabrahmbhatt/indic-rag-eval/actions/workflows/ci.yml/badge.svg)](https://github.com/savyabrahmbhatt/indic-rag-eval/actions/workflows/ci.yml)
![Claude API](https://img.shields.io/badge/Claude-API-b4532a?logo=claude&logoColor=white)
![MCP server](https://img.shields.io/badge/MCP-server-0f766e?logo=modelcontextprotocol&logoColor=white)
![Python 3.11+](https://img.shields.io/badge/Python-3.11+-3776ab?logo=python&logoColor=white)
[![MIT licence](https://img.shields.io/badge/licence-MIT-555)](LICENSE)

**An evaluation suite for cross-lingual RAG: English documents, with queries in Hindi, Gujarati and code-mixed Gujarati-English.**

RAG benchmarks that use only English queries can hide a complete retrieval failure in other languages. This project asks each question four ways and measures where the pipeline breaks:

> **English:** Why does the temperature not rise while water is boiling?<br>
> **Hindi:** पानी उबलते समय उसका तापमान क्यों नहीं बढ़ता?<br>
> **Gujarati:** પાણી ઉકળતું હોય ત્યારે તેનું તાપમાન કેમ વધતું નથી?<br>
> **Gujarati-English:** Paani boil thatu hoy tyare temperature kem vadhtu nathi?

It compares lexical, query-expanded, dense and fused retrieval, reported with bootstrap confidence intervals. It also includes a [Claude](https://platform.claude.com/docs) assistant that cites its sources, an [MCP](https://modelcontextprotocol.io) server and an LLM-as-judge workflow that can be checked against human labels.

## Retrieval results

![Keyword search finds the right lesson first for 88% of English and 10% of Hindi and Gujarati questions; a glossary or multilingual embeddings raise both to 85% or more](docs/recall.svg)

BM25 recall@1 drops from 88% on English queries to 10% on Hindi and Gujarati, because the query and the corpus share almost no tokens. A 175-entry bilingual glossary used for query expansion, or multilingual dense embeddings, closes most of the gap.

| Retriever | English | Hindi | Gujarati | Gujarati-English |
|---|---|---|---|---|
| BM25 | 88% | 10% | 10% | 92% |
| BM25 + glossary | 88% | 90% | 85% | 92% |
| Embeddings (multilingual-e5-large) | 98% | 92% | 90% | 92% |
| Embeddings + glossary | 95% | 100% | 92% | 92% |

*Recall@1 on 40 questions. With so few, most 95% intervals span 10 to 20 points, so the last three rows are too close to rank. 100% means 40 out of 40, not a perfect system. [Full table with intervals](results/retrieval-dense.md).*

### Error analysis

- **English-only evaluation hides the failure.** The same retriever scores 88% or 10%, depending only on the query language.
- **Code-mixed queries survive on lexical overlap.** "Paani **boil** thatu hoy tyare **temperature**..." still contains the keywords. When the key word is Gujarati in Latin letters, as in "cycle ne **kaat** laagto" (rust), retrieval finds nothing.
- **Query expansion is competitive with dense retrieval here.** The glossary adds no model to the serving path. The embedding model is a 2.2 GB download, but nobody has to write or maintain a word list for it.
- **Glossary coverage is a hard ceiling.** "Why do we slip on a wet floor?" returns nothing in Hindi or Gujarati, because "slip" is not in it.
- **Prefix matching trades precision for morphology.** It handles inflected forms without a stemmer, but it over-matches: ઝડપથી ("quickly") matches ઝડપ ("speed"), so a question about a fast heartbeat finds the lesson on speed.

### Limits

- **Read the glossary result as a best case.** The glossary was written from the lessons before the questions, but by the same author, so it covers these topics better than it would cover real ones.
- **The data is small and synthetic.** The 40 lessons and 46 questions were drafted with AI help, and no native speaker has reviewed the translations yet. See the [data card](data/DATA_CARD.md).
- **Not measured yet:** Claude's answers. The code is here, tested with a stand-in client, but no scores are claimed until it is run.

## Run it

```bash
git clone https://github.com/savyabrahmbhatt/indic-rag-eval && cd indic-rag-eval
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"

indic-rag retrieval      # the two BM25 rows: free, offline, a few seconds
pytest
```

With Claude (paid):

```bash
ant auth login   # or set ANTHROPIC_API_KEY, ant CLI: https://platform.claude.com/docs/en/cli-sdks-libraries/cli/quickstart

indic-rag ask "બરફ પાણીની ઉપર કેમ રહે છે?"
indic-rag answers --limit 5 --trials 1    # start small; it shows the request count and asks first
```

The full table (downloads a 2.2 GB model, free):

```bash
pip install -e ".[dense]"
indic-rag retrieval --dense
```

## Use the lessons from Claude Code

From the repository folder, with the virtual environment active:

```bash
claude mcp add indic-lessons -- "$(which indic-rag)" serve
```

| Tool | What it does |
|---|---|
| `search_lessons(query, limit)` | Finds lessons from an English, Hindi or Gujarati query. Returns titles only, to keep context small. |
| `get_lesson(lesson_id)` | Returns one lesson in full. |

## How answers are graded

```mermaid
flowchart LR
    Q[Question in 4 languages] --> R[Retriever]
    R -->|top 4 lessons| C[Claude]
    C -->|answer + citations| K[Code checks]
    K --> M[Model grader]
    M --> H[Compared with human labels]
```

- **Code checks what code can decide:** the right script, no invented citations, the right lesson cited, and "the lessons don't cover this" for the 6 questions that have no answer.
- **A model grades correctness only,** against a reference answer.
- **The grader is itself tested.** `indic-rag answers` writes a sheet for a person to label without seeing the grader's verdict. `indic-rag agreement` then reports agreement and Cohen's kappa for each language.
- **Each question runs several times.** The report shows how often *every* attempt passed, because an assistant that is right two times out of three is not reliable.
- **Refused and cut-off replies count as failures.** Dropping them would inflate the score.

## Next

- [ ] Native-speaker review of all Hindi, Gujarati and mixed questions
- [ ] More questions, written by real teachers
- [ ] Answer scores for Claude in all four languages
- [ ] At least 100 human labels, to test whether the model grader can be trusted in Gujarati

[How the code works](docs/WALKTHROUGH.md) · [MIT licence](LICENSE)

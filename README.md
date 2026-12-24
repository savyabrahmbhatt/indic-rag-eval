# indic-rag-eval

**Does a RAG assistant still work when a teacher asks in Hindi, Gujarati, or the mixed Gujarati-English people actually type?**

Most RAG systems are tested in English only. This project asks the same question four ways and measures what breaks:

> **English:** Why does the temperature not rise while water is boiling?<br>
> **Hindi:** पानी उबलते समय उसका तापमान क्यों नहीं बढ़ता?<br>
> **Gujarati:** પાણી ઉકળતું હોય ત્યારે તેનું તાપમાન કેમ વધતું નથી?<br>
> **Gujarati-English:** Paani boil thatu hoy tyare temperature kem vadhtu nathi?

It includes the retrievers, a [Claude](https://platform.claude.com/docs) assistant that cites its sources, an [MCP](https://modelcontextprotocol.io) server, and an evaluation you can rerun with one command.

## Results so far

Keyword search over English lessons finds the right lesson first for 88% of English questions, and for only 10% of the same questions in Hindi or Gujarati. A 175-entry glossary closes most of that gap.

| Retriever | English | Hindi | Gujarati | Gujarati-English |
|---|---|---|---|---|
| BM25 | 88% | 10% | 10% | 92% |
| BM25 + glossary | 88% | 90% | 85% | 92% |

*Recall@1 on 40 questions. With so few, the 95% intervals are wide, about ±10 points. [Full table with intervals](results/retrieval.md).*

What I take from it:

- **English-only testing hides the failure.** The same system scores 88% or 10% depending on the language of the question.
- **Mixed questions survive because of the English nouns.** "Paani **boil** thatu hoy tyare **temperature**..." still contains the keywords. When the key word is Gujarati in Latin letters, as in "cycle ne **kaat** laagto" (rust), retrieval finds nothing.
- **The glossary fails on words it does not have.** "Why do we slip on a wet floor?" returns nothing in Hindi or Gujarati, because "slip" is not in it.
- **Prefix matching costs precision.** ઝડપથી ("quickly") matches ઝડપ ("speed"), so a question about a fast heartbeat finds the lesson on speed.

### Limits

- **Read the glossary result as a best case.** The glossary was written from the lessons before the questions, but by the same author, so it covers these topics better than it would cover real ones.
- **The data is small and synthetic.** The 40 lessons and 46 questions were drafted with AI help, and no native speaker has reviewed the translations yet. See the [data card](data/DATA_CARD.md).
- **Not measured yet:** Claude's answers, and multilingual embeddings. The code for both is here and the tests cover the answer pipeline with a stand-in client. No scores are claimed until they are run.

## Run it

```bash
git clone https://github.com/savyabrahmbhatt/indic-rag-eval && cd indic-rag-eval
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"

indic-rag retrieval      # the table above: free, offline, a few seconds
pytest
```

With Claude (paid):

```bash
ant auth login   # or set ANTHROPIC_API_KEY, ant CLI: https://platform.claude.com/docs/en/cli-sdks-libraries/cli/quickstart

indic-rag ask "બરફ પાણીની ઉપર કેમ રહે છે?"
indic-rag answers --limit 5 --trials 1    # start small; it shows the request count and asks first
```

With multilingual embeddings (downloads a 2.2 GB model):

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
- [ ] Multilingual embeddings, alone and combined with the glossary
- [ ] Answer scores for Claude in all four languages
- [ ] At least 100 human labels, to test whether the model grader can be trusted in Gujarati

[How the code works](docs/WALKTHROUGH.md) · [MIT licence](LICENSE)

# How the code works

Read the files in this order. Each part ends with questions worth being able to answer without looking.

## 1. `corpus.py`: the data

A question holds four versions of the same text and one `gold_passage`, the lesson that answers it. Because every language shares the same gold lesson, any difference in score comes from the language and not from the question.

- *Why keep questions that have no answer?*

## 2. `retrieval.py`: finding lessons

**Tokenizing.** Python's `\w` does not match Indic vowel signs, so a plain `\w+` cuts પાણી into pieces. `_TOKEN` adds the Devanagari and Gujarati ranges. It leaves out U+0964 and U+0965, the danda marks that end a Hindi sentence.

**BM25.** A lesson scores higher when it contains a query word often (`tf`), when the word is rare across lessons (`idf`), and when the lesson is short (`b`). `k1` limits how much repetition helps.

**Glossary.** Adds English words when a query word starts with a known stem.

**Dense.** Turns text into vectors, so sentences with similar meanings are close even in different languages.

**Hybrid.** Reciprocal rank fusion adds `1 / (60 + rank)` from each retriever. It uses ranks because BM25 scores and cosine similarities are on different scales.

- *Why does BM25 score 10% in Hindi and not 0%?* Look at which questions contain digits.
- *Why did mixed questions score as well as English?*
- *What would you try before a 2.2 GB embedding model, and when would the model be worth it?*

## 3. `stats.py`: how sure are we?

With 40 questions, one question is 2.5 points. The bootstrap redraws the 40 questions 10,000 times and reports the range the average falls in.

The gap to English is **paired**: it subtracts scores question by question, then takes the interval. A hard question is hard in both languages, so pairing cancels that noise.

Cohen's kappa corrects for luck. If 95% of answers are right, a grader that always says "correct" agrees 95% of the time and has learned nothing. Its kappa is 0.

- *The Hindi glossary score is 2 points above English. Is Hindi better?* Check whether the interval includes 0.

## 4. `assistant.py`: asking Claude

One request with a typed reply (`Answer`), so the code never parses free text. The lessons go in as JSON with their ids, and the model lists the ids it used. `NoUsableOutput` covers refusals and cut-off replies. `fallbacks="default"` lets the API retry a declined request on another model, so the record keeps the model that actually replied.

- *Why one request and not an agent?* The steps are fixed: retrieve, then answer.

## 5. `grading.py`: is the answer good?

Code checks come first because they are free and never vary. The model grader sees only the question, the reference and the answer.

- *Why should you not trust the model grader yet?*
- *What does `citations_real` catch that `cites_the_right_lesson` does not?*

## 6. `mcp_server.py`: tools for other clients

Two small tools. Search returns titles, and the client reads only what it needs. Errors say what to do next, because the reader is a model.

- *Why does an unknown id return an error and not an empty lesson?*

## Exercises

1. Correct the Hindi and Gujarati questions, set `reviewed_by`, and rerun. Which scores moved?
2. Add romanised Gujarati stems such as `kaat` to the glossary. Write new test questions first, so you are not fitting the old ones.
3. Run `--dense`. On which questions do the glossary and the embeddings disagree?
4. Label 100 answers and run `indic-rag agreement`. Is kappa lower in Gujarati than in English?

# Data card

| File | Contents |
|---|---|
| `passages.jsonl` | 40 short lessons in English: 10 topics of class 6 to 8 science and maths, 4 lessons each |
| `questions.jsonl` | 46 questions, each in English, Hindi, Gujarati and mixed Gujarati-English (Latin letters) |
| `glossary.json` | 175 Hindi and Gujarati word stems with the matching English words from the lessons |

**Source.** Everything was written for this project with the help of an AI model. Nothing is copied from a textbook. It is released under the repository's MIT licence.

**Review status.** `reviewed_by` is `null` on every question: no native speaker has checked the translations yet. Scores for Hindi, Gujarati and mixed questions are provisional until then.

**Questions with no answer.** Six questions have `gold_passage: null`, because the lessons do not answer them. Three are close to a real lesson (for example, the distance to the moon), which tests whether the assistant admits it does not know. They are left out of the retrieval scores.

**Order of writing.** Lessons first, then the glossary from the lessons, then the questions. The glossary was not changed to fix a missed question. Three English words that never appear in the lessons were removed from it after the first run; the scores did not change.

**Known bias.** The same author wrote all three files, so questions and lessons share vocabulary more than real teachers' questions would. Real questions would be a better test.

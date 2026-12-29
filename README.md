# ChatEase

**Answer your shoppers, day and night.**
 
ChatEase is a customer support chatbot for small online stores. It answers common questions, tracks live orders and hands the conversation to a person when needed. It was built as an individual project for a Natural Language Processing course by Muhammad Anayat Ullah (Student ID 9936).

- **Live app:** https://chatease-chatbot.vercel.app/
- **Demo store:** https://chatease-chatbot.vercel.app/shop

The store, its products, orders and policies are sample data.

## Try it

| Type this | What happens |
| --- | --- |
| `wher is my ordr` | Corrects the spelling and explains order tracking |
| `track order SE-123456 demo@example.com` | Shows the live order card |
| `can you repair my old bicycle` | Says it is unsure and suggests close questions |
| `tell me a joke` | Says it has no answer and offers a person |
| `I want to talk to a human` | Creates a simulated support ticket |

You can also place an order in the demo store and track it in the chat.

## How it works

1. Clean the text, mask order numbers and emails, and expand contractions.
2. Correct spelling with Damerau-Levenshtein distance.
3. Tokenize, remove stopwords and lemmatize with NLTK.
4. Compare the message with 360 stored phrasings using word TF-IDF, character TF-IDF and word vectors.
5. Classify it into one of 60 FAQs with logistic regression.
6. Combine the scores: 70% classifier, 30% retrieval. Then answer, suggest or decline, depending on confidence.

## Results

`python evaluate.py` prints every number below. The final test set (`data/test_set.json`) was written before version 2 was built and was not used for tuning.

| 100 test questions | Version 1 (TF-IDF only) | Version 2 (current) |
| --- | --- | --- |
| Precision | 78.6% | 83.3% |
| Recall | 13.8% | 50.0% |
| F1-score | 23.4% | 62.5% |
| Right FAQ ranked first | 50.0% | 67.5% |

Version 2 gives more wrong answers in total (8 against 3) because it answers many more questions. The full output is in `eval_results.txt`.

## Run it on your computer

You need Python 3.13.

```bash
python -m venv venv
venv\Scripts\activate          # Windows
# source venv/bin/activate     # macOS or Linux
pip install -r requirements.txt
uvicorn backend.main:app --reload
```

Open http://127.0.0.1:8000 for the chat and http://127.0.0.1:8000/shop for the store.

The admin page at `/admin` is off until you set the `ADMIN_KEY` environment variable. [DEPLOY.md](DEPLOY.md) explains how to publish on Vercel with a PostgreSQL database.

## Tests

```bash
python -m tests.test_orders
python -m tests.test_shop
python evaluate.py
```

## Project layout

```
nlp/        preprocessing, spelling correction, word vectors, answer engine
backend/    API, conversation logic, order tracking, database access
frontend/   chat page, demo store, admin page
data/       FAQs, development set, test set, word vectors
tests/      order and shop checks
```

## Limitations

- English only, with one fictional store.
- The test questions were written for this project and do not come from real shoppers.
- Handover tickets are simulated.
- Half of the unrelated test questions still get a suggestion or a wrong answer.

## Credits

Word vectors: a 30,000-word subset of spaCy's `en_core_web_md` 3.8.0 vectors, released by Explosion under CC0. Language data: NLTK (stopwords, Punkt, WordNet).

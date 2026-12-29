"""
nlp/engine.py
Answer engine of the ChatEase chatbot (version 2, hybrid).

message -> cleaning -> spelling correction -> lemmatization
        -> A. retrieval  : word TF-IDF + character TF-IDF + word-vector alignment,
                           compared with every FAQ phrasing (best phrasing wins)
        -> B. classifier : multinomial logistic regression, one class per FAQ, trained on
                           the 360 phrasings (TF-IDF features + sentence vector)
        -> confidence = CLASSIFIER_WEIGHT * B + (1 - CLASSIFIER_WEIGHT) * A
        -> optional context boost -> threshold + margin decision

The classifier is trained when the server starts (about one second), so there is no model
file that can go out of date when the FAQs are edited.
"""
import json
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix, hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from nlp.preprocessing import (clean_text, extract_entities, lemmatize_tokens,
                               remove_stopwords, stem_tokens, tokenize)
from nlp.semantic import SemanticIndex, WordVectors
from nlp.spelling import SpellCorrector

DATA_PATH = Path(__file__).resolve().parent.parent / "data" / "faqs.json"

# All values were chosen on data/eval_set.json (development set) with evaluate.py.
# data/test_set.json was never used for tuning.
WORD_WEIGHT = 0.3            # retrieval: word TF-IDF (1-2 grams)
CHAR_WEIGHT = 0.4            # retrieval: character TF-IDF (3-5 grams)
ALIGN_WEIGHT = 0.3           # retrieval: word-vector alignment
CLASSIFIER_WEIGHT = 0.7      # classifier probability vs retrieval score
SENTENCE_SCALE = 0.7         # size of the sentence vector next to the TF-IDF features
REGULARISATION_C = 20

HIGH_THRESHOLD = 0.28        # at or above: confident answer
LOW_THRESHOLD = 0.17         # below: fallback
MIN_MARGIN = 0.02            # top score must beat the runner-up by this much
CONTEXT_BOOST = 0.10         # follow-ups only: bonus for the last topic's category
CONTEXT_FLOOR = 0.08         # ...and only for FAQs that already score at least this


class FAQEngine:
    def __init__(self, faq_path=DATA_PATH, high=HIGH_THRESHOLD, low=LOW_THRESHOLD,
                 margin=MIN_MARGIN, context_boost=CONTEXT_BOOST,
                 context_floor=CONTEXT_FLOOR, mode="lemma",
                 classifier_weight=CLASSIFIER_WEIGHT, spelling=True, semantics=True):
        with open(faq_path, encoding="utf-8") as f:
            self.faqs = json.load(f)["faqs"]

        self.high, self.low, self.margin = high, low, margin
        self.context_boost, self.context_floor = context_boost, context_floor
        self.mode, self.classifier_weight = mode, classifier_weight
        self.spelling, self.semantics = spelling, semantics      # switches for the ablation

        self.index_of = {faq["id"]: i for i, faq in enumerate(self.faqs)}
        self.category_of = np.array([faq["category"] for faq in self.faqs])

        # One row per phrasing (question + variants), remembering its FAQ.
        phrases, owner = [], []
        for i, faq in enumerate(self.faqs):
            for text in [faq["question"]] + faq["variants"]:
                phrases.append(clean_text(text))
                owner.append(i)
        self.owner = np.array(owner)

        vectors = WordVectors()
        self.speller = SpellCorrector(Counter(w for p in phrases for w in p.split()),
                                      vectors.words())
        lemmas = [self._lemmas(p) for p in phrases]
        self.semantic = SemanticIndex(vectors, lemmas)

        self.word_vec = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)
        self.char_vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5),
                                        sublinear_tf=True)
        self.word_matrix = self.word_vec.fit_transform([self._terms(p) for p in phrases])
        self.char_matrix = self.char_vec.fit_transform(phrases)

        self.classifier = LogisticRegression(C=REGULARISATION_C, max_iter=2000)
        self.classifier.fit(
            self._features(self.word_matrix, self.char_matrix,
                           np.concatenate([self.semantic.sentence(t) for t in lemmas])),
            self.owner)

    # ------------------------------------------------------------ text -> features
    @staticmethod
    def _lemmas(cleaned):
        return lemmatize_tokens(remove_stopwords(tokenize(cleaned)))

    def _terms(self, cleaned):
        """The string that word TF-IDF sees (lemmas by default, stems for the comparison)."""
        tokens = remove_stopwords(tokenize(cleaned))
        return " ".join(stem_tokens(tokens) if self.mode == "stem" else lemmatize_tokens(tokens))

    def _features(self, word, char, sentence):
        scale = SENTENCE_SCALE if self.semantics else 0.0
        return hstack([word, char, csr_matrix(sentence * scale)]).tocsr()

    def normalise(self, query):
        """Cleaned, spelling-corrected text."""
        cleaned = clean_text(query)
        return self.speller.correct(cleaned) if self.spelling else cleaned

    # ------------------------------------------------------------ scoring
    def _faq_scores(self, query, context_id=None):
        """One confidence value per FAQ (0-1).
        If context_id is a known FAQ id, FAQs in its category that already show some
        similarity get a small bonus (used for follow-ups)."""
        text = self.normalise(query)
        lemmas = self._lemmas(text)
        word = self.word_vec.transform([self._terms(text)])
        char = self.char_vec.transform([text])

        # A. retrieval: similarity with every phrasing, best phrasing per FAQ
        word_sim = (word @ self.word_matrix.T).toarray()[0]       # rows are L2-normalised,
        char_sim = (char @ self.char_matrix.T).toarray()[0]       # so this is cosine similarity
        if self.semantics:
            phrase_scores = (WORD_WEIGHT * word_sim + CHAR_WEIGHT * char_sim
                             + ALIGN_WEIGHT * self.semantic.alignment(lemmas))
        else:
            phrase_scores = (WORD_WEIGHT * word_sim + CHAR_WEIGHT * char_sim) / (
                WORD_WEIGHT + CHAR_WEIGHT)
        retrieval = np.zeros(len(self.faqs))
        np.maximum.at(retrieval, self.owner, phrase_scores)

        # B. classifier: probability of every FAQ
        probability = self.classifier.predict_proba(
            self._features(word, char, self.semantic.sentence(lemmas)))[0]

        scores = (self.classifier_weight * probability
                  + (1 - self.classifier_weight) * retrieval)

        if context_id in self.index_of:
            category = self.category_of[self.index_of[context_id]]
            eligible = (self.category_of == category) & (scores >= self.context_floor)
            scores[eligible] += self.context_boost
            scores = np.minimum(scores, 1.0)
        return scores

    def _summary(self, idx, score):
        faq = self.faqs[idx]
        return {"id": faq["id"], "question": faq["question"],
                "category": faq["category"], "score": round(float(score), 3)}

    # ------------------------------------------------------------ main API
    def match(self, query, top_k=3, context_id=None):
        """
        Returns a dict with:
          status          : 'answer' | 'suggest' | 'fallback' | 'empty'
          confidence      : top score (0-1)
          answer          : FAQ answer text (status == 'answer' only)
          matched         : the best FAQ (id, question, category, score)
          suggestions     : other likely questions
          entities        : order ids / emails found in the message
          context_applied : True if a valid context_id was used for boosting
        """
        entities = extract_entities(query)
        result = {"status": "empty", "confidence": 0.0, "answer": None,
                  "matched": None, "suggestions": [], "entities": entities,
                  "context_applied": False}

        if not clean_text(query):
            return result

        scores = self._faq_scores(query, context_id)
        result["context_applied"] = context_id in self.index_of
        order = np.argsort(scores)[::-1]
        best, second = order[0], order[1]
        top = float(scores[best])
        gap = top - float(scores[second])

        result["confidence"] = round(top, 3)
        result["matched"] = self._summary(best, top)

        if top >= self.high and gap >= self.margin:
            result["status"] = "answer"
            result["answer"] = self.faqs[best]["answer"]
            # related: same category first, ranked by score
            same_cat = [i for i in order[1:]
                        if self.faqs[i]["category"] == self.faqs[best]["category"]]
            result["suggestions"] = [self._summary(i, scores[i])
                                     for i in same_cat[:top_k]]
        elif top >= self.low:
            result["status"] = "suggest"      # "Did you mean...?"
            result["suggestions"] = [self._summary(i, scores[i])
                                     for i in order[:top_k]]
        else:
            result["status"] = "fallback"
        return result

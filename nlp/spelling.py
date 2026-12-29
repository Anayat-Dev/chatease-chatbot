"""
nlp/spelling.py
Spelling correction for customer messages ("wher is my ordr" -> "where is my order").

A word is corrected only when it is NOT a known English word. The replacement is the
closest word used in the FAQ knowledge base (Damerau-Levenshtein distance: insert,
delete, substitute or swap two neighbouring letters). Ties go to the more frequent word.
"""


def edit_distance(a, b, limit=2):
    """Damerau-Levenshtein distance (optimal string alignment). Stops early above `limit`."""
    if abs(len(a) - len(b)) > limit:
        return limit + 1
    before, prev = None, list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cost = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb))
            if i > 1 and j > 1 and ca == b[j - 2] and a[i - 2] == cb:
                cost = min(cost, before[j - 2] + 1)
            cur.append(cost)
        if min(cur) > limit:
            return limit + 1
        before, prev = prev, cur
    return prev[-1]


class SpellCorrector:
    def __init__(self, domain_counts, known_words):
        """domain_counts: {word: frequency in the FAQ texts}; known_words: valid English words."""
        self.domain = {w: n for w, n in domain_counts.items() if len(w) >= 3 and w.isalpha()}
        self.known = set(known_words) | set(domain_counts)

    def correct_word(self, word):
        if len(word) < 4 or not word.isalpha() or word in self.known:
            return word
        limit = 1 if len(word) < 6 else 2
        best = min(
            ((edit_distance(word, w, limit), w[0] != word[0], -n, w)
             for w, n in self.domain.items() if abs(len(w) - len(word)) <= limit),
            default=None)
        return best[3] if best and best[0] <= limit else word

    def correct(self, cleaned_text):
        return " ".join(self.correct_word(w) for w in cleaned_text.split())

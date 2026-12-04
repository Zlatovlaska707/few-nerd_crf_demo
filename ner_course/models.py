from collections import Counter, defaultdict

from .core import normalize_bio, to_bio


class DictionaryBaseline:
    """Most frequent IO type per lowercased token, fitted on train only."""

    def fit(self, rows):
        counts = defaultdict(Counter)
        for row in rows:
            for token, tag in zip(row["tokens"], row["tags"]):
                counts[token.lower()]["O" if tag == "O" else tag[2:]] += 1
        self.lexicon = {token: count.most_common(1)[0][0] for token, count in counts.items()}
        return self

    def predict(self, rows):
        return [to_bio([self.lexicon.get(t.lower(), "O") for t in row["tokens"]]) for row in rows]


def predict_crf(model, x):
    return [normalize_bio(tags) for tags in model.predict(x)]

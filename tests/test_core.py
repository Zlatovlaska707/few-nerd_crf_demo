import unittest

from ner_course.core import features, normalize_bio, spans, to_bio, tokenize
from ner_course.models import DictionaryBaseline


class LabelTests(unittest.TestCase):
    def test_io_boundaries(self):
        self.assertEqual(to_bio(["O", "person", "person", "location", "O", "location"]),
                         ["O", "B-person", "I-person", "B-location", "O", "B-location"])

    def test_fine_type_and_orphan(self):
        tags = ["I-person-actor", "I-person-actor", "B-person-actor", "O"]
        self.assertEqual(normalize_bio(tags)[0], "B-person-actor")
        self.assertEqual(spans(tags), [(0, 2, "person-actor"), (2, 3, "person-actor")])

    def test_offsets(self):
        text = "New York, John's home."
        tokens, offsets = tokenize(text)
        self.assertEqual(tokens, [text[a:b] for a, b in offsets])
        self.assertEqual(tokens[:3], ["New", "York", ","])
        self.assertEqual(tokenize(""), ([], []))

    def test_features_no_labels(self):
        rows = features(["New", "York"])
        self.assertTrue(rows[0]["BOS"])
        self.assertTrue(rows[-1]["EOS"])
        self.assertEqual(rows[0]["1:lower"], "york")

    def test_baseline_unseen(self):
        model = DictionaryBaseline().fit([{"tokens": ["Alice"], "tags": ["B-person"]}])
        self.assertEqual(model.predict([{"tokens": ["ALICE", "unknown"]}]), [["B-person", "O"]])


if __name__ == "__main__":
    unittest.main()

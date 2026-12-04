import unittest
import json

from ner_course.metrics import evaluate


class EntityMetricTests(unittest.TestCase):
    def test_wrong_boundary_is_not_match(self):
        result = evaluate([["B-location", "I-location"]], [["B-location", "O"]])
        self.assertEqual(result["f1"], 0)
        self.assertEqual(result["token_accuracy"], .5)

    def test_fine_types_are_distinct(self):
        result = evaluate([["B-person-actor", "O", "B-person-politician"]],
                          [["B-person-politician", "O", "B-person-politician"]])
        self.assertEqual(result["f1"], .5)
        self.assertIn("person-actor", result["per_type"])

    def test_length_mismatch_is_error(self):
        with self.assertRaises(ValueError):
            evaluate([["O"]], [["O", "O"]])

    def test_report_is_json_serializable(self):
        result = evaluate([["B-person-actor"]], [["B-person-actor"]])
        restored = json.loads(json.dumps(result))
        self.assertEqual(restored["per_type"]["person-actor"]["support"], 1)


if __name__ == "__main__":
    unittest.main()

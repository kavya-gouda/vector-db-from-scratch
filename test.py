"""Test suite. Run with: python test.py"""

import tempfile
import unittest

import numpy as np

from corpus import DOCS, META
from vector_db import VectorDB

DB = VectorDB()
DB.add(DOCS, META)


class TestAdd(unittest.TestCase):
    def test_shapes_line_up(self):
        self.assertEqual(len(DB), 25)
        self.assertEqual(DB.vectors.shape, (25, DB.dim))
        self.assertEqual(DB.vectors.dtype, np.float32)

    def test_vectors_are_unit_length(self):
        np.testing.assert_allclose(np.linalg.norm(DB.vectors, axis=1), 1.0, atol=1e-5)

    def test_single_string_rejected(self):
        with self.assertRaises(TypeError):
            VectorDB.add(DB, "one document")

    def test_metadata_mismatch_rejected_and_nothing_added(self):
        db = VectorDB()
        with self.assertRaises(ValueError):
            db.add(["a", "b", "c"], [{"topic": "x"}])
        self.assertEqual(len(db), 0)
        self.assertEqual(db.vectors.shape[0], 0)

    def test_add_without_metadata(self):
        db = VectorDB()
        db.add(["hello world"])
        self.assertEqual(db.meta, [{}])

    def test_incremental_add(self):
        db = VectorDB()
        db.add(DOCS[:3], META[:3])
        db.add(DOCS[3:5], META[3:5])
        self.assertEqual(len(db), 5)
        self.assertEqual(db.vectors.shape[0], 5)


class TestSearch(unittest.TestCase):
    def test_semantic_match_without_shared_words(self):
        top = DB.search("why does my loaf taste sour", k=1)[0]
        self.assertEqual(top.meta["topic"], "food")

    def test_results_sorted_best_first(self):
        scores = [h.score for h in DB.search("superheroes", k=10)]
        self.assertEqual(scores, sorted(scores, reverse=True))

    def test_k_limits_results(self):
        self.assertEqual(len(DB.search("cell", k=3)), 3)
        self.assertEqual(len(DB.search("cell", k=1000)), 25)

    def test_filter_excludes_trap_document(self):
        q = "what keeps a cell supplied with energy?"
        self.assertIn("comics", {h.meta["topic"] for h in DB.search(q, k=4)})
        filtered = DB.search(q, k=4, where={"topic": "bio"})
        self.assertEqual({h.meta["topic"] for h in filtered}, {"bio"})

    def test_filter_narrower_than_k(self):
        self.assertEqual(len(DB.search("bread", k=5, where={"topic": "music"})), 1)

    def test_filter_with_no_match(self):
        self.assertEqual(DB.search("bread", k=5, where={"topic": "astrology"}), [])

    def test_empty_db(self):
        self.assertEqual(VectorDB().search("anything"), [])

    def test_bad_k(self):
        for bad in (0, -1, 2.5, True):
            with self.assertRaises(ValueError):
                DB.search("x", k=bad)

    def test_irrelevant_query_scores_low(self):
        relevant = DB.search("why does my loaf taste sour", k=1)[0].score
        irrelevant = DB.search("the best way to change a tyre", k=1)[0].score
        self.assertGreater(relevant, irrelevant + 0.2)


class TestPersistence(unittest.TestCase):
    def test_round_trip(self):
        with tempfile.TemporaryDirectory() as tmp:
            DB.save(tmp)
            reopened = VectorDB()
            reopened.load(tmp)
        self.assertEqual(len(reopened), len(DB))
        self.assertTrue(np.array_equal(reopened.vectors, DB.vectors))
        self.assertEqual(reopened.texts, DB.texts)
        self.assertEqual(reopened.meta, DB.meta)
        self.assertEqual(
            reopened.search("superheroes", k=1)[0].text,
            DB.search("superheroes", k=1)[0].text,
        )

    def test_load_rejects_different_model(self):
        with tempfile.TemporaryDirectory() as tmp:
            DB.save(tmp)
            other = VectorDB()
            other.model_name = "some/other-model"
            with self.assertRaises(ValueError):
                other.load(tmp)


if __name__ == "__main__":
    unittest.main(verbosity=2)

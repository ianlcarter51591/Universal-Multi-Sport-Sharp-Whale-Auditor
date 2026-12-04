"""Tests for persist.py (local file always; Gist merge-on-recover never overwrites saved history)."""
import tempfile
import unittest
from unittest.mock import patch

import pandas as pd

import persist

COLS = ["ID", "VAL"]


class TestPersist(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.p = patch.object(persist, "DATA_DIR", self.tmp.name)
        self.p.start()
        persist.cloud_store.configure("")            # no token: local mode

    def tearDown(self):
        self.p.stop()
        self.tmp.cleanup()

    def test_roundtrip_local(self):
        df = pd.DataFrame({"ID": ["a", "b"], "VAL": [1, 2]})
        persist.save("t.csv", df, ["ID"], COLS)
        back = persist.load("t.csv", COLS)
        self.assertEqual(list(back["ID"]), ["a", "b"])

    def test_load_missing_or_garbage_is_empty_with_columns(self):
        self.assertEqual(list(persist.load("nope.csv", COLS).columns), COLS)
        self.assertTrue(persist.parse("\x00\x01 not,a\ncsv", COLS).shape[1] == 2)
        self.assertTrue(persist.parse("", COLS).empty)

    def test_missing_columns_are_added(self):
        out = persist.parse("ID\na\n", COLS)
        self.assertEqual(list(out.columns), COLS)

    def test_recovered_saved_copy_is_merged_not_overwritten(self):
        mine = pd.DataFrame({"ID": ["b"], "VAL": [20]})
        saved = "ID,VAL\na,1\nb,2\n"
        calls = []

        def fake_save(name, text, local_path=None, force=False):
            calls.append(text)
            return saved if len(calls) == 1 else None         # first call: the gist already held data we never loaded

        with patch.object(persist.cloud_store, "save_text", side_effect=fake_save):
            merged = persist.save("t.csv", mine, ["ID"], COLS, True)
        self.assertEqual(len(calls), 2)
        self.assertEqual(dict(zip(merged["ID"], merged["VAL"])), {"a": 1, "b": 20})     # current row wins, old row kept
        self.assertIn("a,1", calls[1])

    def test_storage_errors_never_raise(self):
        df = pd.DataFrame({"ID": ["a"], "VAL": [1]})
        with patch.object(persist.cloud_store, "save_text", side_effect=RuntimeError("boom")):
            self.assertEqual(len(persist.save("t.csv", df, ["ID"], COLS)), 1)
        with patch.object(persist.cloud_store, "load_text", side_effect=RuntimeError("boom")):
            self.assertTrue(persist.load("t.csv", COLS).empty)


if __name__ == "__main__":
    unittest.main()

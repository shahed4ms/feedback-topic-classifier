from pathlib import Path
import subprocess
import sys
import unittest

ROOT = Path(__file__).resolve().parent


class ClassifierTests(unittest.TestCase):
    def classify(self, message):
        return subprocess.check_output(
            [sys.executable, str(ROOT / "classify.py"), str(ROOT / "demo.csv"), message],
            text=True,
        ).strip()

    def test_recognizes_both_topics(self):
        self.assertEqual(self.classify("Where is my parcel?"), "delivery")
        self.assertEqual(self.classify("Refund my payment"), "billing")

    def test_unknown_vocabulary_goes_to_manual_review(self):
        self.assertEqual(self.classify("Great website!"), "review (no known words)")

    def test_tie_goes_to_manual_review(self):
        self.assertEqual(self.classify("invoice tracking"), "review (tied scores)")

import json
import os
import unittest

import src
from extraction.Moore import Moore
from src import TargetMachines
from tests.helpers import MooreNetwork, canonical, equivalent, quiet_extract

TARGETS = ["parity", "parity_dfa", "parity_char_pred", "ones", "ones_char_pred", "first", "first_char_pred",
           "dyck_1", "dyck_1_char_pred", "dyck_2", "grid_2", "grid_3", "grid_3_char_pred"]
STARTING_EXAMPLES = ["", "0", "1", "01", "10"]
REFERENCE = os.path.join(os.path.dirname(__file__), "reference_machines.json")


class TestMoore(unittest.TestCase):
    def setUp(self):
        self.mod3 = Moore.initialize_static(alphabet=["0", "1"], Q=["a", "b", "c"], q0="a",
                                            delta={"a": {"0": "a", "1": "b"}, "b": {"0": "b", "1": "c"}, "c": {"0": "c", "1": "a"}},
                                            X={"a": 1, "b": 0, "c": 0})

    def test_classify_word(self):
        self.assertEqual(self.mod3.classify_word(""), 1)
        self.assertEqual(self.mod3.classify_word("0110"), 0)
        self.assertEqual(self.mod3.classify_word("10101"), 1)

    def test_label_word(self):
        self.assertEqual(self.mod3.label_word("111"), [0, 0, 1])

    def test_minimal_diverging_suffix(self):
        self.assertEqual(self.mod3.minimal_diverging_suffix("a", "b"), "")
        self.assertEqual(self.mod3.minimal_diverging_suffix("b", "c"), "1")
        self.assertIsNone(self.mod3.minimal_diverging_suffix("b", "b"))


class TestExtractionFromTargetMachines(unittest.TestCase):
    def test_extracts_target_machines(self):
        for name in TARGETS:
            for starting_examples in [None, STARTING_EXAMPLES]:
                with self.subTest(target=name, starting_examples=starting_examples):
                    target = getattr(TargetMachines, name)
                    moore = quiet_extract(MooreNetwork(target), starting_examples=starting_examples)
                    self.assertTrue(equivalent(moore, target))
                    self.assertEqual(len(moore.Q), len(canonical(target)))


class TestExtractionFromTransformers(unittest.TestCase):
    def test_matches_reference(self):
        import torch
        with open(REFERENCE) as f:
            reference = json.load(f)
        for path, expected in reference.items():
            with self.subTest(model=path):
                if not os.path.exists(path):
                    self.skipTest(f"{path} not available")
                model = torch.load(path, map_location="cpu")
                model.to("cpu")
                moore = quiet_extract(model, starting_examples=STARTING_EXAMPLES)
                self.assertEqual(canonical(moore), expected["machine"])
                if expected["target"] is not None:
                    self.assertTrue(equivalent(moore, getattr(TargetMachines, expected["target"])))


if __name__ == "__main__":
    unittest.main()

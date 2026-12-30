import json
import unittest
from pathlib import Path

import numpy as np
import torch

from expanded_study import summarize
from study import SharedFieldNet


class SummaryTests(unittest.TestCase):
    def test_accuracy_and_paired_interval(self):
        labels = np.zeros(5, dtype=int)
        subjects = np.array([10, 10, 10, 20, 20])
        predictions = np.zeros((2, 3, 1, 5), dtype=int)
        predictions[:, 0, 0, :3] = 1
        predictions[:, 2] = predictions[:, 1]
        result = summarize(predictions, labels, subjects, replicates=100, seed=7)
        self.assertAlmostEqual(result["mean_accuracy"][0][0], 0.4)
        self.assertAlmostEqual(result["difference_vs_euler8"][0][0], -0.6)
        self.assertEqual(result["subject_window_counts"], [3, 2])
        self.assertEqual(result["subject_mean_accuracy"][0][0], [0.0, 1.0])
        self.assertEqual(result["difference_ci95"][0][2][0], 0.0)
        self.assertEqual(result["difference_ci95"][1][2][0], 0.0)
        self.assertEqual(result, summarize(predictions, labels, subjects, replicates=100, seed=7))

    def test_rejects_misaligned_inputs(self):
        with self.assertRaises(ValueError):
            summarize(np.zeros((1, 3, 1, 2)), np.zeros(3), np.zeros(3))


class IntegrationTests(unittest.TestCase):
    def test_field_evaluation_counts_and_validation(self):
        x = torch.zeros((2, 3))
        for method, steps, expected in (("euler", 4, 4), ("euler", 8, 8), ("heun", 4, 8)):
            model = SharedFieldNet(3, steps, method)
            calls = []
            hook = model.field.register_forward_hook(lambda *_: calls.append(1))
            self.assertEqual(model(x).shape, (2, 6))
            hook.remove()
            self.assertEqual(len(calls), expected)
        with self.assertRaises(ValueError):
            SharedFieldNet(3, 0, "euler")
        with self.assertRaises(ValueError):
            SharedFieldNet(3, 4, "invalid")

    def test_published_predictions_match_report(self):
        root = Path(__file__).parent / "results" / "08-multiseed"
        report = json.loads((root / "summary.json").read_text())
        with np.load(root / "predictions.npz", allow_pickle=False) as data:
            accuracy = (data["predictions"] == data["labels"]).mean(axis=-1)
            np.testing.assert_allclose(accuracy, report["summary"]["accuracy_by_seed"])
            self.assertEqual(sorted(np.unique(data["subjects"]).tolist()), report["subjects"]["test"])


if __name__ == "__main__":
    unittest.main()

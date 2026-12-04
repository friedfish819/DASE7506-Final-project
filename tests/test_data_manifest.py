from __future__ import annotations

import json
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "configs" / "data_splits.json"


class DataManifestTests(unittest.TestCase):
    data: dict

    @classmethod
    def setUpClass(cls) -> None:
        cls.data = json.loads(MANIFEST.read_text(encoding="utf-8"))

    def test_counts_are_positive(self) -> None:
        for split in self.data["splits"].values():
            self.assertGreater(split["count"], 0)

    def test_object_count_distribution_sums_to_one(self) -> None:
        distribution = self.data["scene_distribution"]["object_count"]
        self.assertAlmostEqual(sum(distribution.values()), 1.0)

    def test_seeds_are_unique(self) -> None:
        seeds = list(self.data["seed_policy"].values())
        self.assertEqual(len(seeds), len(set(seeds)))

    def test_test_inputs_and_targets_are_separate(self) -> None:
        for name in ("id_test", "compositional"):
            split = self.data["splits"][name]
            self.assertNotEqual(split["inputs"], split["targets"])
            self.assertTrue(split["inputs"].endswith(".inputs.jsonl"))
            self.assertTrue(split["targets"].endswith(".targets.jsonl"))

    def test_same_split_training_records_are_allowed(self) -> None:
        for name in ("train", "validation"):
            split = self.data["splits"][name]
            self.assertEqual(split["inputs"], split["targets"])

    def test_target_leakage_fields_are_forbidden(self) -> None:
        forbidden = set(self.data["record_contract"]["forbidden_inference_fields"])
        self.assertIn("program", forbidden)
        self.assertIn("target_svg", forbidden)
        self.assertIn("oracle_score", forbidden)


if __name__ == "__main__":
    unittest.main()

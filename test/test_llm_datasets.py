from __future__ import annotations

import json
import unittest
from pathlib import Path


class DatasetShapeTests(unittest.TestCase):
    def test_names_dataset_shape(self) -> None:
        path = Path(__file__).resolve().parents[1] / "data" / "llm_fake_names_v1.json"
        payload = json.loads(path.read_text())
        self.assertEqual(payload["version"], "fake-names-v1")
        self.assertGreaterEqual(len(payload["entries"]), 200)

    def test_persona_dataset_shape(self) -> None:
        path = Path(__file__).resolve().parents[1] / "data" / "llm_persona_cards_v1.json"
        payload = json.loads(path.read_text())
        self.assertEqual(payload["version"], "persona-cards-v2")
        self.assertGreaterEqual(len(payload["entries"]), 200)


if __name__ == "__main__":
    unittest.main()

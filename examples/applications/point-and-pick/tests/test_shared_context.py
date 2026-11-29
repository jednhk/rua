"""The shared context: by-angle listing, per-source replacement, colour-aware lookup."""

import tempfile
import time
import unittest
from pathlib import Path
from typing import Any, cast

from point_and_pick.shared_context import ContextItem, SharedContext


class SharedContextTest(unittest.TestCase):
    def test_sources_replace_their_own_entries_and_persist(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "context.json"
            shared = SharedContext(path=path)
            now = time.time()
            shared.update("wrist", [ContextItem("red tape roll", 0.4, "wrist", now)])
            shared.update("scene", [ContextItem("white tape roll", 41.0, "scene", now)])
            shared.update("wrist", [ContextItem("blue block", -38.0, "wrist", now)])
            labels = sorted(i.label for i in SharedContext.load(path).items)
            self.assertEqual(labels, ["blue block", "white tape roll"])

    def test_lookup_is_colour_aware_and_by_angle_groups(self) -> None:
        now = time.time()
        shared = SharedContext(
            [
                ContextItem("white tape roll", 41.0, "wrist", now),
                ContextItem("red tape roll", 0.4, "wrist", now),
                ContextItem("red marker", 0.2, "wrist", now),
            ],
            path=Path(tempfile.mkdtemp()) / "c.json",
        )
        found = shared.find("red tape roll on the checkerboard paper")
        self.assertIsNotNone(found)
        assert found is not None
        self.assertEqual(found.label, "red tape roll")
        self.assertIsNone(shared.find("green bottle"))
        angles = cast(dict[str, Any], shared.by_angle()["wrist"])["angles_deg"]
        self.assertEqual(angles["+0"], ["red marker", "red tape roll"])
        self.assertEqual(angles["+41"], ["white tape roll"])


if __name__ == "__main__":
    unittest.main()

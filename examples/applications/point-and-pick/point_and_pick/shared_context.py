"""What is around the robot, by base angle: the context both agents share.

Everything is keyed by one number, the base angle in degrees (+ = the
robot's left): the shoulder-pan turn at the observe pose that brings the item
to the centre of the wrist camera's image. The wrist camera fills it from the
observe-pose sweep; the scene camera fills it from its own view (each item's
table position converted to the same angle through the arm model and the
wrist camera's calibration). So "go to the observe pose and turn to angle X"
means the same thing whichever camera saw the item.

Each source's entries are replaced as a whole when it looks again, so an item
that left the table disappears from that source. Saved to
runs/shared_context.json after every update and loaded at start.
"""

import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Literal

from point_and_pick.skills.arm import same_thing

CONTEXT_FILE = Path(__file__).resolve().parents[1] / "runs" / "shared_context.json"
Source = Literal["wrist", "scene"]


def context_file_for(mode: str, robot_name: str | None = None) -> Path:
    """Keep simulator, real-arm, and multi-robot workspace memories in separate files."""
    if mode == "real" and not robot_name:
        return CONTEXT_FILE
    safe_mode = "".join(c if c.isalnum() or c in ("-", "_") else "_" for c in mode)
    if not robot_name:
        return CONTEXT_FILE.with_name(f"shared_context_{safe_mode}.json")
    safe_name = "".join(
        c if c.isalnum() or c in ("-", "_") else "_" for c in robot_name
    )
    return CONTEXT_FILE.with_name(f"shared_context_{safe_mode}_{safe_name}.json")


@dataclass(frozen=True)
class ContextItem:
    label: str
    angle_deg: float
    """Base turn at the observe pose that centres it in the wrist image."""
    source: Source
    seen_unix_s: float
    table_mm: list[int] | None = None
    """Rough position on the table, if the camera could place it."""


@dataclass
class SharedContext:
    items: list[ContextItem] = field(default_factory=list)
    path: Path = CONTEXT_FILE

    @classmethod
    def load(cls, path: Path = CONTEXT_FILE) -> "SharedContext":
        if not path.exists():
            return cls(path=path)
        data = json.loads(path.read_text())
        return cls([ContextItem(**entry) for entry in data.get("items", [])], path)

    def save(self) -> None:
        self.path.parent.mkdir(exist_ok=True)
        self.path.write_text(
            json.dumps({"items": [asdict(i) for i in self.items]}, indent=1)
        )

    def update(self, source: Source, items: list[ContextItem]) -> None:
        """Replace everything `source` reported before with `items`."""
        self.items = [i for i in self.items if i.source != source] + items
        self.save()

    def clear(self) -> None:
        """Forget all remembered items for this context file."""
        self.items = []
        self.save()

    def age_s(self, source: Source) -> float | None:
        """Seconds since `source` last reported anything, or None."""
        times = [i.seen_unix_s for i in self.items if i.source == source]
        return None if not times else time.time() - max(times)

    def find(self, description: str) -> ContextItem | None:
        """The newest entry that is `description` (colour-aware); the wrist
        camera's wins a tie, since it is the one that picks."""
        matches = [i for i in self.items if same_thing(i.label, description)]
        if not matches:
            return None
        return max(matches, key=lambda i: (i.seen_unix_s, i.source == "wrist"))

    def by_angle(self) -> dict[str, object]:
        """{angle: [labels]} per source, for the agents to read."""
        now = time.time()
        out: dict[str, object] = {}
        for source in ("wrist", "scene"):
            entries = sorted(
                (i for i in self.items if i.source == source), key=lambda i: i.angle_deg
            )
            if not entries:
                continue
            grouped: dict[str, list[str]] = {}
            for item in entries:
                grouped.setdefault(f"{item.angle_deg:+.0f}", []).append(item.label)
            age = self.age_s(source)  # type: ignore[arg-type]
            out[source] = {
                "angles_deg": grouped,
                "seen_s_ago": None if age is None else round(age),
            }
        out["always"] = [
            'table: put things down on it with a drop to target "table" (the '
            "spot straight ahead of the view; angle_deg turns there first)"
        ]
        out["now_unix_s"] = round(now)
        return out

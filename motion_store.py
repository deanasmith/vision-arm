from __future__ import annotations

import json
from pathlib import Path
from typing import Any


class MotionStore:
    """Manages saved motion JSON files inside the motions/ directory."""

    def __init__(self, motions_dir: str | Path = "motions"): # accepts either string or Path obj 
        # 
        self.dir = Path(motions_dir)
        self.dir.mkdir(parents=True, exist_ok=True)

    def default_save_path(self, filename: str = "my_custom_motion.json") -> str:
        """Default path for the Save dialog inside motions/."""
        return str(self.dir / filename)

    def list_motions(self) -> list[Path]:
        """Return sorted Paths for all .json files in motions/."""
        return sorted(self.dir.glob("*.json")) # alphabetical order

    def load(self, filepath: str | Path) -> list[dict[str, Any]]:
        """Load recorded frames from a motion JSON file."""
        return json.loads(Path(filepath).read_text(encoding="utf-8"))

    def delete(self, filepath: str | Path) -> bool:
        """Delete a motion JSON file if it exists. Returns True if deleted."""
        path = Path(filepath)
        if path.exists():
            path.unlink() # Deletes file from the disk
            return True
        return False
"""Starting harness and public return fields for a new AppWorld campaign."""

from pathlib import Path


RESOURCES = Path(__file__).resolve().with_name("resources")
DEFAULT_VERSION = RESOURCES / "action_loop"
DEFAULT_RETURNS = RESOURCES / "public_returns.json"
DEFAULT_HISTORY = None

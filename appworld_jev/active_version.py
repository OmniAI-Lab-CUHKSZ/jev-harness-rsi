"""Starting harness and public return fields for a new AppWorld campaign."""

from pathlib import Path


RESOURCES = Path(__file__).resolve().with_name("resources")
DEFAULT_VERSION = RESOURCES / "b01_efficiency_4"
DEFAULT_RETURNS = RESOURCES / "public_returns.json"
DEFAULT_HISTORY = None

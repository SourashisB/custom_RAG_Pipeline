import json
from typing import Any


def pretty_json(obj: Any) -> str:
    """Convenience helper for readable JSON strings."""
    return json.dumps(obj, indent=2, ensure_ascii=False, sort_keys=True)
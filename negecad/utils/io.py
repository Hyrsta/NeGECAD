"""File helpers shared by the caches and the run manifests."""

import json
import os
from datetime import datetime, timezone


def utc_timestamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def write_json_atomic(path: str, payload: dict, sort_keys: bool = True) -> None:
    """Write JSON through a temporary file, so a concurrent reader never sees a partial file."""
    tmp = f"{path}.{os.getpid()}.tmp"
    with open(tmp, "w") as f:
        json.dump(payload, f, sort_keys=sort_keys, indent=2)
    os.replace(tmp, path)

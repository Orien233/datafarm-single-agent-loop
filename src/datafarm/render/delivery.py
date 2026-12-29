"""Simulation-native delivery verification delegating to task-level contract checks."""
from __future__ import annotations

import json
from pathlib import Path

from datafarm.kernel.binding import require
from datafarm.task.contract import verify_input
from datafarm.task.white_delivery import verify_white_delivery


def verify_delivery(root: Path) -> dict:
    root = root.resolve()
    lock = verify_input(root)
    delivery = json.loads((root / "delivery.json").read_text(encoding="utf-8"))
    require(delivery.get("schema") == "datafarm.white-delivery/1", "invalid delivery schema")
    return verify_white_delivery(root, lock, delivery)

#!/usr/bin/env python3
"""Thin CLI launcher for the Codex Single-Agent Loop and Host Subagent Gates."""
from __future__ import annotations

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from datafarm.entry.loop_cli import main


if __name__ == "__main__":
    raise SystemExit(main())

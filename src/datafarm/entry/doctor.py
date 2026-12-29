"""Check installation prerequisites without API or GPU calls."""
from __future__ import annotations

import json
from pathlib import Path
import sys

from datafarm.config import expand, load_bindings, source_root

PROFILES = ("core", "native-mujoco", "isaac-lab", "isaac-rtx")


def doctor(root: Path, profile: str, level: int | None = None) -> dict:
    if profile not in PROFILES:
        raise ValueError(f"unsupported profile: {profile!r}; expected one of {PROFILES}")
    if profile in ("native-mujoco", "isaac-lab", "isaac-rtx") or level is not None:
        from datafarm.entry.reproduction_environment import probe_environment
        return probe_environment(root, profile, 1 if level is None else level)
    bindings = load_bindings(root)
    checks = []

    def check(name, passed, detail):
        checks.append({"name": name, "passed": bool(passed), "detail": "ok" if passed else detail})

    check("python", sys.version_info >= (3, 11), "Python >= 3.11 required")
    for name in ("configs", "tools", "src"):
        check(name, (root / name).is_dir(), f"missing {name}/: run from a complete source checkout")
    manifest = root / "configs/external-assets.json"
    if manifest.is_file():
        from datafarm.kernel.binding import sha256_file
        for entry in json.loads(manifest.read_text(encoding="utf-8"))["files"]:
            if profile not in entry["profiles"]:
                continue
            path = Path(expand(entry["path"], bindings))
            passed = path.is_file() and sha256_file(path) == entry["sha256"]
            check("asset:" + entry["name"], passed, "exact file required: " + str(path))
    return {"schema": "datafarm.release-doctor/1", "profile": profile,
            "passed": all(c["passed"] for c in checks), "checks": checks,
            "scope": "installation prerequisites only; not scientific or production qualification"}


def add_parsers(subparsers) -> None:
    doc = subparsers.add_parser("doctor", help="check installation prerequisites without API/GPU calls")
    doc.add_argument("--workspace", type=Path, default=None, help="default: this checkout")
    doc.add_argument("--profile", choices=PROFILES, default="core")
    doc.add_argument("--level", type=int, choices=(0, 1, 2), default=None,
                     help="opt-in reproduction L0-L2 checks; core without level preserves core checks")


def handle(args) -> int:
    result = doctor((args.workspace or source_root()).resolve(), args.profile, getattr(args, "level", None))
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return 0 if result["passed"] else 2

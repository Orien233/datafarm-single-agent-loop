"""可移植的运行时绑定。值是路径，绝不是凭据本身。"""
from __future__ import annotations

import json
import os
from pathlib import Path
import re
import sys

TOKEN = re.compile(r"\$\{([A-Z][A-Z0-9_]*)\}")


def source_root() -> Path:
    return Path(__file__).resolve().parents[2]


def defaults(workspace: Path) -> dict[str, str]:
    w = str(workspace.resolve())
    return {
        "WORKSPACE": w,
        "GPU_SCHEDULER": w + "/external/gpu-scheduler",
        "DATASETS": w + "/data/datasets",
        "MODELS": w + "/external/models",
        "EXTERNAL": w + "/external",
        "ISAAC_PYTHON": w + "/environments/isaac/bin/python",
        "ISAAC_KIT": w + "/environments/isaac/lib/python3.11/site-packages/isaacsim/kit",
        "ISAAC_ENV": w + "/environments/isaac",
        "ANALYSIS_PYTHON": sys.executable,
        "ANALYSIS_ENV": sys.prefix,
        "AGENT_CREDENTIALS": w + "/secrets/agent.env",
        "EPISODES": w + "/data/episodes",
    }


def expand(value, bindings: dict[str, str]):
    if isinstance(value, str):
        def replace(match):
            key = match[1]
            if key not in bindings:
                raise ValueError(f"missing runtime binding: {key}")
            return str(bindings[key])
        result = TOKEN.sub(replace, value)
        if TOKEN.search(result):
            raise ValueError("nested runtime bindings are not supported")
        return result
    if isinstance(value, list):
        return [expand(item, bindings) for item in value]
    if isinstance(value, dict):
        return {expand(key, bindings): expand(item, bindings) for key, item in value.items()}
    return value


def explicit_bindings(workspace: Path | None = None) -> dict[str, str]:
    """仅取运行时绑定文件中的条目，不含默认值或环境变量覆盖。"""
    root = workspace or Path(os.environ.get("DATAFARM_WORKSPACE", source_root()))
    path = Path(os.environ.get("DATAFARM_BINDINGS", root / "bindings.json"))
    if not path.is_file():
        return {}
    supplied = json.loads(path.read_text())
    if not isinstance(supplied, dict) or any(not isinstance(v, str) for v in supplied.values()):
        raise ValueError("bindings must be an object of path strings")
    return supplied


def load_bindings(workspace: Path | None = None) -> dict[str, str]:
    root = workspace or Path(os.environ.get("DATAFARM_WORKSPACE", source_root()))
    values = defaults(root)
    supplied = explicit_bindings(root)
    unknown = set(supplied) - set(values)
    if unknown:
        raise ValueError(f"unknown runtime bindings: {sorted(unknown)}")
    values.update(supplied)
    values.update({key: os.environ["DATAFARM_" + key] for key in values if "DATAFARM_" + key in os.environ})
    return values


def runtime_path(template: str) -> str:
    return expand(template, load_bindings())

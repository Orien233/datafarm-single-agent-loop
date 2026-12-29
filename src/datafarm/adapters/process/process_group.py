"""Cross-platform process-group termination helper."""
from __future__ import annotations

import os
import signal
import subprocess
from typing import Any


def terminate_process_group(proc: subprocess.Popen[Any], *, grace_s: float = 2.0) -> None:
    """Terminate a child process and its entire session/process group cleanly."""
    if proc.poll() is not None:
        return
    if os.name == "nt":
        proc.terminate()
        try:
            proc.wait(timeout=grace_s)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
        return
    try:
        os.killpg(proc.pid, signal.SIGTERM)
    except ProcessLookupError:
        proc.wait()
        return
    except AttributeError:
        proc.terminate()
    try:
        proc.wait(timeout=grace_s)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        except AttributeError:
            proc.kill()
        proc.wait()

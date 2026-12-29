"""标准库跨平台独占文件锁：POSIX 使用 flock，Windows 使用 msvcrt 首字节区间锁。

本模块属于 kernel，只依赖标准库；JSONL 追加、run ledger、evolution store 与单 Agent 循环共用同一实现。
"""
from __future__ import annotations

from contextlib import contextmanager
import os
from typing import IO, Any, Iterator


@contextmanager
def exclusive_lock(handle: IO[Any], *, blocking: bool = True) -> Iterator[None]:
    """在 with 块内持有 handle 对应文件的独占锁；退出时释放。

    当 ``blocking=False`` 且锁已被占用时，在 POSIX 与 Windows 上均抛出 ``BlockingIOError``。
    """
    if os.name != "nt":
        import fcntl
        flags = fcntl.LOCK_EX if blocking else (fcntl.LOCK_EX | fcntl.LOCK_NB)
        fcntl.flock(handle.fileno(), flags)
        try:
            yield
        finally:
            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
        return
    import msvcrt
    mode = msvcrt.LK_LOCK if blocking else msvcrt.LK_NBLCK
    position = handle.tell()
    handle.seek(0)
    try:
        msvcrt.locking(handle.fileno(), mode, 1)
    except OSError as exc:
        handle.seek(position)
        if not blocking:
            raise BlockingIOError(f"file lock busy: {exc}") from None
        raise
    handle.seek(position)
    try:
        yield
    finally:
        position = handle.tell()
        handle.seek(0)
        msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
        handle.seek(position)

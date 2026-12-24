"""Optional terminal progress, scoped to a CLI run (silent for library users)."""

from contextlib import contextmanager
from contextvars import ContextVar
from typing import Iterable, TypeVar

T = TypeVar("T")
_enabled = ContextVar("progress_enabled", default=False)


@contextmanager
def progress_scope(enabled: bool):
    """Enable progress bars only within the current execution context."""
    token = _enabled.set(enabled)
    try:
        yield
    finally:
        _enabled.reset(token)


def track(items: Iterable[T], description: str, *, total=None, leave=False):
    """Wrap iteration with a progress display while preserving order and RNG state."""
    if not _enabled.get():
        yield from items
        return
    from tqdm import tqdm

    with tqdm(
        items, desc=description, total=total, leave=leave, dynamic_ncols=True
    ) as bar:
        yield from bar

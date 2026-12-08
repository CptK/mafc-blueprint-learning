"""Resolve ezmm item files after a run directory or dataset has moved.

ezmm's item registry stores one absolute path per item, assigned on the machine
that produced the run. Media the run downloaded lives inside ``<run>/temp/`` and
ezmm heals it by itself (the file sits at the registry's canonical
``<registry>/<kind>/<id><suffix>``), but dataset media is registered in place —
``<data_dir>/images/1987429.jpg`` — and nothing on the new machine knows where
that directory went. Editing the run's ``config.yaml`` does not help: the paths
come from ``temp/item_registry.db``, not from the config.

``install_path_healer`` extends ezmm's healing with a set of search roots: when a
stored path is gone, the item is looked up under each root by the tail of its old
path, so ``/old/box/data/veritas_2026_q1/images/1987429.jpg`` is found at
``<root>/images/1987429.jpg``. A hit is written back to the registry, so each
item pays the lookup once.
"""

from __future__ import annotations

import shutil
import sqlite3
import threading
from pathlib import Path

from ezmm.common.items.item import Item

from mafc.common.logger import logger

# How many trailing components of a stale path to graft onto a search root.
# 2 covers the usual "<data_dir>/images/<id>.jpg"; 3 leaves room for one level of
# nesting (e.g. a split subdirectory) without matching on the bare file name too
# eagerly — that last resort is tried only after every longer tail has failed.
_MAX_TAIL = 3

_lock = threading.RLock()
_roots: list[Path] = []
_installed = False
_original_validate = Item.validate_file_path


def candidate_paths(stale: Path, roots: list[Path]):
    """Yield where ``stale`` might live under ``roots``, most specific first."""
    parts = stale.parts
    for root in roots:
        for n in range(min(_MAX_TAIL, len(parts)), 0, -1):
            yield root.joinpath(*parts[-n:])


def _healed_validate_file_path(self: Item) -> None:
    if self.file_path.exists():
        return

    from ezmm.common.registry import item_registry

    stale = self.file_path
    for candidate in candidate_paths(stale, _roots + [item_registry.path]):
        if candidate.is_file():
            self.file_path = candidate.absolute()
            try:
                item_registry.update_file_path(self)
            except sqlite3.Error as e:
                # Write-back is an optimization, so nothing here is fatal: the
                # path column is unique and another item may already claim this
                # file (one file, two registry ids — what a move can produce), or
                # the DB may be locked or read-only. The item resolves either way.
                logger.debug(f"Could not persist the path of '{self.reference}': {type(e).__name__}: {e}")
            logger.debug(f"Relocated item '{self.reference}' from '{stale}' to '{self.file_path}'.")
            return

    # Nothing under the search roots: let ezmm try its canonical path and raise
    # its own FileNotFoundError, so a genuinely missing file reads as before.
    _original_validate(self)


def clone_registry(source: Path, target: Path) -> Path:
    """Copy the registry DB at ``source`` into ``target`` and return ``target``.

    One SQLite DB takes one writer at a time, and its locking needs a filesystem
    that implements POSIX locks faithfully, which network filesystems (NFS, VAST,
    Lustre) do not. Two processes on one run's registry therefore fail where one
    succeeds. A copy avoids the question: the paths inside it are absolute, so it
    still resolves media in the source registry and in the dataset, and the media
    directories are linked in so :func:`install_path_healer` can fall back to this
    root too.

    The DB file is copied rather than backed up through SQLite, which takes no
    lock on the shared DB — the thing to avoid when another process may hold it.
    An existing copy is kept as is, so a resumed job reuses its own registry.
    """
    target.mkdir(parents=True, exist_ok=True)
    db = target / "item_registry.db"
    if not db.exists():
        shutil.copy2(source / "item_registry.db", db)
        wal = source / "item_registry.db-wal"
        if wal.exists():  # uncheckpointed writes; SQLite replays them into the copy
            shutil.copy2(wal, target / "item_registry.db-wal")

    for child in sorted(p for p in source.iterdir() if p.is_dir()):
        link = target / child.name
        if not link.exists():
            try:
                link.symlink_to(child.resolve(), target_is_directory=True)
            except OSError as e:  # no symlinks here; the absolute paths still resolve
                logger.debug(f"Could not link {child} into {target}: {e}")
    return target


def install_path_healer(*roots: Path | str) -> list[Path]:
    """Search ``roots`` for item files whose registered path no longer exists.

    Call once before any media is resolved. Repeated calls add roots; roots that
    are not existing directories are ignored, and the search order follows the
    order they were added. Returns the roots in effect.
    """
    global _installed
    with _lock:
        for root in roots:
            if root is None:
                continue
            path = Path(root).expanduser().absolute()
            if path.is_dir() and path not in _roots:
                _roots.append(path)
        if not _installed:
            Item.validate_file_path = _healed_validate_file_path
            _installed = True
        return list(_roots)

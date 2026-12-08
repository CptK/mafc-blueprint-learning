"""Media resolution after a run or its dataset moved to another machine."""

from __future__ import annotations

import shutil
import sqlite3
from pathlib import Path
from typing import cast

import pytest
from ezmm.common.items import Image
from ezmm.common.registry import item_registry

from mafc.utils.registry_paths import candidate_paths, clone_registry, install_path_healer

ASSETS_DIR = Path(__file__).resolve().parents[1] / "assets"


def _register(path: Path) -> Image:
    """Register a media file the way a benchmark run does: in place, absolute."""
    path.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy(ASSETS_DIR / "Greece.jpeg", path)
    return cast(Image, Image(file_path=path))


def _forget(item: Image) -> None:
    """Drop the in-memory item so the next lookup goes through the DB, as a fresh process would."""
    item_registry.cache.pop((item.kind, item.id), None)


def test_candidate_paths_tries_longest_tail_first() -> None:
    stale = Path("/old/box/data/veritas_2026_q1/images/1987429.jpg")
    root = Path("/new/box/data")

    candidates = list(candidate_paths(stale, [root]))

    assert candidates == [
        root / "veritas_2026_q1/images/1987429.jpg",
        root / "images/1987429.jpg",
        root / "1987429.jpg",
    ]


def test_healer_finds_dataset_media_under_new_root(tmp_path: Path) -> None:
    item = _register(tmp_path / "old_machine/veritas_2026_q1/images/1987429.jpg")
    reference, old_path = item.reference, item.file_path
    shutil.move(tmp_path / "old_machine", tmp_path / "new_machine")
    _forget(item)

    install_path_healer(tmp_path / "new_machine/veritas_2026_q1")
    healed = item_registry.get(reference=reference)

    assert healed is not None
    assert healed.file_path == tmp_path / "new_machine/veritas_2026_q1/images/1987429.jpg"
    assert healed.file_path != old_path
    # Written back, so the next lookup costs nothing.
    assert item_registry.get(reference=reference).file_path == healed.file_path


def test_healer_ignores_nonexistent_roots(tmp_path: Path) -> None:
    roots = install_path_healer(tmp_path / "not_there", tmp_path / "also/not/there")

    assert all(root.is_dir() for root in roots)


def test_healed_path_shared_with_another_item_still_resolves(tmp_path: Path) -> None:
    """A move can leave two registry ids on one file; the second one must not blow up.

    The registry's path column is unique, so writing the healed path back fails —
    the item still has to come back with a readable file.
    """
    kept = _register(tmp_path / "dataset/images/shared.jpg")
    moved = _register(tmp_path / "old_machine/images/shared.jpg")
    reference = moved.reference
    shutil.rmtree(tmp_path / "old_machine")
    _forget(moved)

    install_path_healer(tmp_path / "dataset")
    healed = item_registry.get(reference=reference)

    assert healed is not None
    assert healed.file_path == kept.file_path


def test_missing_file_still_raises(tmp_path: Path) -> None:
    item = _register(tmp_path / "gone/images/vanished-1987429.jpg")
    reference = item.reference
    shutil.rmtree(tmp_path / "gone")
    _forget(item)

    install_path_healer(tmp_path)

    with pytest.raises(FileNotFoundError):
        item_registry.get(reference=reference)


def _fake_registry(root: Path) -> Path:
    """A registry directory in the shape ezmm leaves behind: a DB plus media dirs."""
    (root / "image").mkdir(parents=True)
    (root / "items").mkdir()
    (root / "image/7.jpg").write_bytes(b"jpeg")
    conn = sqlite3.connect(root / "item_registry.db")
    conn.execute("CREATE TABLE image (id INTEGER PRIMARY KEY, path TEXT NOT NULL UNIQUE, source_url TEXT)")
    conn.execute("INSERT INTO image VALUES (7, ?, 'file:///x')", ((root / "image/7.jpg").as_posix(),))
    conn.commit()
    conn.close()
    return root


def test_clone_registry_copies_db_and_links_media(tmp_path: Path) -> None:
    source = _fake_registry(tmp_path / "run/temp")

    target = clone_registry(source, tmp_path / "rejudge/temp")

    assert (target / "item_registry.db").is_file()
    assert (target / "image").is_symlink() and (target / "image/7.jpg").is_file()
    assert (target / "items").is_symlink()
    # The copy carries the source's absolute paths, so it resolves the same files.
    rows = sqlite3.connect(target / "item_registry.db").execute("SELECT path FROM image").fetchall()
    assert rows == [((source / "image/7.jpg").as_posix(),)]


def test_clone_registry_leaves_the_source_untouched(tmp_path: Path) -> None:
    source = _fake_registry(tmp_path / "run/temp")
    before = (source / "item_registry.db").read_bytes()

    target = clone_registry(source, tmp_path / "rejudge/temp")
    conn = sqlite3.connect(target / "item_registry.db")
    conn.execute("UPDATE image SET path = '/elsewhere/7.jpg' WHERE id = 7")
    conn.commit()
    conn.close()

    assert (source / "item_registry.db").read_bytes() == before
    assert not (source / "item_registry.db-wal").exists()


def test_clone_registry_keeps_an_existing_copy(tmp_path: Path) -> None:
    """A resumed re-judge must reuse its own registry, healed paths and all."""
    source = _fake_registry(tmp_path / "run/temp")
    target = clone_registry(source, tmp_path / "rejudge/temp")
    conn = sqlite3.connect(target / "item_registry.db")
    conn.execute("UPDATE image SET path = '/healed/7.jpg' WHERE id = 7")
    conn.commit()
    conn.close()

    clone_registry(source, tmp_path / "rejudge/temp")

    rows = sqlite3.connect(target / "item_registry.db").execute("SELECT path FROM image").fetchall()
    assert rows == [("/healed/7.jpg",)]

"""Generations: a source dir that is a symlink to one immutable generation dir.

A writer stages the next generation beside the current one and switches with one symlink rename,
so the files and the manifest inside a generation can never disagree. Callers hold bundle_lock.
"""

import fcntl
import os
import shutil
import time
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

from citetrail.ingest_record import Rejected


@contextmanager
def bundle_lock(out: Path, wait: float | None = None) -> Iterator[None]:
    """Exclusive flock beside the bundle, for every writer of it: the ingesting server and
    citetrail build. wait=None blocks. A timeout raises Rejected 503 busy."""
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out.parent / f".{out.name}.lock", "a") as handle:
        deadline = None if wait is None else time.monotonic() + wait
        while True:
            try:
                fcntl.flock(handle, fcntl.LOCK_EX | (0 if deadline is None else fcntl.LOCK_NB))
                break
            except BlockingIOError:
                if deadline is None or time.monotonic() >= deadline:
                    raise Rejected(503, "busy") from None
                time.sleep(0.01)
        try:
            yield
        finally:
            fcntl.flock(handle, fcntl.LOCK_UN)


def fsync_dir(path: Path) -> None:
    fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def write_file(path: Path, data: bytes, mode: int = 0o644) -> None:
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, mode)
    with os.fdopen(fd, "wb") as handle:
        os.fchmod(fd, mode)  # open() keeps the mode of a file that was already there
        handle.write(data)
        handle.flush()
        os.fsync(handle.fileno())


class Generations:
    def __init__(self, source: Path):
        self.source = source  # a symlink once adopt() has run

    def _name(self, kind: str) -> Path:
        return self.source.parent / f"{self.source.name}.{kind}-{uuid.uuid4().hex}"

    def commit(self, gen: Path) -> None:
        """The one commit point: source now names gen. Durable once the parent dir is synced."""
        link = self._name("link")
        os.symlink(gen.name, link)
        os.replace(link, self.source)
        fsync_dir(self.source.parent)

    def adopt(self) -> None:
        """Make source a symlink to a generation (once), then drop what a crash left behind."""
        if not self.source.is_symlink() and self.source.is_dir():
            gen = self._name("g")
            os.replace(self.source, gen)  # an existing plain dir becomes generation one
            self.commit(gen)
        elif not self.source.exists():  # nothing, or a link to nothing: recover, never start empty
            kept = self._newest()
            if kept is None:
                kept = self._name("g")
                kept.mkdir(parents=True)
            self.commit(kept)
        for stray in self.others():  # a write that never committed, or an old generation
            shutil.rmtree(stray, ignore_errors=True)
        for link in self.source.parent.glob(f"{self.source.name}.link-*"):
            link.unlink(missing_ok=True)

    def others(self) -> list[Path]:
        """The generations beside the current one."""
        current = self.source.resolve()
        return [
            p for p in self.source.parent.glob(f"{self.source.name}.g-*") if p.resolve() != current
        ]

    def _newest(self) -> Path | None:
        """The newest generation a crash left: one with a manifest wins, else the newest dir."""
        found = [p for p in self.source.parent.glob(f"{self.source.name}.g-*") if p.is_dir()]
        sealed = [p for p in found if (p / "manifest.json").exists()]
        return max(sealed or found, key=lambda p: p.stat().st_mtime, default=None)

    def stage(self, changes: dict[str, str | None]) -> Path:
        """The next generation: every current file, with these changes (None deletes)."""
        if not self.source.is_dir():  # fail closed: a dangling source is for start() to repair
            raise FileNotFoundError(self.source)
        gen = self._name("g")
        gen.mkdir()
        try:
            for file in self.source.glob("*.md"):
                try:
                    os.link(file, gen / file.name)  # files are replaced, never edited in place
                except OSError:
                    shutil.copyfile(file, gen / file.name)
            for name, text in changes.items():
                (gen / f"{name}.md").unlink(missing_ok=True)
                if text is not None:
                    write_file(gen / f"{name}.md", text.encode())
        except BaseException:
            shutil.rmtree(gen, ignore_errors=True)
            raise
        return gen

"""Download the pinned Amazon Reviews 2023 files as plain files (docs/design.md, 8.2).

The files come from the Hugging Face repository at one fixed commit; the dataset's loading script
is not used. Each file is checked against the size and SHA-256 that the repository's file listing
gives for that commit (the Git LFS object id), so a file is either exactly the pinned one or it is
not kept. Files are written under <data_dir>/hf/ with the repository's own paths.
"""

from __future__ import annotations

import hashlib
import shutil
import urllib.request
from dataclasses import dataclass
from pathlib import Path

REPO = "McAuley-Lab/Amazon-Reviews-2023"
REVISION = "2b6d039ed471f2ba5fd2acb718bf33b0a7e5598e"
USER_AGENT = "gvcr-download/0.1"


@dataclass(frozen=True)
class PinnedFile:
    path: str  # path inside the Hugging Face repository
    size: int  # bytes
    sha256: str  # Git LFS object id at REVISION

    @property
    def url(self) -> str:
        return f"https://huggingface.co/datasets/{REPO}/resolve/{REVISION}/{self.path}"


_SPLIT = "benchmark/5core/timestamp_w_his"

# Read from https://huggingface.co/api/datasets/McAuley-Lab/Amazon-Reviews-2023/tree/<REVISION>/...
# on 2026-12-06.
PINNED: dict[str, dict[str, PinnedFile]] = {
    "Video_Games": {
        "train": PinnedFile(
            f"{_SPLIT}/Video_Games.train.csv",
            101_564_123,
            "d776d08fea88e4668f0afd1d1f0f19903be230f686124c320a9d5b1736114b09",
        ),
        "valid": PinnedFile(
            f"{_SPLIT}/Video_Games.valid.csv",
            5_487_711,
            "1639a92b27f5e441d6e33ab0d848f40601cf257be39f94a3d51ef90580bc3ea0",
        ),
        "test": PinnedFile(
            f"{_SPLIT}/Video_Games.test.csv",
            6_831_841,
            "ec974372367561a093e5c3b463141d2741b635e95bfe74c2ab7a5588059fc2e6",
        ),
        "meta": PinnedFile(
            "raw/meta_categories/meta_Video_Games.jsonl",
            437_375_785,
            "3ad94dfaa8dfed23c5f420aa9ddec415d00f2b8ec9f2d796f487b4b2c4d256de",
        ),
    },
}


def local_path(data_dir: Path, f: PinnedFile) -> Path:
    return Path(data_dir) / "hf" / f.path


def sha256_of(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while block := fh.read(chunk):
            h.update(block)
    return h.hexdigest()


def verify(path: Path, f: PinnedFile) -> None:
    """Raise unless `path` is exactly the pinned file."""
    size = path.stat().st_size
    if size != f.size:
        raise ValueError(f"{path}: {size:,} bytes, pinned {f.size:,}")
    digest = sha256_of(path)
    if digest != f.sha256:
        raise ValueError(f"{path}: sha256 {digest}, pinned {f.sha256}")


def fetch(f: PinnedFile, dst: Path) -> str:
    """Download one file to `dst` through a temporary file, verify it, then move it in place.
    A file already there is verified and kept."""
    if dst.exists():
        verify(dst, f)
        return f"verified, kept: {dst}"
    dst.parent.mkdir(parents=True, exist_ok=True)
    part = dst.with_name(dst.name + ".part")
    request = urllib.request.Request(f.url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(request, timeout=60) as response, part.open("wb") as out:
        shutil.copyfileobj(response, out, length=1 << 20)
    try:
        verify(part, f)
    except ValueError:
        part.unlink()
        raise
    part.rename(dst)
    return f"downloaded, verified: {dst} ({f.size:,} bytes)"


def download_category(data_dir: Path, category: str) -> dict[str, str]:
    """Fetch the split files and the metadata file of one category."""
    return {name: fetch(f, local_path(data_dir, f)) for name, f in PINNED[category].items()}

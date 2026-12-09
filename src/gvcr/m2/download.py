"""Download pinned files from Hugging Face as plain files: the Amazon Reviews 2023 files
(docs/design.md, 8.2) under <data_dir>/hf/, and the text encoder (8.8-a) under
<data_dir>/models/<name>/.

Every file comes from its repository at one fixed commit; the dataset's loading script is not
used. Each file is checked against the size and hash that the repository's file listing gives for
that commit (the Git LFS object id, a SHA-256, for large files; the git blob id, a SHA-1 of the
file's git object, for small ones), so a file is either exactly the pinned one or it is not kept.
"""

from __future__ import annotations

import hashlib
import shutil
import time
import urllib.request
from dataclasses import dataclass
from pathlib import Path

REPO = "McAuley-Lab/Amazon-Reviews-2023"
REVISION = "2b6d039ed471f2ba5fd2acb718bf33b0a7e5598e"
USER_AGENT = "gvcr-download/0.1"
ATTEMPTS = 5  # per file; a dropped connection starts the file again


@dataclass(frozen=True)
class PinnedFile:
    path: str  # path inside the Hugging Face repository
    size: int  # bytes
    sha256: str | None  # Git LFS object id at the revision, for a file stored in LFS
    git_oid: str | None = None  # git blob id, for a small file not stored in LFS
    repo: str = REPO
    revision: str = REVISION
    repo_type: str = "datasets"  # or "models"

    @property
    def url(self) -> str:
        kind = "datasets/" if self.repo_type == "datasets" else ""
        return f"https://huggingface.co/{kind}{self.repo}/resolve/{self.revision}/{self.path}"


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
    # Read the same way on 2026-12-07 (checkpoint 3, 8.9).
    "Home_and_Kitchen": {
        "train": PinnedFile(
            f"{_SPLIT}/Home_and_Kitchen.train.csv",
            2_958_400_243,
            "595ac4c250bc7a2835e2c8b025bc71eb07cb86b964b33e92d6613509ce7d93eb",
        ),
        "valid": PinnedFile(
            f"{_SPLIT}/Home_and_Kitchen.valid.csv",
            697_380_329,
            "5b0b1a97713e0f95567e61866ee66b1df6871614c0bf110686878a7719515a79",
        ),
        "test": PinnedFile(
            f"{_SPLIT}/Home_and_Kitchen.test.csv",
            1_068_140_349,
            "79486f677a769c8ad4fbf18b54d498cd8434cf3eb2423d8f70dd26078ec3c328",
        ),
        "meta": PinnedFile(
            "raw/meta_categories/meta_Home_and_Kitchen.jsonl",
            11_788_767_944,
            "691353084748d985180deb13dc8de59afe4969933ad3692ea06b80460510aa56",
        ),
    },
}


ENCODER = "sentence-t5-base"
_ST5 = {"repo": "sentence-transformers/sentence-t5-base", "repo_type": "models",
        "revision": "fc5d4628481afbbaaacd7af6bb07cf9d3865f781"}  # fmt: skip

# Read from https://huggingface.co/api/models/sentence-transformers/sentence-t5-base/tree/main at
# that commit on 2026-12-06. Only what loading the model needs: the safetensors weights, the
# tokenizer and the configuration; not the pickled weights, the scripts or the notebook.
PINNED_MODELS: dict[str, list[PinnedFile]] = {
    ENCODER: [
        PinnedFile("model.safetensors", 219_268_776,
                   "bb38b5739d7360837bd928e9483f975594cb849ccc22c03e089daf3f336e3adc", **_ST5),
        PinnedFile("2_Dense/model.safetensors", 2_359_416,
                   "0a6d7cd055587034fc62b37fb66ec1b525b5ff4ce6964c3aef9c4d3388fa7aaf", **_ST5),
        PinnedFile("spiece.model", 791_656,
                   "d60acb128cf7b7f2536e8f38a5b18a05535c9e14c7a355904270e15b0945ea86", **_ST5),
        PinnedFile("tokenizer.json", 1_387_554, None,
                   "e7a70b5d1de022d917e9b9fbe66f4cf3ce2348ee", **_ST5),
        PinnedFile("tokenizer_config.json", 1_923, None,
                   "2de6c1b26a1bce0469edb96d44e44dc4016c9882", **_ST5),
        PinnedFile("special_tokens_map.json", 1_786, None,
                   "881bdbffc06e471924ecea57f962bc5f8e2a9f21", **_ST5),
        PinnedFile("config.json", 1_386, None, "13d54a79e334e758c9e707c755eb84ef34bb6b44", **_ST5),
        PinnedFile("modules.json", 461, None, "678c8bb71e6e7258ef1338d8439a42c4f0a54ac4", **_ST5),
        PinnedFile("sentence_bert_config.json", 53, None,
                   "59d594003bf59880a884c574bf88ef7555bb0202", **_ST5),
        PinnedFile("config_sentence_transformers.json", 122, None,
                   "96cafb1a99306435fd68448f16fb5adf3ea49a6d", **_ST5),
        PinnedFile("1_Pooling/config.json", 190, None,
                   "4e09f293dfe90bba49f87cfe7996271f07be2666", **_ST5),
        PinnedFile("2_Dense/config.json", 115, None,
                   "145b627d7a75afe7a76d3e0153749b2f9db1859d", **_ST5),
    ],
}  # fmt: skip

# The image encoder of the image ablation (docs/design.md, 8.12-g): the publisher's repository at
# commit 3d74acf, read from https://huggingface.co/api/models/openai/clip-vit-base-patch32/tree/
# at that commit on 2026-12-09. The weights exist there only as a pickle (pytorch_model.bin), read
# with torch.load(..., weights_only=True) (gvcr.m2.images); the image processor's configuration;
# not the tokenizer, which encoding images does not need.
IMAGE_ENCODER = "clip-vit-base-patch32"
_CLIP = {"repo": "openai/clip-vit-base-patch32", "repo_type": "models",
         "revision": "3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268"}  # fmt: skip
PINNED_MODELS[IMAGE_ENCODER] = [
    PinnedFile("pytorch_model.bin", 605_247_071,
               "a63082132ba4f97a80bea76823f544493bffa8082296d62d71581a4feff1576f", **_CLIP),
    PinnedFile("config.json", 4_186, None, "a2a88b96561196777ca173b15309ea859f4d2ce0", **_CLIP),
    PinnedFile("preprocessor_config.json", 316, None,
               "5a12a1eb250987a4eee0e3e7d7338c4b22724be1", **_CLIP),
]  # fmt: skip


def model_dir(data_dir: Path, name: str) -> Path:
    return Path(data_dir) / "models" / name


def local_path(data_dir: Path, f: PinnedFile) -> Path:
    return Path(data_dir) / "hf" / f.path


def sha256_of(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while block := fh.read(chunk):
            h.update(block)
    return h.hexdigest()


def git_blob_oid(path: Path) -> str:
    """The id git gives the file's content: SHA-1 of "blob <size>\\0" followed by the bytes."""
    data = path.read_bytes()
    return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()


def verify(path: Path, f: PinnedFile) -> None:
    """Raise unless `path` is exactly the pinned file."""
    size = path.stat().st_size
    if size != f.size:
        raise ValueError(f"{path}: {size:,} bytes, pinned {f.size:,}")
    if f.sha256 is not None:
        digest = sha256_of(path)
        if digest != f.sha256:
            raise ValueError(f"{path}: sha256 {digest}, pinned {f.sha256}")
    elif f.git_oid is not None:
        oid = git_blob_oid(path)
        if oid != f.git_oid:
            raise ValueError(f"{path}: git blob id {oid}, pinned {f.git_oid}")
    else:
        raise ValueError(f"{f.path} is pinned without a hash")


def fetch(f: PinnedFile, dst: Path, attempts: int = ATTEMPTS) -> str:
    """Download one file to `dst` through a temporary file, verify it, then move it in place.
    A file already there is verified and kept. A dropped connection starts the file again, up
    to `attempts` times, after a wait that doubles each time."""
    if dst.exists():
        verify(dst, f)
        return f"verified, kept: {dst}"
    dst.parent.mkdir(parents=True, exist_ok=True)
    part = dst.with_name(dst.name + ".part")
    for attempt in range(1, attempts + 1):
        request = urllib.request.Request(f.url, headers={"User-Agent": USER_AGENT})
        try:
            with urllib.request.urlopen(request, timeout=60) as response, part.open("wb") as out:
                shutil.copyfileobj(response, out, length=1 << 20)
            break
        except OSError as e:  # URLError and a reset connection are OSErrors
            if attempt == attempts:
                raise
            wait = 5 * 2 ** (attempt - 1)
            print(f"{f.path}: {e}; again in {wait} s ({attempt + 1} of {attempts})", flush=True)
            time.sleep(wait)
    try:
        verify(part, f)
    except ValueError:
        part.unlink()
        raise
    part.rename(dst)
    return f"downloaded, verified: {dst} ({f.size:,} bytes)"


def download_model(data_dir: Path, name: str) -> dict[str, str]:
    """Fetch the pinned files of a model into <data_dir>/models/<name>/."""
    root = model_dir(data_dir, name)
    return {f.path: fetch(f, root / f.path) for f in PINNED_MODELS[name]}


def download_category(data_dir: Path, category: str) -> dict[str, str]:
    """Fetch the split files and the metadata file of one category."""
    return {name: fetch(f, local_path(data_dir, f)) for name, f in PINNED[category].items()}

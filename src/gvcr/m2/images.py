"""The images of the image ablation (docs/design.md, 8.12-g): each item's main image, downloaded
once into the data folder with a manifest, and its image vector from CLIP ViT-B/32.

The addresses. An item's main image is the metadata's image entry whose variant is "MAIN", at
its "large" address (all on m.media-amazon.com). They are read from the metadata on this
machine and sent to the download, which runs where the data folder is (a Modal CPU container).

The download. Eight requests at a time under a plain client name, each retried with a wait that
doubles; an address that answers "not found" is not retried. A file is written whole, then
moved in place; a file already there is kept. The manifest records each file's size and SHA-256,
every address that failed with its error, and the items without a main image. The files are
Amazon's; they stay in the data folder and are not committed or passed on (8.12-g).

The vectors. The model's image embedding (its projection of the vision transformer's pooled
output, 512 values) of the picture as the model's own image processor prepares it (converted to
RGB, the shortest side resized to 224, the centre cropped to 224 by 224, scaled and normalised),
scaled to unit length. An item without an image, or whose image cannot be fetched or decoded,
gets zeros. The weights are read with torch.load(..., weights_only=True): the pinned commit
holds them only as a pickle.
"""

from __future__ import annotations

import hashlib
import json
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import urlparse

import numpy as np
import polars as pl

from gvcr.m2.data import M2Paths
from gvcr.m2.download import IMAGE_ENCODER, USER_AGENT, model_dir

ATTEMPTS = 5
WORKERS = 8


def main_image_urls(meta_file: Path, items: pl.DataFrame) -> list[str | None]:
    """The main image's address of every item, in the order of the item index (None: none)."""
    wanted = dict(zip(items["parent_asin"].to_list(), items["item"].to_list(), strict=True))
    urls: list[str | None] = [None] * len(items)
    with Path(meta_file).open() as fh:
        for line in fh:
            record = json.loads(line)
            item = wanted.get(record.get("parent_asin"))
            if item is None or urls[item] is not None:
                continue  # not in the catalogue, or a later record of the same item
            for image in record.get("images") or []:
                if image.get("variant") == "MAIN" and image.get("large"):
                    urls[item] = image["large"]
                    break
    return urls


def image_path(root: Path, item: int, url: str) -> Path:
    """Where an item's image is kept: folders of a thousand items each."""
    suffix = Path(urlparse(url).path).suffix.lower() or ".jpg"
    return Path(root) / f"{item // 1000:03d}" / f"{item}{suffix}"


def _fetch(item: int, url: str, root: Path, attempts: int) -> dict:
    dst = image_path(root, item, url)
    if not dst.exists():
        dst.parent.mkdir(parents=True, exist_ok=True)
        part = dst.with_name(dst.name + ".part")
        for attempt in range(1, attempts + 1):
            request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
            try:
                with urllib.request.urlopen(request, timeout=30) as response:
                    part.write_bytes(response.read())
                break
            except urllib.error.HTTPError as e:
                if e.code == 404 or attempt == attempts:
                    return {"item": item, "url": url, "error": f"HTTP {e.code}"}
            except OSError as e:  # a dropped or refused connection, a timeout
                if attempt == attempts:
                    return {"item": item, "url": url, "error": f"{type(e).__name__}: {e}"}
            time.sleep(2**attempt)
        part.replace(dst)
    data = dst.read_bytes()
    return {"item": item, "url": url, "path": dst.relative_to(root).as_posix(),
            "bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}  # fmt: skip


def download_images(urls: list[str | None], root: Path, items: list[int] | None = None,
                    workers: int = WORKERS, attempts: int = ATTEMPTS) -> dict:  # fmt: skip
    """Fetch the main images of `items` (default: every item with an address) into `root`;
    returns the manifest."""
    todo = [i for i in (items if items is not None else range(len(urls))) if urls[i]]
    t = time.time()
    with ThreadPoolExecutor(workers) as pool:
        done = list(pool.map(lambda i: _fetch(i, urls[i], Path(root), attempts), todo))
    files = [d for d in done if "error" not in d]
    return {
        "files": files,
        "failed": [d for d in done if "error" in d],
        "no_main_image": [i for i in range(len(urls)) if not urls[i]],
        "bytes": sum(d["bytes"] for d in files),
        "seconds": time.time() - t,
        "workers": workers,
    }


def images_root(cfg: dict) -> Path:
    return M2Paths.from_config(cfg).processed / "images"


def image_embeddings_path(cfg: dict, name: str) -> Path:
    return M2Paths.from_config(cfg).processed / f"item_image_emb-{name}.npy"


def load_image_embeddings(cfg: dict, name: str) -> np.ndarray:
    if name != IMAGE_ENCODER:
        raise ValueError(f"unknown image encoder {name!r}")
    return np.load(image_embeddings_path(cfg, name))


def load_encoder(folder: Path, device: str):
    """CLIP's vision tower and projection, with its weights read by
    torch.load(..., weights_only=True), and its image processor (the PIL one, so that whether
    torchvision is installed does not change the pictures)."""
    import torch
    from transformers import CLIPConfig, CLIPVisionModelWithProjection
    from transformers.models.clip.image_processing_pil_clip import CLIPImageProcessorPil

    config = CLIPConfig.from_pretrained(folder)
    vision = config.vision_config
    vision.projection_dim = config.projection_dim
    model = CLIPVisionModelWithProjection(vision)
    state = torch.load(Path(folder) / "pytorch_model.bin", map_location="cpu", weights_only=True)
    own = {k: v for k, v in state.items() if k.startswith(("vision_model.", "visual_projection."))}
    # The file also holds the patch positions, 0, 1, ..., a buffer that this version of the
    # library computes instead of storing: checked to be those numbers, then left out.
    positions = own.pop("vision_model.embeddings.position_ids", None)
    expected = torch.arange(model.vision_model.embeddings.num_positions)[None]
    if positions is not None and not torch.equal(positions.long(), expected):
        raise RuntimeError("the CLIP file's patch positions are not 0, 1, ...")
    missing, unexpected = model.load_state_dict(own, strict=False)
    missing = [k for k in missing if not k.endswith("position_ids")]  # a buffer, not a weight
    if missing or unexpected:
        raise RuntimeError(f"CLIP weights: missing {missing}, unexpected {unexpected}")
    processor = CLIPImageProcessorPil.from_pretrained(folder)
    return model.to(device).eval(), processor


def embed_images(cfg: dict, manifest: dict, device: str = "cpu", batch_size: int = 256) -> dict:
    """Every item's image vector (zeros without an image), saved beside the text vectors.
    Returns the record: how many items have a vector, which images could not be decoded, the
    norms before scaling, and the vectors' digest."""
    import torch
    from PIL import Image

    paths = M2Paths.from_config(cfg)
    n_items = pl.read_parquet(paths.items).height
    model, processor = load_encoder(model_dir(paths.data, IMAGE_ENCODER), device)
    root = images_root(cfg)
    vectors = np.zeros((n_items, int(model.config.projection_dim)), dtype=np.float32)
    undecodable, norms = [], []
    files = sorted(manifest["files"], key=lambda f: f["item"])
    t = time.time()
    for start in range(0, len(files), batch_size):
        part, pictures = [], []
        for f in files[start : start + batch_size]:
            try:
                with Image.open(root / f["path"]) as im:
                    im.load()  # decoded here, so that a broken file fails here
                    pictures.append(im.copy())  # the processor converts it to RGB
                part.append(f["item"])
            except Exception as e:  # noqa: BLE001 - an image that cannot be read gets zeros
                undecodable.append({"item": f["item"], "error": f"{type(e).__name__}: {e}"})
        if not pictures:
            continue
        pixels = processor(images=pictures, return_tensors="pt")["pixel_values"].to(device)
        with torch.no_grad():
            out = model(pixel_values=pixels).image_embeds.float().cpu().numpy()
        n = np.linalg.norm(out, axis=1, keepdims=True)
        norms.extend(n[:, 0].tolist())
        vectors[part] = out / n
    np.save(image_embeddings_path(cfg, IMAGE_ENCODER), vectors)
    return {
        "encoder": IMAGE_ENCODER,
        "items": n_items,
        "with_vector": int((np.abs(vectors).sum(1) > 0).sum()),
        "no_main_image": len(manifest["no_main_image"]),
        "failed_downloads": len(manifest["failed"]),
        "undecodable": undecodable,
        "norms_before_scaling_min_max": [float(min(norms)), float(max(norms))] if norms else None,
        "vectors_sha256_16": hashlib.sha256(vectors.tobytes()).hexdigest()[:16],
        "device": device,
        "seconds": time.time() - t,
    }

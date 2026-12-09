"""The images of the image ablation (docs/design.md, 8.12-g): their addresses, the download and
its manifest, and the image vectors."""

import hashlib
import json

import numpy as np
import polars as pl
import pytest
import torch

from gvcr.m2 import images
from gvcr.m2.download import IMAGE_ENCODER, model_dir


def test_the_main_image_is_the_large_address_of_the_main_entry(tmp_path):
    meta = tmp_path / "meta.jsonl"
    rows = [
        {"parent_asin": "B", "images": [{"variant": "PT01", "large": "u/b1.jpg"},
                                        {"variant": "MAIN", "large": "u/b0.jpg"}]},
        {"parent_asin": "A", "images": [{"variant": "MAIN", "large": "u/a.png", "hi_res": None}]},
        {"parent_asin": "C", "images": [{"variant": "PT02", "large": "u/c.jpg"}]},
        {"parent_asin": "D", "images": []},
        {"parent_asin": "Z", "images": [{"variant": "MAIN", "large": "u/z.jpg"}]},  # not an item
    ]  # fmt: skip
    meta.write_text("\n".join(json.dumps(r) for r in rows))
    items = pl.DataFrame({"item": [0, 1, 2, 3], "parent_asin": ["A", "B", "C", "D"]})
    assert images.main_image_urls(meta, items) == ["u/a.png", "u/b0.jpg", None, None]


def test_the_download_keeps_files_and_records_failures(tmp_path):
    src = tmp_path / "src"
    src.mkdir()
    (src / "0.jpg").write_bytes(b"abc")
    urls = [(src / "0.jpg").as_uri(), None, (src / "missing.jpg").as_uri()]
    root = tmp_path / "images"
    m = images.download_images(urls, root, attempts=1)
    assert [f["item"] for f in m["files"]] == [0] and m["no_main_image"] == [1]
    assert m["files"][0]["sha256"] == hashlib.sha256(b"abc").hexdigest() and m["bytes"] == 3
    assert [f["item"] for f in m["failed"]] == [2]
    assert (root / m["files"][0]["path"]).read_bytes() == b"abc"
    (src / "0.jpg").write_bytes(b"changed")  # a file already there is kept
    assert images.download_images(urls, root, items=[0], attempts=1)["files"][0]["bytes"] == 3


@pytest.fixture
def tiny_clip(tmp_path):
    """A randomly initialised CLIP in the pinned layout: a configuration, the image processor's
    configuration and the weights as a pickle."""
    from transformers import CLIPConfig, CLIPModel

    config = CLIPConfig(
        text_config={"hidden_size": 8, "intermediate_size": 16, "num_hidden_layers": 1,
                     "num_attention_heads": 2},
        vision_config={"hidden_size": 8, "intermediate_size": 16, "num_hidden_layers": 1,
                       "num_attention_heads": 2, "image_size": 32, "patch_size": 16},
        projection_dim=6,
    )  # fmt: skip
    torch.manual_seed(0)
    model = CLIPModel(config).eval()
    folder = model_dir(tmp_path / "data", IMAGE_ENCODER)
    folder.mkdir(parents=True)
    config.save_pretrained(folder)
    state = model.state_dict()
    # As the published file, which also stores the patch positions.
    n = model.vision_model.embeddings.num_positions
    state["vision_model.embeddings.position_ids"] = torch.arange(n)[None]
    torch.save(state, folder / "pytorch_model.bin")
    (folder / "preprocessor_config.json").write_text(json.dumps({
        "crop_size": 32, "size": 32, "do_center_crop": True, "do_normalize": True,
        "do_resize": True, "resample": 3, "image_mean": [0.48145466, 0.4578275, 0.40821073],
        "image_std": [0.26862954, 0.26130258, 0.27577711]}))  # fmt: skip
    return model, folder


def test_the_encoder_is_clips_vision_tower_and_projection(tiny_clip):
    model, folder = tiny_clip
    vision, _ = images.load_encoder(folder, "cpu")
    pixels = torch.randn(2, 3, 32, 32)
    with torch.no_grad():
        expected = model.get_image_features(pixel_values=pixels).pooler_output
        got = vision(pixel_values=pixels).image_embeds
    assert torch.allclose(got, expected, atol=1e-6)


def test_image_vectors_are_unit_length_and_zero_without_an_image(tiny_clip, tmp_path):
    from PIL import Image

    from gvcr.m2.data import M2Paths

    cfg = {"paths": {"data_dir": str(tmp_path / "data"), "results_dir": str(tmp_path / "r")},
           "data": {"category": "Video_Games"}}  # fmt: skip
    paths = M2Paths.from_config(cfg)
    paths.processed.mkdir(parents=True)
    pl.DataFrame({"item": [0, 1, 2, 3], "parent_asin": list("ABCD")}).write_parquet(paths.items)
    root = images.images_root(cfg)
    (root / "000").mkdir(parents=True)
    Image.new("RGBA", (40, 30), (255, 0, 0, 128)).save(root / "000" / "0.png")
    Image.new("P", (20, 50)).save(root / "000" / "2.gif")
    (root / "000" / "3.jpg").write_bytes(b"not an image")
    manifest = {"files": [{"item": 0, "path": "000/0.png"}, {"item": 2, "path": "000/2.gif"},
                          {"item": 3, "path": "000/3.jpg"}], "no_main_image": [1],
                "failed": []}  # fmt: skip
    record = images.embed_images(cfg, manifest, "cpu", batch_size=2)
    v = images.load_image_embeddings(cfg, IMAGE_ENCODER)
    assert v.shape == (4, 6)
    assert np.allclose(np.linalg.norm(v[[0, 2]], axis=1), 1, atol=1e-5)
    assert not v[[1, 3]].any()
    assert record["with_vector"] == 2 and [u["item"] for u in record["undecodable"]] == [3]

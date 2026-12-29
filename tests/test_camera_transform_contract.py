"""CPU tests for simulation-native image/intrinsics transforms."""
from __future__ import annotations

import copy
import hashlib
import json
import os

import pytest
from PIL import Image

from datafarm.render.image_transforms import (
    TRANSFORM_VERSION, derive_image_file, transform_image, transform_intrinsics,
)

K = [[100.0, 3.0, 4.0], [0.0, 80.0, 2.0], [0.0, 0.0, 1.0]]
MAPPING = {"frame_index": 7, "control_step": 12, "state_index": 12, "action_index": 12, "timestamp_s": 0.2}


def test_crop_resize_pad_geometry_intrinsics_and_mapping():
    image = Image.new("RGB", (10, 6), (10, 20, 30))
    before, mapping, kin = image.tobytes(), copy.deepcopy(MAPPING), copy.deepcopy(K)
    result, receipt = transform_image(image, camera_id="camera.inspection", view_id="view.detail",
                                      frame_mapping=mapping, intrinsics=kin,
                                      crop=(2, 1, 8, 5), resize=(12, 4), pad=(1, 2, 3, 4), interpolation="nearest")
    assert result.size == (16, 10) and result is not image
    assert result.getpixel((0, 0)) == (0, 0, 0) and result.getpixel((1, 2)) == (10, 20, 30)
    assert image.tobytes() == before and mapping == MAPPING and kin == K
    assert receipt["K_original"] == K
    assert receipt["K_effective"] == [[200.0, 6.0, 5.5], [0.0, 80.0, 3.0], [0.0, 0.0, 1.0]]
    assert receipt["pixel_affine"] == [[2.0, 0.0, -2.5], [0.0, 1.0, 1.0], [0.0, 0.0, 1.0]]
    assert receipt["frame_mapping"] == MAPPING and receipt["temporal_transform"] == "identity"
    assert receipt["transform_version"] == TRANSFORM_VERSION
    assert receipt["crop_xyxy"] == [2, 1, 8, 5] and receipt["pad_ltrb"] == [1, 2, 3, 4]
    assert receipt["original_width"] == 10 and receipt["output_width"] == 16
    assert receipt["original_hash_kind"] == "decoded-rgb-dimensions-and-pixels"
    assert receipt["original_sha256"] == hashlib.sha256(b"RGB:10x6:" + before).hexdigest()
    json.dumps(receipt, allow_nan=False)


def test_projected_rays_follow_affine_including_skew_and_anisotropic_resize():
    out = transform_intrinsics(K, width=10, height=6, crop=(1, 1, 9, 5), resize=(4, 12), pad=(2, 3, 0, 0))
    ray = [0.1, -0.2, 1.0]
    original = [sum(K[i][j] * ray[j] for j in range(3)) for i in range(3)]
    transformed = [sum(out[i][j] * ray[j] for j in range(3)) for i in range(3)]
    assert transformed == pytest.approx([0.5 * (original[0] - 1 + 0.5) - 0.5 + 2,
                                         3 * (original[1] - 1 + 0.5) - 0.5 + 3, 1])
    assert transform_intrinsics(K, width=10, height=6) == K


def test_file_derivation_preserves_original_and_binds_encoded_hash(tmp_path):
    source, target = tmp_path / "raw.png", tmp_path / "derived.png"
    Image.new("RGB", (10, 6), (1, 2, 3)).save(source)
    before = source.read_bytes()
    receipt = derive_image_file(source, target, camera_id="camera.side", view_id="view.side", frame_mapping=MAPPING,
                                 intrinsics=K, resize=(5, 3), interpolation="bilinear")
    assert source.read_bytes() == before and receipt["original_sha256"] == hashlib.sha256(before).hexdigest()
    assert receipt["output_sha256"] == hashlib.sha256(target.read_bytes()).hexdigest()
    assert receipt["original_hash_kind"] == "encoded-file-bytes"
    with Image.open(target) as image:
        assert image.size == (5, 3)
    for path in (source, target):
        with pytest.raises(ValueError, match="new path"):
            derive_image_file(source, path)
    alias = tmp_path / "alias.png"
    alias.symlink_to(source)
    with pytest.raises(ValueError, match="new path"):
        derive_image_file(source, alias)
    with pytest.raises(ValueError, match="lossless"):
        derive_image_file(source, tmp_path / "lossy.jpg")


@pytest.mark.parametrize("kwargs", [
    {"crop": (-1, 0, 5, 5)}, {"crop": (0, 0, 11, 6)}, {"crop": (2, 1, 2, 3)},
    {"crop": (0.5, 0, 5, 5)}, {"crop": (False, 0, 5, 5)}, {"crop": "bad"},
    {"resize": (0, 2)}, {"resize": (2.5, 2)}, {"pad": (-1, 0, 0, 0)}, {"pad": (0, 0)},
    {"interpolation": "invalid"}, {"interpolation": []}, {"camera_id": ""}, {"view_id": " "},
    {"pad_color": (256, 0, 0)}, {"intrinsics": [[1, 2]]},
    {"intrinsics": [[0, 0, 2], [0, 1, 2], [0, 0, 1]]},
    {"intrinsics": [[1, 0, 2], [0, float("nan"), 2], [0, 0, 1]]},
    {"intrinsics": [[1, 0, 2], [0, 1, 2], [0, 0, 2]]},
    {"frame_mapping": {}}, {"frame_mapping": {**MAPPING, "action_index": None}},
    {"frame_mapping": {**MAPPING, "state_index": -1}},
    {"frame_mapping": {**MAPPING, "timestamp_s": float("inf")}},
])
def test_invalid_transforms_reject_without_mutating_input(kwargs):
    image = Image.new("RGB", (10, 6))
    args = dict(camera_id="camera.side", view_id="view.side", frame_mapping=MAPPING, intrinsics=K)
    args.update(kwargs)
    with pytest.raises(ValueError):
        transform_image(image, **args)
    assert image.size == (10, 6)


def test_identity_and_terminal_mapping_are_explicit():
    image = Image.new("RGB", (10, 6))
    mapping = {**MAPPING, "action_index": None, "action_status": "terminal_observation"}
    output, receipt = transform_image(image, camera_id="arbitrary", view_id="another", frame_mapping=mapping, intrinsics=K)
    assert output is not image and output.tobytes() == image.tobytes()
    assert receipt["K_effective"] == K and receipt["frame_mapping"] == mapping


def test_non_rgb_and_exif_orientation_not_silently_converted(tmp_path):
    with pytest.raises(ValueError, match="RGB"):
        transform_image(Image.new("L", (10, 6)), camera_id="c", view_id="v", frame_mapping=MAPPING, intrinsics=K)
    exif = Image.Exif()
    exif[274] = 6
    source = tmp_path / "rotated.jpg"
    Image.new("RGB", (10, 6)).save(source, exif=exif)
    with pytest.raises(ValueError, match="EXIF orientation"):
        derive_image_file(source, tmp_path / "derived.png", camera_id="c", view_id="v", frame_mapping=MAPPING, intrinsics=K)
    assert not (tmp_path / "derived.png").exists()


def test_file_hardlink_and_failed_validation_preserve_raw(tmp_path):
    source = tmp_path / "raw.png"
    Image.new("RGB", (10, 6)).save(source)
    alias = tmp_path / "hardlink.png"
    os.link(source, alias)
    with pytest.raises(ValueError, match="new path"):
        derive_image_file(source, alias)
    target = tmp_path / "new.png"
    with pytest.raises(ValueError, match="crop"):
        derive_image_file(source, target, camera_id="c", view_id="v", frame_mapping=MAPPING,
                          intrinsics=K, crop=(-1, 0, 5, 5))
    assert not target.exists() and source.read_bytes() == alias.read_bytes()


def test_independent_transform_camera_dimensions_and_hashes():
    a = Image.new("RGB", (10, 6))
    b = Image.new("RGB", (8, 4))
    ka = K
    kb = [[50, 0, 3], [0, 40, 1], [0, 0, 1]]
    out_a, rec_a = transform_image(a, camera_id="camera.first", view_id="view.first", frame_mapping=MAPPING,
                                   intrinsics=ka, resize=(5, 3))
    out_b, rec_b = transform_image(b, camera_id="camera.second", view_id="view.second", frame_mapping=MAPPING,
                                   intrinsics=kb, pad=(1, 1, 1, 1))
    assert out_a.size == (5, 3) and out_b.size == (10, 6)
    assert rec_a["original_sha256"] != rec_b["original_sha256"]
    assert rec_a["K_original"] == ka and rec_b["K_original"] == kb
    assert rec_b["K_effective"] == [[50, 0, 4], [0, 40, 2], [0, 0, 1]]
    assert rec_a["frame_mapping"] == rec_b["frame_mapping"] == MAPPING

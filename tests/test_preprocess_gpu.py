# The GPU letterbox runs on any device, so its logic is tested on the CPU against the OpenCV version.
import sys
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("cv2")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from preprocess_gpu import (compare_detections, letterbox_geometry, letterbox_into,  # noqa: E402
                            load_image, match_detections, preprocess_cpu_into)

SHAPES = [(480, 640), (640, 480), (640, 640), (333, 500), (500, 333), (1080, 1920), (100, 639), (37, 53)]


def smooth_image(h, w):
    # gradients plus noise: resize differences stay visible without being dominated by noise
    y, x = np.mgrid[0:h, 0:w]
    img = np.stack([x * 200 / w, y * 200 / h, (x + y) * 200 / (h + w)], -1)
    return (img + np.random.default_rng(0).integers(0, 50, img.shape)).astype(np.uint8)


@pytest.mark.parametrize("h,w", SHAPES)
def test_geometry_fits_and_is_centered(h, w):
    nh, nw, top, left = letterbox_geometry(h, w, 640)
    assert max(nh, nw) == 640
    assert 0 <= (640 - nh) - 2 * top <= 1 and 0 <= (640 - nw) - 2 * left <= 1
    assert abs(nw / nh - w / h) < 0.01 * w / h + 0.02


@pytest.mark.parametrize("h,w", SHAPES)
def test_matches_opencv(h, w):
    img = smooth_image(h, w)
    expected = preprocess_cpu_into(np.empty((3, 640, 640), np.float32), img)
    # start from garbage: every pixel must be written
    got = letterbox_into(torch.full((3, 640, 640), 9.0), torch.from_numpy(img)).numpy()
    # whole gray levels, as OpenCV produces (float interpolation without rounding would stay within 1 level, too)
    assert np.abs(got * 255 - np.round(got * 255)).max() < 1e-3
    levels = np.abs(got - expected) * 255
    assert levels.max() <= 1.01
    if max(h, w) == 640:  # no resize, so no interpolation difference
        assert levels.max() < 1e-3


def test_channel_order_and_padding():
    img = np.zeros((320, 640, 3), np.uint8)
    img[..., 0] = 255  # pure blue in BGR
    out = letterbox_into(torch.empty(3, 640, 640), torch.from_numpy(img))
    assert out[:, 320, 320].tolist() == [0.0, 0.0, 1.0]  # RGB planes
    assert torch.allclose(out[:, :160], torch.tensor(114 / 255)) and torch.allclose(out[:, 480:], torch.tensor(114 / 255))
    assert torch.all(out[2, 160:480] == 1)


def test_match_detections():
    a = np.array([[0, 0, 10, 10, 0.9, 1], [20, 20, 30, 30, 0.8, 2], [50, 50, 60, 60, 0.3, 3]], float)
    b = np.array([[20, 20, 30, 29, 0.7, 2], [0, 0, 10, 10, 0.85, 1], [50, 50, 60, 60, 0.26, 4]], float)
    assert [(i, j) for i, j, _ in match_detections(a, b)] == [(0, 1), (1, 0)]  # different class: no match
    result = compare_detections(a, b)
    assert result["matched"] == 2 and result["min_iou"] == 0.9
    assert result["max_conf_diff"] == 0.1 and result["max_unmatched_conf"] == 0.3
    assert match_detections(a, b[:0]) == []


@pytest.mark.parametrize("h,w", [(48, 64), (64, 48), (30, 90)])
def test_load_image_exact_frame_size(tmp_path, h, w):
    import cv2

    cv2.imwrite(str(tmp_path / "a.png"), smooth_image(h, w))
    img = load_image(str(tmp_path / "a.png"), size=(192, 108))
    assert img.shape == (108, 192, 3) and img.flags["C_CONTIGUOUS"]

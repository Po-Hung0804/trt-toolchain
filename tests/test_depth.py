"""Pure logic of the depth pipeline; needs no GPU, weights or dataset."""

import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import pipeline  # noqa: E402
from depth_common import DepthModel, aggregate, agreement, preprocess, read_list, set_tf32  # noqa: E402
from depth_fidelity import compare  # noqa: E402
from depth_pipeline import LINEAR_ONLY_EXCLUDE, rows_of_run, summary_table  # noqa: E402


@pytest.fixture
def ref():
    return torch.rand(3, 20, 20, generator=torch.Generator().manual_seed(0)) * 9 + 1


def test_identical_maps_agree_perfectly(ref):
    row = aggregate(agreement(ref, ref))
    assert row["absrel_mean"] == row["nmae_mean"] == 0
    assert row["delta1_mean"] == row["coverage_mean"] == 1
    assert row["pearson_mean"] == pytest.approx(1)
    assert row["undefined_images"] == row["nonfinite_px"] == 0


def test_scale_error_is_reported_and_not_aligned_away(ref):
    m = agreement(ref, ref * 1.1)
    assert m["absrel"].numpy() == pytest.approx(0.1, abs=1e-6)
    assert (m["delta1"] == 1).all()
    assert (agreement(ref, ref * 1.24)["delta1"] == 1).all()  # the usual 1.25 limit
    assert (agreement(ref, ref * 1.26)["delta1"] == 0).all()
    assert (agreement(ref, ref / 1.3)["delta1"] == 0).all()  # symmetric


def test_mask_keeps_pixels_from_one_percent_of_the_peak():
    ref = torch.tensor([[[0.09, 0.11, 5.0, 10.0]]])
    assert agreement(ref, ref)["coverage"].item() == 0.75


def test_worst_coverage_is_reported():
    ref = torch.tensor([[[0.0, 0.0, 0.0, 10.0, 5.0]], [[6.0, 7.0, 8.0, 10.0, 5.0]]])
    row = aggregate(agreement(ref, ref))
    assert row["coverage_worst"] == pytest.approx(0.4) and row["coverage_mean"] == pytest.approx(0.7)


def test_near_zero_reference_is_masked_but_still_counts_in_nmae():
    ref = torch.tensor([[[0.0, 0.05, 10.0, 10.0]]])  # threshold is 1% of the peak = 0.1
    out = torch.tensor([[[5.0, 0.05, 10.0, 10.0]]])
    m = agreement(ref, out)
    assert m["coverage"].item() == 0.5
    assert m["absrel"].item() == 0 and m["delta1"].item() == 1
    assert m["nmae"].item() == pytest.approx(5 / 4 / 10)
    assert m["pearson"].item() < 0.95


@pytest.mark.parametrize("bad", [float("nan"), float("inf")])
def test_nonfinite_output_is_counted_as_error(ref, bad):
    out = ref.clone()
    out[1, 0, :10] = bad
    m = agreement(ref, out)
    assert m["nonfinite_px"].tolist() == [0, 10, 0]
    assert m["absrel"][1].item() == pytest.approx(10 / 400)
    assert m["delta1"][1].item() == pytest.approx(1 - 10 / 400)


def test_nonfinite_reference_is_rejected(ref):
    ref[0, 0, 0] = float("nan")
    with pytest.raises(AssertionError):
        agreement(ref, ref)


def test_undefined_images_are_reported_not_scored(ref):
    ref[0] = 0  # all-zero reference: no ratio, no correlation
    row = aggregate(agreement(ref, ref))
    assert row["images"] == 3 and row["undefined_images"] == 1
    assert row["absrel_mean"] == 0


def test_dead_output_does_not_score_well(ref):
    row = aggregate(agreement(ref, torch.zeros_like(ref)))
    assert row["undefined_images"] == 3 and np.isnan(row["pearson_mean"])


def test_worst_image_is_not_hidden_by_the_mean(ref):
    out = ref.clone()
    out[2] *= 2
    out[2, 0] = 0
    row = aggregate(agreement(ref, out))
    assert row["pearson_worst"] < row["pearson_mean"]
    assert row["absrel_worst"] == pytest.approx(1, abs=1e-5)
    assert row["absrel_mean"] == pytest.approx(1 / 3, abs=1e-5)
    assert row["delta1_worst"] == 0


@pytest.mark.parametrize("shape", [(480, 640), (640, 427), (300, 300), (518, 1200)])
def test_preprocess_shape_and_range(shape):
    img = np.random.default_rng(0).integers(0, 256, (*shape, 3), dtype=np.uint8)
    x = preprocess(img)
    assert x.shape == (3, 518, 518) and x.dtype == np.float32
    assert 0 <= x.min() and x.max() <= 1


def test_preprocess_converts_bgr_and_crops_the_center():
    img = np.zeros((100, 300, 3), dtype=np.uint8)
    img[:, 100:200] = (255, 0, 0)  # blue middle third in BGR
    # The crop is exactly that third. A squashed image or an off-center crop would show black in it.
    for x in (preprocess(img)[:, :, 20:-20], preprocess(img.transpose(1, 0, 2))[:, 20:-20]):
        assert (x[2] == 1).all() and (x[0] == 0).all()


def test_preprocess_interpolates():
    img = np.zeros((100, 100, 3), dtype=np.uint8)
    img[:, 50:] = 255
    x = preprocess(img)
    assert ((x > 0.1) & (x < 0.9)).any()  # nearest neighbour would leave only 0 and 1


@pytest.fixture
def keep_tf32():
    before = torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32
    yield
    torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32 = before


def tf32_flags():
    return torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32


def test_set_tf32_switches_matmul_and_conv(keep_tf32):
    for enabled in (True, False, True):
        set_tf32(enabled)
        assert tf32_flags() == (enabled, enabled)


def test_reference_never_runs_with_tf32(keep_tf32, ref):
    seen = []

    def model(name):
        return lambda x: seen.append((name, tf32_flags())) or x

    variants = {("pytorch", "tf32"): model("tf32"), ("pytorch", "fp16"): model("fp16")}
    for _ in range(2):  # the second batch starts with whatever the first one left behind
        assert set(compare(model("ref"), variants, ref)) == set(variants)
    on, off = (True, True), (False, False)
    assert seen == [("ref", off), ("tf32", on), ("fp16", off)] * 2


def test_normalization_is_inside_the_model():
    class Echo(torch.nn.Module):
        def forward(self, pixel_values):
            return type("Out", (), {"predicted_depth": pixel_values})

    x = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
    model = DepthModel(Echo())
    assert model(x).abs().max() < 1e-6
    assert model(x + torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)).numpy() == pytest.approx(1, abs=1e-5)


def test_read_list_spreads_over_the_list(tmp_path):
    f = tmp_path / "list.txt"
    f.write_text("\n".join(f"/a b/{i}.jpg" for i in range(10)) + "\n")
    assert read_list(f, 2) == ["/a b/0.jpg", "/a b/5.jpg"]
    assert len(read_list(f)) == len(read_list(f, 99)) == 10


def lat_rows(backend, precision, p50):
    # io rows are 100 ms slower, so a table built from them would be obviously wrong
    return [{"backend": backend, "precision": precision, "mode": mode, "batch": b,
             "p50_ms": p50 * b + extra, "p99_ms": p50 * b + extra + 1, "fps": 1000 / p50 + b}
            for b in (1, 8) for mode, extra in (("pure", 0), ("io", 100))]


def test_summary_table():
    lat = pd.DataFrame(lat_rows("pytorch", "tf32", 20.0) + lat_rows("tensorrt", "tf32", 10.0)
                       + lat_rows("tensorrt", "fp16", 5.0))
    fid = pd.DataFrame([{"backend": "tensorrt", "precision": "fp16", "images": 16, "absrel_mean": 0.001,
                         "absrel_worst": 0.002, "delta1_mean": 1.0, "nmae_mean": 0.0004, "pearson_mean": 0.9999,
                         "nonfinite_px": 3, "undefined_images": 0, "coverage_mean": 0.9, "coverage_worst": 0.195}])
    text = summary_table(lat, fid, [1, 8], "t")
    lines = text.splitlines()
    rows = [line for line in lines if line.startswith(("| PyTorch", "| TensorRT"))]
    assert len(rows) == 3
    assert rows[0].endswith("| 20.00 / 21.00 | 160.00 | 58 | 1.00× | 1.00× |") and "–" in rows[0]
    assert "| 0.00100 / 0.00200 | 1.00000 | 0.00040 | 0.999900 " in rows[2]
    assert rows[2].endswith("| 5.00 / 6.00 | 40.00 | 208 | 4.00× | 4.00× |")
    assert "3 non-finite px" in rows[2]
    header = next(line for line in lines if line.startswith("| Variant"))
    assert header.count("|") == lines[lines.index(header) + 1].count("|") == rows[0].count("|") == rows[2].count("|")
    assert "not depth accuracy" in text and "19.5% in the least covered image" in text


def test_rows_of_run_ignores_other_runs(tmp_path):
    f = tmp_path / "bench.csv"
    pd.DataFrame({"run_id": ["old", "mine", "mine", "other"], "v": [1, 2, 3, 4]}).to_csv(f, index=False)
    assert rows_of_run(f, "mine")["v"].tolist() == [2, 3]
    assert rows_of_run(f, "missing").empty


def test_linear_only_int8_excludes_everything_but_linear_layers():
    def excluded(name):  # ModelOpt matches from the start of the node name
        return any(re.match(pattern, name) for pattern in LINEAR_ONLY_EXCLUDE)

    block = "/net/backbone/encoder/layer.{}"
    for i in (0, 11):
        layer = block.format(i)
        assert excluded(f"{layer}/Add") and excluded(f"{layer}/Add_1")  # residual additions
        linear = [f"attention/{p}_proj" for p in "qkv"] + ["mlp/fc1", "mlp/fc2"]
        assert not any(excluded(f"{layer}/{name}/MatMul") for name in linear)
        assert excluded(f"{layer}/attention/o_proj/MatMul")
    for name in ("/net/neck/convs.0/Conv", "/net/head/conv1/Conv", "/net/backbone/layernorm/LayerNormalization",
                 "/net/backbone/embeddings/patch_embeddings/projection/Conv"):
        assert excluded(name)


def test_failed_step_stops_the_pipeline(tmp_path, monkeypatch):
    (tmp_path / "ok.py").write_text("")
    (tmp_path / "bad.py").write_text("raise SystemExit(3)")
    monkeypatch.setattr(pipeline, "SCRIPTS", tmp_path)
    runner = pipeline.Runner(dry_run=False)
    runner.run("fine", "ok.py")
    with pytest.raises(SystemExit, match="step failed: broken"):
        runner.run("broken", "bad.py")

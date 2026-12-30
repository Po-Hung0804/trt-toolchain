"""Pure-logic tests for the YOLO pipeline; no GPU needed."""
import csv
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))

import compare_models as cm  # noqa: E402
from bench import append_csv  # noqa: E402
import parse_profile  # noqa: E402
import pipeline  # noqa: E402
import quantize_int8 as qi  # noqa: E402


def lat_rows(ts, model, precision, p50s, backend="tensorrt", mode="pure",
             run_id=np.nan, iters=1000, calib=256):
    return [{"run_id": run_id, "iters": iters, "calib_images": calib,
             "timestamp": ts, "model": model, "backend": backend, "precision": precision, "mode": mode,
             "batch": b, "p50_ms": ms, "p99_ms": ms * 2, "fps": 1000 * b / ms, "gpu": "g", "tensorrt": "10"}
            for b, ms in p50s.items()]


def acc_row(ts, model, precision, value, images=4500, seed=np.nan, backend="tensorrt", run_id=np.nan):
    return {"run_id": run_id, "timestamp": ts, "model": model, "backend": backend, "precision": precision,
            "images": images, "seed": seed, "map50_95": value}


# --- pipeline.summarize ---

def write_results(d, trt, acc, torch_rows=()):
    pd.DataFrame(trt).to_csv(d / "bench_tensorrt.csv", index=False)
    pd.DataFrame(acc).to_csv(d / "baseline_accuracy.csv", index=False)
    if torch_rows:
        pd.DataFrame(torch_rows).to_csv(d / "baseline_pytorch.csv", index=False)


def test_summary_uses_only_its_own_run(tmp_path):
    write_results(
        tmp_path,
        lat_rows("t2", "yolo11s_fp16", "fp16", {1: 2, 8: 10}, run_id="A")
        + lat_rows("t3", "yolo11s_fp16", "fp16", {1: 77, 8: 77}, run_id="B")
        + lat_rows("t4", "yolo11n_fp16", "fp16", {1: 55, 8: 55}),
        [acc_row("t3", "yolo11s_fp16", "fp16", 0.46, run_id="A"),
         acc_row("t4", "yolo11s_fp16", "fp16", 0.11, run_id="B")],
        lat_rows("t1", "yolo11s", "fp32", {1: 4, 8: 30}, backend="pytorch", run_id="A"),
    )
    out = pipeline.summarize("A", "yolo11s", [1, 4, 8], tmp_path)
    assert "| TensorRT FP16 | 0.4600 | 2.00 / 4.00 | 10.00 | 800 | 2.00× | 3.00× |" in out
    assert "55.00" not in out and "77.00" not in out and "0.1100" not in out


def test_summary_skips_variant_without_all_batches(tmp_path):
    write_results(tmp_path,
                  lat_rows("t", "yolo11s_fp16", "fp16", {1: 2}, run_id="A")
                  + lat_rows("t", "yolo11s_int8", "int8", {1: 2, 8: 9}, run_id="A"),
                  [acc_row("t", "yolo11s_int8", "int8", 0.4, run_id="A")])
    out = pipeline.summarize("A", "yolo11s", [1, 8], tmp_path)
    assert "INT8" in out and "FP16" not in out


# --- pipeline command line ---

def dry_run(*args):
    return subprocess.run([sys.executable, str(SCRIPTS / "pipeline.py"), "--dry-run", *args],
                          capture_output=True, text=True)


def test_pipeline_mixed_int8_commands():
    r = dry_run("--model", "yolo11s.pt", "--precisions", "int8", "int8-mixed")
    assert r.returncode == 0, r.stderr
    quant = [line for line in r.stdout.splitlines() if "quantize_int8.py" in line]
    assert "--exclude" not in quant[0] and "yolo11s_int8.onnx" in quant[0]
    assert "yolo11s_int8-mixed.onnx" in quant[1] and quant[1].endswith("--exclude /m/model.0/.* /m/model.23/.*")
    build = [line for line in r.stdout.splitlines() if "build_engine.py" in line][1]
    assert "--precision int8 " in build
    assert "yolo11n" not in r.stdout


def test_pipeline_rejects_mislabeled_int8():
    r = dry_run("--exclude", "/m/model.0/.*")
    assert r.returncode != 0 and "--int8-tag" in r.stderr


# --- exclude checking ---

@pytest.fixture
def tiny_onnx(tmp_path):
    onnx = pytest.importorskip("onnx")
    from onnx import TensorProto as T
    from onnx import helper as h

    nodes = [
        h.make_node("DequantizeLinear", ["w", "s"], ["w_dq"], name="dq"),
        h.make_node("Conv", ["x", "w"], ["a"], name="/m/model.0/conv/Conv"),
        h.make_node("Conv", ["a", "w_dq"], ["y"], name="/m/model.1/conv/Conv"),
    ]
    graph = h.make_graph(nodes, "g", [h.make_tensor_value_info("x", T.FLOAT, None)],
                         [h.make_tensor_value_info("y", T.FLOAT, None)])
    path = tmp_path / "m.onnx"
    onnx.save(h.make_model(graph), str(path))
    return path


def test_check_excludes(tiny_onnx):
    assert qi.check_excludes(tiny_onnx, ["/m/model.0/.*"]) == {"/m/model.0/.*": 1}
    with pytest.raises(SystemExit, match="match no node"):  # re.match needs the /m prefix
        qi.check_excludes(tiny_onnx, ["/m/model.0/.*", "/model.0/.*"])


def test_quantized_conv(tiny_onnx):
    assert qi.check_quantized(tiny_onnx, ["/m/model.0/.*"]) == {"Conv": 1}
    with pytest.raises(SystemExit, match="excluded layers were quantized anyway, e.g. /m/model.1/conv/Conv"):
        qi.check_quantized(tiny_onnx, ["/m/model.1/.*"])


@pytest.fixture
def layers_onnx(tmp_path):
    # one node per way a layer can (int8/) or cannot (fp/) be quantized
    onnx = pytest.importorskip("onnx")
    h, T = onnx.helper, onnx.TensorProto
    n = h.make_node
    nodes = [
        n("QuantizeLinear", ["x", "s"], ["x_q"]), n("DequantizeLinear", ["x_q", "s"], ["x_dq"]),
        n("DequantizeLinear", ["w", "s"], ["w_dq"]),  # ModelOpt stores weights already quantized
        n("QuantizeLinear", ["w", "s"], ["w_q"]), n("DequantizeLinear", ["w_q", "s"], ["w_qdq"]),
        n("Cast", ["w_dq"], ["w_cast"], to=T.FLOAT16), n("Transpose", ["w_cast"], ["w_far"]),
        n("Constant", [], ["c"], value=h.make_tensor("c", T.FLOAT, [1], [1.0])),
        n("DequantizeLinear", ["c", "s"], ["c_dq"]),
        n("MatMul", ["x_dq", "w_dq"], ["o0"], "int8/linear"),
        n("MatMul", ["x_dq", "w_qdq"], ["o1"], "int8/linear_q_dq"),
        n("MatMul", ["x_dq", "w_far"], ["o2"], "int8/linear_behind_cast"),
        n("MatMul", ["w_dq", "x_dq"], ["o3"], "int8/weight_first"),
        n("MatMul", ["x_dq", "x_dq"], ["o4"], "int8/attention"),
        n("Gemm", ["x_dq", "c_dq", "b"], ["o5"], "int8/gemm"),
        n("MatMul", ["x", "c_dq"], ["o10"], "int8/constant_node_weight"),
        n("ConvTranspose", ["x", "w_dq", "b"], ["o6"], "int8/deconv"),
        n("MatMul", ["x_dq", "w"], ["o7"], "fp/linear_reads_shared_activation"),
        n("MatMul", ["x_dq", "x"], ["o8"], "fp/attention_half"),
        n("Conv", ["x_dq", "c", "b"], ["o9"], "fp/conv"),
    ]
    init = [h.make_tensor(k, T.FLOAT, [1], [1.0]) for k in ("w", "s", "b")]
    graph = h.make_graph(nodes, "g", [h.make_tensor_value_info("x", T.FLOAT, None)],
                         [h.make_tensor_value_info("o0", T.FLOAT, None)], init)
    path = tmp_path / "layers.onnx"
    onnx.save(h.make_model(graph), str(path))
    return path


def test_quantized_nodes_covers_transformer_layers(layers_onnx):
    names = [name for _, name in qi.quantized_nodes(layers_onnx)]
    assert len(names) == 8 and all(name.startswith("int8/") for name in names)
    assert qi.check_quantized(layers_onnx, ["fp/.*"]) == {"MatMul": 6, "Gemm": 1, "ConvTranspose": 1}


@pytest.mark.parametrize("name", ["linear", "linear_q_dq", "linear_behind_cast", "weight_first", "attention",
                                  "gemm", "deconv", "constant_node_weight"])
def test_leaked_transformer_layer_is_an_error(layers_onnx, name):
    with pytest.raises(SystemExit, match=f"1 excluded layers were quantized anyway, e.g. int8/{name}"):
        qi.check_quantized(layers_onnx, [f"int8/{name}$"])


def test_nothing_quantized_is_an_error(tmp_path):
    onnx = pytest.importorskip("onnx")
    h, T = onnx.helper, onnx.TensorProto
    graph = h.make_graph([h.make_node("MatMul", ["x", "w"], ["y"], "/linear")], "g",
                         [h.make_tensor_value_info("x", T.FLOAT, None)],
                         [h.make_tensor_value_info("y", T.FLOAT, None)], [h.make_tensor("w", T.FLOAT, [1], [1.0])])
    onnx.save(h.make_model(graph), str(tmp_path / "fp.onnx"))
    with pytest.raises(SystemExit, match="no .*MatMul.* layer was quantized"):
        qi.check_quantized(tmp_path / "fp.onnx", [])


def test_calibration_serves_every_image_once_in_order(tmp_path):
    # regression: ModelOpt 0.41 served the last image N times
    onnx = pytest.importorskip("onnx")
    pytest.importorskip("modelopt.onnx.quantization")
    import importlib

    h, T = onnx.helper, onnx.TensorProto
    graph = h.make_graph([h.make_node("Identity", ["images"], ["y"])], "g",
                         [h.make_tensor_value_info("images", T.FLOAT, ["batch", 1, 1, 1])],
                         [h.make_tensor_value_info("y", T.FLOAT, None)])
    onnx.save(h.make_model(graph), str(tmp_path / "i.onnx"))
    module = importlib.import_module("modelopt.onnx.quantization.quantize")
    original = module.CalibrationDataProvider
    try:
        qi.patch_calibration_provider()
        served = qi.patch_calibration_provider()  # patching twice must not break anything
        data = np.arange(3, dtype=np.float32).reshape(3, 1, 1, 1)
        reader = module.CalibrationDataProvider(str(tmp_path / "i.onnx"), data)
        assert [float(d["images"].item()) for d in iter(reader.get_next, None)] == [0, 1, 2]
        assert served == {0, 1, 2}
    finally:
        module.CalibrationDataProvider = original


# --- comparison table ---

def by_variant(lat, acc=()):
    acc = pd.DataFrame(list(acc) or [acc_row("t", "other", "fp16", 0.1)])
    return {r["variant"]: r for r in cm.collect(pd.DataFrame(lat), acc, ["yolo11s"], [1, 8], 4500)}


def full_run(ts, run_id, fp16_ms, int8_ms, **kw):
    return (lat_rows(ts + "a", "yolo11s_fp16", "fp16", {1: 2, 8: fp16_ms}, run_id=run_id, calib=np.nan)
            + lat_rows(ts + "b", "yolo11s_int8", "int8", {1: 2, 8: int8_ms}, run_id=run_id, **kw))


def test_compare_takes_everything_from_the_newest_run():
    rows = by_variant(
        full_run("t2", "new", 12, 10) + full_run("t1", "old", 99, 98),  # newest listed first
        [acc_row("t3", "yolo11s_int8", "int8", 0.45, run_id="new"),
         acc_row("t4", "yolo11s_int8", "int8", 0.50, run_id="new", images=500, seed=0),
         acc_row("t5", "yolo11s_int8", "int8", 0.51, run_id="new", seed=0),  # random 4,500, not the split
         acc_row("t6", "yolo11s_int8", "int8", 0.52, run_id="old")])
    assert rows["int8"]["run_id"] == rows["fp16"]["run_id"] == "new"
    assert rows["int8"]["speedup"] == {1: 1.0, 8: 1.2} and rows["int8"]["map"] == 0.45
    text = cm.render(list(rows.values()), [1, 8], 4500, 0.05)
    assert "batch 1 same as FP16 within noise (1.00×), batch 8 faster than FP16 (1.20×)" in text
    assert "yolo11s INT8 mixed: no data" in text


@pytest.mark.parametrize("bad,reason", [
    (dict(calib=1), "calibration"), (dict(calib=np.nan), "calibration"),
    (dict(iters=20), "iterations"), (dict(iters=np.nan), "iterations")])
def test_compare_rejects_bad_int8_and_falls_back(bad, reason):
    rows = by_variant(full_run("t1", "good", 12, 10) + full_run("t2", "bad", 12, 5, **bad))
    assert rows["int8"]["run_id"] == "good"
    assert any("bad" in why and reason in why for why in rows["int8"]["rejected"])


def test_compare_rejects_rows_without_run_id_and_lone_int8():
    legacy = [{k: v for k, v in r.items() if k not in ("run_id", "iters", "calib_images")}
              for r in full_run("t1", "x", 12, 10)]
    rows = by_variant(legacy)  # the columns do not even exist
    assert rows["int8"]["run"] is None and "without a run id" in rows["int8"]["rejected"][0]

    lone = lat_rows("t2", "yolo11s_int8", "int8", {1: 2, 8: 10}, run_id="lone")
    old_fp16 = lat_rows("t1", "yolo11s_fp16", "fp16", {1: 2, 8: 12}, run_id="old")
    rows = by_variant(lone + old_fp16)
    assert rows["int8"]["run"] is None and "FP16 is missing" in rows["int8"]["rejected"][0]


# --- appending to CSVs that predate a column ---

def test_append_csv_adds_columns_without_losing_rows(tmp_path):
    path = tmp_path / "r.csv"
    append_csv(path, {"a": "1", "b": 0.10})
    before = path.read_bytes()
    append_csv(path, {"a": "2", "b": 3})
    assert path.read_bytes().startswith(before)  # same columns: a plain append
    append_csv(path, {"a": "x,y", "run_id": "R", "b": 4})  # new column, other order
    append_csv(path, {"b": 5, "a": 6})  # caller that does not know the new column
    with path.open(newline="") as f:
        assert list(csv.reader(f)) == [["a", "b", "run_id"], ["1", "0.1", ""], ["2", "3", ""],
                                       ["x,y", "4", "R"], ["6", "5", ""]]
    assert list(tmp_path.iterdir()) == [path]


def test_append_csv_keeps_published_rows(tmp_path):
    source = SCRIPTS.parent / "results" / "bench_tensorrt.csv"
    path = tmp_path / "r.csv"
    path.write_bytes(source.read_bytes())
    old = pd.read_csv(source, dtype=str)
    append_csv(path, {"timestamp": "T", "run_id": "R", "iters": 5, "p50_ms": 1.5})
    new = pd.read_csv(path, dtype=str)
    pd.testing.assert_frame_equal(new.iloc[:-1][list(old.columns)], old)
    assert new.iloc[-1]["run_id"] == "R" and new.iloc[-1]["p50_ms"] == "1.5"


# --- source ONNX isolation ---

def test_isolated_protects_source_and_output(tmp_path):
    src, out = tmp_path / "m.onnx", tmp_path / "m_int8.onnx"
    src.write_text("source")
    out.write_text("previous")
    with pytest.raises(RuntimeError):
        with qi.isolated(src, out) as (copy, tmp_out):
            copy.write_text("rewritten by ModelOpt")
            tmp_out.write_text("broken")
            raise RuntimeError
    assert src.read_text() == "source" and out.read_text() == "previous"

    with qi.isolated(src, out) as (copy, tmp_out), qi.isolated(src, tmp_path / "b.onnx") as (copy2, tmp2):
        assert copy != copy2 and tmp_out.parent != tmp2.parent  # parallel runs share nothing
        copy.write_text("rewritten")
        tmp_out.write_text("a")
        tmp2.write_text("b")
    assert (src.read_text(), out.read_text(), (tmp_path / "b.onnx").read_text()) == ("source", "a", "b")
    assert len(list(tmp_path.iterdir())) == 3  # temporary directories are gone


@pytest.mark.parametrize("speedup,word", [(1.06, "faster"), (0.94, "slower"), (1.04, "same"), (0.96, "same")])
def test_verdict(speedup, word):
    assert cm.verdict(speedup, 0.05).startswith(word)


# --- profile parsing ---

@pytest.mark.parametrize("name,category", [
    ("/m/model.0/conv/Conv", "convolution"),
    ("__myl_MulClamRounCast_myl0_3", "pointwise incl. quantize"),
    ("__myl_ReshTran_myl0_9", "data movement"),
    ("__myl_SigmMul_myl0_1", "pointwise incl. quantize"),
    ("Reformatting CopyNode for Input Tensor 0 to /m/model.0/conv/Conv", "reformat"),
])
def test_classify(name, category):
    assert parse_profile.classify(name) == category

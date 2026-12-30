# A failed inference or a wrong graph output must stop the benchmark. Uses stand-ins for the engine.
import sys
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
trt = pytest.importorskip("tensorrt")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import bench_cuda_graph  # noqa: E402
import bench_trt  # noqa: E402

nan, inf = float("nan"), float("inf")


class FakeContext:
    def __init__(self, fail_at=None, accepts=True):
        self.fail_at, self.accepts, self.calls = fail_at, accepts, 0

    def set_input_shape(self, name, shape):
        self.shape = shape
        return self.accepts

    def get_tensor_shape(self, name):
        return self.shape

    def set_tensor_address(self, name, address):
        pass

    def execute_async_v3(self, handle):
        self.calls += 1
        return self.calls != self.fail_at  # one failure only, so no later call can report it instead


def test_rejected_shape_and_failed_execute_raise():
    bench_trt.set_shape(FakeContext(), "x", (1, 3))
    bench_trt.execute(FakeContext(), 0)
    with pytest.raises(RuntimeError, match=r"does not accept shape \(9, 3\) for x"):
        bench_trt.set_shape(FakeContext(accepts=False), "x", (9, 3))
    with pytest.raises(RuntimeError, match="execute_async_v3 failed"):
        bench_trt.execute(FakeContext(fail_at=1), 0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="bench_batch times with CUDA events")
def test_bench_batch_stops_on_a_failed_run():
    engine = SimpleNamespace(get_tensor_dtype=lambda name: trt.DataType.FLOAT)

    def run(ctx):
        return bench_trt.bench_batch(engine, ctx, "x", "y", batch=1, imgsz=8, warmup=2, iters=3)

    good = FakeContext()
    pure, io = run(good)
    assert len(pure) == len(io) == 3
    per_mode = good.calls // 2
    for fail_at in (1, per_mode, per_mode + 1, 2 * per_mode):  # first and last call of pure, then of io
        with pytest.raises(RuntimeError, match="execute_async_v3 failed"):
            run(FakeContext(fail_at=fail_at))
    with pytest.raises(RuntimeError, match="does not accept shape"):
        run(FakeContext(accepts=False))


class FakeRunner:
    """Doubles its input; the replay adds `error` to one output value, in the last of verify()'s rounds only."""
    stream = None

    def __init__(self, error=0.0, engine_error=0.0):
        self.d_in, self.d_out = torch.zeros(1, 4), torch.zeros(1, 4)
        self.error, self.engine_error, self.replays = error, engine_error, 0

    def enqueue(self):
        self.d_out.copy_(self.d_in * 2)
        self.d_out[0, 1] += self.engine_error

    def replay(self):
        self.enqueue()
        self.replays += 1
        if self.replays == 3:
            self.d_out[0, 2] += self.error


@pytest.fixture(autouse=True)
def no_stream(monkeypatch):
    real = torch.cuda.stream
    monkeypatch.setattr(torch.cuda, "stream", lambda s: nullcontext() if s is None else real(s))


def test_verify_measures_the_difference():
    assert bench_cuda_graph.verify(FakeRunner()) == 0
    assert bench_cuda_graph.verify(FakeRunner(error=0.5)) == pytest.approx(0.5)


@pytest.mark.parametrize("error", [nan, inf, -inf])
def test_verify_does_not_hide_nan_or_inf_in_the_graph_output(error):
    # regression: max(0.0, nan) is 0.0, so a graph that produced nan used to pass
    assert bench_cuda_graph.verify(FakeRunner(error=error)) == inf


@pytest.mark.parametrize("error", [nan, inf])
def test_verify_rejects_an_engine_with_non_finite_output(error):
    with pytest.raises(AssertionError, match="nan or inf"):
        bench_cuda_graph.verify(FakeRunner(engine_error=error))

# Output check and mode comparison of bench_e2e.py with stand-in pipelines. No GPU needed.
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("tensorrt")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from bench_e2e import check_pipelines, compare_modes  # noqa: E402


class FakePipeline:
    def __init__(self, error=0.0, dead=False):
        self.error, self.dead = error, dead
        self.h_out = torch.zeros(1, 6, 1)

    def poison(self):
        self.h_out.fill_(7)

    def run(self, scores):
        if not self.dead:
            self.h_out[:, 4:] = scores + self.error


def check(**pipes):
    requests = [torch.tensor([[[0.9], [0.1]]]), torch.tensor([[[0.2], [0.8]]]),
                torch.zeros(1, 2, 1)]  # the last image is empty
    check_pipelines({(name,): pipe for name, pipe in pipes.items()}, requests,
                    lambda scores: scores.amax(-1), count=2)


def test_check_accepts_small_differences():
    check(a=FakePipeline(), b=FakePipeline(error=0.02))


@pytest.mark.parametrize("bad", [FakePipeline(dead=True), FakePipeline(error=0.2), FakePipeline(error=float("nan"))])
def test_check_exits_and_names_the_wrong_pipeline(bad):
    with pytest.raises(SystemExit, match="wrong output.*: bad\\."):
        check(good=FakePipeline(), bad=bad)


def test_check_refuses_images_without_objects():
    with pytest.raises(AssertionError, match="clear object"):
        check_pipelines({("a",): FakePipeline()}, [torch.zeros(1, 2, 1)], lambda scores: scores.amax(-1))


def test_compare_modes():
    base = [1.0, 1.1, 1.0, 1.2, 1.0, 1.1, 1.0, 1.0, 1.1, 1.0]
    slower = [x * 1.5 for x in base]
    slightly = [x * 1.02 for x in base]  # consistent, but too small to matter
    erratic = [0.9, 0.9, 0.9, 0.9, 1.5, 1.5, 1.5, 1.5, 1.5, 1.5]  # slower in the median, but not reliably
    assert compare_modes({"slower": slower, "base": base}) == ("base", [])
    assert compare_modes({"base": base, "slightly": slightly, "erratic": erratic}) == ("base", ["slightly", "erratic"])

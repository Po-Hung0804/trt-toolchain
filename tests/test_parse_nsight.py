# Parser logic on a small hand-made database with the columns of a real nsys export. No GPU needed.
import sqlite3
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import parse_nsight  # noqa: E402

PID = 5 << 24
TID = PID | 77
MS = 1_000_000


def make_trace(path, graph=False):
    db = sqlite3.connect(path)
    db.executescript("""
        CREATE TABLE StringIds (id INTEGER, value TEXT);
        CREATE TABLE NVTX_EVENTS (start INTEGER, end INTEGER, text TEXT, textId INTEGER, globalTid INTEGER, domainId INTEGER);
        CREATE TABLE CUPTI_ACTIVITY_KIND_RUNTIME (start INTEGER, end INTEGER, globalTid INTEGER, correlationId INTEGER);
        CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL (start INTEGER, end INTEGER, shortName INTEGER, globalPid INTEGER, correlationId INTEGER);
        CREATE TABLE CUPTI_ACTIVITY_KIND_MEMCPY (start INTEGER, end INTEGER, globalPid INTEGER, correlationId INTEGER);
        INSERT INTO StringIds VALUES (1, 'conv'), (2, 'frame');
    """)
    nvtx = lambda s, e, name, domain=0: db.execute(  # noqa: E731
        "INSERT INTO NVTX_EVENTS VALUES (?,?,?,?,?,?)",
        (s * MS, e * MS, None if name == "frame" else name, 2 if name == "frame" else None, TID, domain))
    call = lambda t, corr: db.execute(  # noqa: E731
        "INSERT INTO CUPTI_ACTIVITY_KIND_RUNTIME VALUES (?,?,?,?)", (int(t * MS), int(t * MS) + 1000, TID, corr))
    kernel = lambda s, e, corr: db.execute(  # noqa: E731
        "INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES (?,?,1,?,?)", (int(s * MS), int(e * MS), PID, corr))

    call(1, 1)
    kernel(1, 2, 1)  # warm-up, outside any frame
    nvtx(10, 30, "frame")
    nvtx(10, 12, "upload")
    nvtx(12, 20, "inference")
    nvtx(20, 30, "sync")
    nvtx(13, 14, "frame", domain=3)  # same name in a library's domain must be ignored
    call(11, 2)
    db.execute("INSERT INTO CUPTI_ACTIVITY_KIND_MEMCPY VALUES (?,?,?,?)", (12 * MS, 14 * MS, PID, 2))
    if graph:  # one call starts all kernels
        call(13, 3)
        for s, e in ((14, 16), (15, 17), (18, 19)):
            kernel(s, e, 3)
    else:
        call(13, 3)
        call(13.5, 4)
        call(19, 5)
        kernel(14, 16, 3)
        kernel(15, 17, 4)  # overlaps on another stream, counts once
        kernel(21, 23, 5)  # starts after the inference range ended, launched 2 ms after the GPU ran dry
    db.commit()
    db.close()


def test_summary(tmp_path):
    make_trace(tmp_path / "t.sqlite")
    s = parse_nsight.summarize(tmp_path / "t.sqlite")
    assert s["frames"] == 1 and s["kernels"] == 3 and s["infer_launch_calls"] == 3
    assert (s["frame_ms"], s["span_ms"], s["busy_ms"]) == (20, 11, 7)
    assert (s["idle_late_launch_ms"], s["idle_queued_ms"]) == (4, 0)
    assert (s["inference_span_ms"], s["inference_busy_ms"], s["upload_busy_ms"]) == (9, 5, 2)
    assert s["inference_cpu_ms"] == 8 and s["sync_busy_ms"] == 0


def test_graph_launches_once_and_gap_is_queued(tmp_path):
    make_trace(tmp_path / "g.sqlite", graph=True)
    s = parse_nsight.summarize(tmp_path / "g.sqlite")
    assert s["infer_kernels"] == 3 and s["infer_launch_calls"] == 1
    assert (s["idle_late_launch_ms"], s["idle_queued_ms"]) == (0, 1)


def test_graph_recorded_as_one_block(tmp_path, capsys):
    # --graph-trace graph: a replay is one GRAPH_TRACE row instead of kernel rows
    make_trace(tmp_path / "b.sqlite", graph=True)
    with sqlite3.connect(tmp_path / "b.sqlite") as db:
        db.execute("DELETE FROM CUPTI_ACTIVITY_KIND_KERNEL WHERE correlationId = 3")
        db.execute("CREATE TABLE CUPTI_ACTIVITY_KIND_GRAPH_TRACE "
                   "(start INTEGER, end INTEGER, globalPid INTEGER, correlationId INTEGER)")
        db.execute("INSERT INTO CUPTI_ACTIVITY_KIND_GRAPH_TRACE VALUES (?,?,?,?)", (14 * MS, 19 * MS, PID, 3))
    s = parse_nsight.summarize(tmp_path / "b.sqlite")
    assert s["graph_blocks"] and s["infer_launch_calls"] == 1 and s["inference_busy_ms"] == 5 and s["busy_ms"] == 7
    parse_nsight.report([s])
    assert "not recorded" in capsys.readouterr().out


def test_activity_without_api_call_is_reported(tmp_path, capsys):
    make_trace(tmp_path / "t.sqlite")
    parse_nsight.report([parse_nsight.summarize(tmp_path / "t.sqlite")])
    assert "WARNING" not in capsys.readouterr().out
    with sqlite3.connect(tmp_path / "t.sqlite") as db:
        db.execute("DELETE FROM CUPTI_ACTIVITY_KIND_RUNTIME WHERE correlationId = 4")
    s = parse_nsight.summarize(tmp_path / "t.sqlite")
    assert s["unmatched"] == 1 and s["kernels"] == 2
    parse_nsight.report([s])
    assert "1 GPU activities have no matching API call" in capsys.readouterr().out


def test_csv_and_report(tmp_path, capsys):
    make_trace(tmp_path / "t.sqlite")
    s = parse_nsight.summarize(tmp_path / "t.sqlite")
    parse_nsight.report([s])
    for _ in range(2):
        parse_nsight.write_csv([s], tmp_path / "out.csv")
    assert "late launch" in capsys.readouterr().out
    lines = (tmp_path / "out.csv").read_text().splitlines()
    assert len(lines) == 3 and lines[0].startswith("trace,frames,kernels")


def test_trace_without_frames_fails_loudly(tmp_path):
    make_trace(tmp_path / "t.sqlite")
    with sqlite3.connect(tmp_path / "t.sqlite") as db:
        db.execute("DELETE FROM NVTX_EVENTS")
    with pytest.raises(SystemExit, match="no 'frame'"):
        parse_nsight.summarize(tmp_path / "t.sqlite")


def test_merge():
    assert parse_nsight.merge([(5, 6), (0, 2), (1, 3), (3, 4)]) == [[0, 4], [5, 6]]

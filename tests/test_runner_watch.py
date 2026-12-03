"""Tests for syncretize watch, the live view of runs."""

import asyncio
import os
import shutil
import subprocess
from datetime import datetime, timedelta, timezone

import pytest
import yaml
from rich.console import Console
from test_runner import cloudy_run

from syncretize.runner import watch
from syncretize.runner.status import read_yaml, section_status, stall_reason
from syncretize.runner.watch import (
    WatchApp,
    Watcher,
    _AllGrids,
    _Details,
    _failures,
    _point,
    _squeue_rows,
    find_runs,
    summary,
)


@pytest.fixture(scope="module")
def work_dir(tmp_path_factory):
    """A finished local run of two Cloudy sections, each with 3 failures.

    Shared by the tests here, which only read it.
    """
    tmp_path = tmp_path_factory.mktemp("run")
    density = tmp_path / "density.yaml"
    density.write_text(yaml.safe_dump({"hydrogen_density": 100.0}))
    with pytest.MonkeyPatch.context() as monkeypatch:
        section, _ = cloudy_run(
            tmp_path,
            monkeypatch,
            {"1_3": "fail", "2_5": "no_lines", "3_1": "no_output"},
            more={
                "Cloudy2": {
                    "config": "c23.01-sps-grid_limited",
                    "extra_config": str(density),
                }
            },
        )
        section.runner.run(local=True)
    return str(tmp_path / "work")


#: A run's Cloudy workers, as squeue lists them
JOBS = [
    ["1", "serial", "R1-test-C1-Cloudy"]
    + ["RUNNING", "1:00", "20:00", "1", "m1"]
]


def test_watch_once_prints_a_summary(work_dir):
    """--once prints each section's summary, and the Slurm queue's rows."""
    view = Watcher(work_dir).read()
    console = Console(record=True, width=120)
    console.print(summary(view))
    text = console.export_text()
    for expected in (
        "378/384 grid points",
        "Failed models (3)",
        "1_3",
        "grid_limited",
    ):
        assert expected in text

    # One section at a time, each with its own log
    assert [s["label"] for s in view["sections"]] == ["C1", "C2"]
    log = view["sections"][1]["log_new"]
    assert any("[C2 " in line for line in log)
    assert not any("[C1 " in line for line in log)

    # The Slurm queue, without squeue
    snapshot = view["sections"][0]
    assert _squeue_rows(snapshot) == ([], "Slurm queue (no squeue here)")
    rows, title = _squeue_rows({**snapshot, "squeue": JOBS})
    assert len(rows) == 1 and "1 running" in title


def test_watch_panels_and_details(work_dir):
    """The watch app's panels, full screen views and details open."""

    async def drive():
        app = WatchApp(work_dir, interval=0.5)
        async with app.run_test(size=(140, 45)) as pilot:
            await pilot.pause(1.5)
            section = app._current()
            assert section.panel("failed").row_count == 3
            assert section.panel("rounds").row_count == 1
            assert len(section.panel("log").lines) > 10
            # The Slurm queue opens, Enter shows a job, and it closes
            app.watcher._all_jobs = lambda every: JOBS
            await pilot.press("s")
            await pilot.pause(0.5)
            assert app.watcher.show_squeue
            await pilot.press("enter")
            await pilot.pause(0.2)
            assert isinstance(app.screen, _Details)
            await pilot.press("escape")
            await pilot.pause(0.2)
            await pilot.press("s")
            await pilot.pause(0.2)
            assert not app.watcher.show_squeue
            await pilot.press("r")
            await pilot.pause(0.2)
            assert app.screen.maximized is section.panel("running")
            await pilot.press("r")
            await pilot.press("l")
            await pilot.pause(0.2)
            assert app.screen.maximized is section.panel("log")
            await pilot.press("l")
            # Enter on a failed model shows its details over the page, and
            # on the log shows it full screen; rounds aren't focused
            assert not section.panel("rounds").can_focus
            section.panel("failed").focus()
            await pilot.pause(0.1)
            enter = app.screen.active_bindings["enter"].binding
            assert enter.description == "Model details"
            await pilot.press("enter")
            await pilot.pause(0.5)
            assert isinstance(app.screen, _Details)
            console = Console(record=True, width=120)
            console.print(app.screen.build())
            details = console.export_text()
            assert "Its attempts (" in details and "failed" in details
            await pilot.press("escape")
            await pilot.pause(0.2)
            assert not isinstance(app.screen, _Details)
            section.panel("log").focus()
            await pilot.press("enter")
            await pilot.pause(0.2)
            assert app.screen.maximized is section.panel("log")
            await pilot.press("enter", "q")

    asyncio.run(drive())


def test_watch_switches_sections_and_sorts_grids(work_dir):
    """Number keys switch sections; the all grids page sorts and picks."""

    async def drive():
        app = WatchApp(work_dir, interval=0.5)
        async with app.run_test(size=(140, 45)) as pilot:
            await pilot.pause(1.5)
            switcher = app.query_one("#sections")
            assert app._current() is switcher.visible_content
            first = switcher.current
            await pilot.press("2")
            assert switcher.current != first
            await pilot.press("1")
            assert switcher.current == first
            # The all grids page lists both, and Enter shows the one picked
            await pilot.press("g")
            await pilot.pause(0.5)
            rows = app.grid_rows()
            assert [cells[7].split()[0] for _, cells, _ in rows] == [
                "C1",
                "C2",
            ]
            # o sorts by the next column, O reverses, and the place order
            # comes back after the last
            page = app.screen
            await pilot.press("o", "O")
            assert page.sorts["view"] == [1, True]
            for _ in range(7):
                await pilot.press("o")
            assert page.sorts["view"] == [0, False]
            await pilot.press("down", "enter")
            await pilot.pause(0.5)
            assert switcher.current == rows[1][0]
            await pilot.press("q")

    asyncio.run(drive())


def test_watch_a_directory_of_runs(work_dir, tmp_path):
    """A directory of runs opens on every grid, the finished apart."""
    # A copy, since the run's state is changed below
    work_dir = shutil.copytree(work_dir, tmp_path / "work")
    work_dir = str(work_dir)
    runs = tmp_path / "runs"
    for name, run_work_dir in (("a", work_dir), ("b", "work")):
        (runs / name).mkdir(parents=True)
        (runs / name / "run.yaml").write_text(
            yaml.safe_dump({"Run": {"work_dir": run_work_dir}})
        )
    other = runs / "b"
    found = find_runs(str(runs))
    assert (found["active"], found["done"], found["waiting"]) == (
        [],
        [work_dir],
        [str(other / "work")],
    )
    assert found["runs"][work_dir][0] == "done"
    state = yaml.safe_load((tmp_path / "work" / "state.yaml").read_text())
    (tmp_path / "work" / "state.yaml").write_text(
        yaml.safe_dump({**state, "next": "cloudy"})
    )
    (other / "work").mkdir()
    (other / "work" / "state.yaml").write_text(
        yaml.safe_dump({"name": "other", "next": "start"})
    )

    # Every section done but not the run (its last assembly died) stalls it
    assert find_runs(str(runs))["runs"][work_dir][0] == "stalled"

    async def drive():
        app = WatchApp(interval=0.5, directory=str(runs))
        async with app.run_test(size=(140, 45)) as pilot:
            await pilot.pause(1.5)
            assert isinstance(app.screen, _AllGrids)
            # The finished grids are apart from those under way
            grids = [
                (cells[6], cells[7].split()[:1])
                for _, cells, _ in app.grid_rows()
            ]
            assert grids == [("other", [])]
            finished = [
                cells[5].split()[0] for _, cells, _, _ in app.finished_rows()
            ]
            assert finished == ["C1", "C2"]
            text = app.overview(118).plain
            assert "1 runs running" in text and "1 stalled" in text
            assert "grids done" in text
            # Enter on a finished grid of a run under way shows its view
            app.screen.query_one(".finished").focus()
            await pilot.press("down", "enter")
            await pilot.pause(0.5)
            assert not isinstance(app.screen, _AllGrids)
            assert app._shown() == work_dir
            await pilot.press("q")

    asyncio.run(drive())


def test_status_tells_a_stalled_section():
    """A section whose next job has gone from Slurm has stalled."""

    def submitted(ago):
        when = datetime.now(timezone.utc) - timedelta(seconds=ago)
        return when.isoformat(timespec="seconds")

    old = {"stage": "finish", "job": "12", "submitted": submitted(3600)}
    state = {"next": "finish", "next_job": "12", "jobs": [old]}
    assert section_status(state, {"12"}) == "running"
    assert section_status(state, None) == "running"  # no Slurm to ask
    assert section_status(state, set()) == "stalled"
    assert stall_reason(state) == "finish job 12 ended without running"
    # A job failing says why
    old["outcome"] = "failed: RuntimeError('sbatch refused')"
    assert "sbatch refused" in stall_reason(state)
    # A job just submitted may not be listed yet
    new = {"stage": "finish", "job": "13", "submitted": submitted(10)}
    state = {"next": "finish", "next_job": "13", "jobs": [old, new]}
    assert section_status(state, set()) == "running"
    for stage in ("done", "walltime", "review"):
        assert section_status({"next": stage}, set()) == stage


def test_watch_reads_state_again_only_once_changed(tmp_path):
    """A state file is parsed again only once it has been replaced."""
    path = tmp_path / "state.yaml"
    path.write_text("next: finish\n")
    first = read_yaml(str(path))
    assert first == {"next": "finish"} and read_yaml(str(path)) is first
    # Saved as the Runner does, by replacing the file
    (tmp_path / "state.yaml.tmp").write_text("next: assemble\n")
    os.replace(tmp_path / "state.yaml.tmp", path)
    assert read_yaml(str(path)) == {"next": "assemble"}
    assert read_yaml(str(tmp_path / "missing.yaml")) == {}


def test_watch_keeps_only_ended_jobs_from_sacct(monkeypatch):
    """An array with a task still going isn't recorded as ended."""
    out = "1_0|COMPLETED\n1_1|SUSPENDED\n2|CANCELLED by 5\n2_1|TIMEOUT\n"
    monkeypatch.setattr(
        watch.subprocess,
        "run",
        lambda *args, **kwargs: subprocess.CompletedProcess(args, 0, out, ""),
    )
    assert watch._sacct(["1", "2"]) == {"2": {"CANCELLED": 1, "TIMEOUT": 1}}


def test_watch_failures_leave_out_perturbed_runs():
    """Perturbed runs given up on aren't listed as failed models.

    They're interpolated past, so aren't failures of the grid.
    """
    records = [
        {"model": "3_1", "attempt": 3, "requeued": False, "reason": "x"},
        {"model": "3_1p0+1", "attempt": 3, "requeued": False, "reason": "y"},
        {"model": "4_2", "attempt": 1, "requeued": True, "reason": "z"},
    ]
    snapshot = {"state": {"failures": {"1_1": "w"}}, "records": records}
    assert _failures(snapshot) == {"1_1": "w", "3_1": "x"}


def test_watch_shows_runs_at_their_grid_point():
    """Perturbed and remedied runs show their grid point's values."""
    points = {"incident": {"values": [[0.1], [0.2]]}}
    columns = [("age", False, "incident", 0)]
    for model in ("1_3", "1_3p0-1", "1_3r1"):
        assert _point(points, model, columns) == ["0.2"]

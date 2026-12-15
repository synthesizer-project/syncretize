"""Tests for writing Cloudy inputs and assembling a grid from the outputs.

The Cloudy outputs are written by hand (see ``_write_outputs``), the way
Cloudy 23 writes them, so the whole path from an incident grid to the
assembled grid runs without Cloudy.
"""

import json
import math
from pathlib import Path

import h5py
import numpy as np
import pytest
from unyt import Angstrom, Hz, dimensionless, erg, s, yr

from syncretize.grid_io import GridFile

pytest.importorskip("synthesizer.grid")

from syncretize.cloudy import cloudy17, cloudy23, cloudy25, cloudy_module
from syncretize.cloudy.create_cloudy_input_grid import create_cloudy_inputs
from syncretize.cloudy.create_synthesizer_grid import (
    QUALITY,
    create_synthesizer_grid,
)
from syncretize.cloudy.utils import (
    OUTPUT_LAMS_DIR,
    below_ionising_threshold,
    get_grid_props_cloudy,
)

#: The Cloudy parameter file: 48 photoionisation models per incident point,
#: and an ionising luminosity threshold of 37
PARAMS = "c23.01-sps-grid_limited"


@pytest.fixture(autouse=True)
def _in_tmp_path(tmp_path, monkeypatch):
    """Run in tmp_path, where the .failures file is written."""
    monkeypatch.chdir(tmp_path)


def _write_incident_grid(grid_dir, faint=False):
    """Write a 2 x 2 (age, metallicity) incident grid.

    Args:
        grid_dir (pathlib.Path)
            The directory to write it in.
        faint (bool)
            Make the oldest, most metal rich point too faint in ionising
            photons to run through Cloudy.

    Returns:
        str
            The grid's name.
    """
    lam = np.geomspace(10, 1e6, 2000)
    ages, metallicities = np.array([1e6, 1e7]), np.array([0.001, 0.02])
    spectra = np.array(
        [
            [
                1e20
                * (lam / 1e3) ** 2
                * np.exp(-912e6 * (1 + 10 * z) / a / lam)
                for z in metallicities
            ]
            for a in ages
        ]
    )
    if faint:
        spectra[1, 1] *= 1e-20
    grid = GridFile(str(grid_dir / "fake-sps.hdf5"))
    grid.write_grid_common(
        axes={
            "ages": ages * yr,
            "metallicities": metallicities * dimensionless,
        },
        wavelength=lam * Angstrom,
        spectra={"incident": spectra * erg / s / Hz},
        log_on_read={"ages": True, "metallicities": False},
        model={"sps_name": "fake"},
    )
    grid.add_specific_ionising_lum()
    return "fake-sps"


def _write_lams(directory, lams):
    """Save wavelengths as get_cloudy_lams does (lams.cont, reddest first)."""
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "lams.cont").write_text(
        "\n".join(f"{lam:.18e}\t1.0" for lam in np.sort(lams)[::-1]) + "\n"
    )


def _create_inputs(name, grid_dir, cloudy_dir, extra=None, output_lams=None):
    """Write the Cloudy inputs, with Cloudy's wavelengths saved beforehand.

    create_cloudy_inputs reuses a saved lams.cont rather than run Cloudy, so
    these are the wavelengths _write_outputs writes.

    Args:
        name (str)
            The incident grid's name.
        grid_dir, cloudy_dir (pathlib.Path)
            Where the incident grid is and where the inputs go.
        extra (str)
            An extra Cloudy parameter file, if any.
        output_lams (np.ndarray)
            The output resolution's wavelengths, if the extra parameter file
            sets output_resolution.

    Returns:
        (str, int, int)
            As create_cloudy_inputs.
    """
    runs = cloudy_dir / f"{name}_cloudy-{PARAMS}"
    if extra is not None:
        runs = Path(f"{runs}-{Path(extra).stem}")
    _write_lams(runs, 1e6 * 1e-5 ** (np.arange(500) / 499))
    if output_lams is not None:
        _write_lams(runs / OUTPUT_LAMS_DIR, output_lams)
    return create_cloudy_inputs(
        name, str(grid_dir), str(cloudy_dir), PARAMS, "no-cloudy", extra
    )


def _write_outputs(directory, name, behaviour="ok", scale=1.0, lines=1.0):
    """Write what Cloudy 23 would for run <name> in an incident directory.

    Args:
        directory (pathlib.Path)
            The incident point's directory, holding linelist.dat.
        name (str)
            The run's name, e.g. "3" or "3r1".
        behaviour (str)
            "ok", "fail" (crash), "warn" (finish with a warning) or "nzone"
            (finish, stopped by the zone limit).
        scale (float)
            Scale the run's continua and lines by this.
        lines (float)
            Scale its lines (only) by this too.
    """
    run = directory / name
    out = [" Start Iteration Number 2\n"]
    if behaviour == "fail":
        out.append(" [Stop in cdMain, something went wrong]\n")
        Path(f"{run}.out").write_text("".join(out))
        return
    if behaviour == "nzone":
        out.append(
            "W-Calculation stopped because default number of zones "
            "reached.\n >>>> The calculation stopped for unintended "
            "reasons.\n"
        )
    if behaviour in ("warn", "nzone"):
        out.append(" Cloudy ends: 1400 zones, 2 iterations, 1 warning.\n")
        out.append(" [Stop in cdMain, something went wrong]\n")
    else:
        out.append(" Cloudy ends: 10 zones, 2 iterations.\n")
        out.append(" [Stop in cdMain, Cloudy exited OK]\n")
    Path(f"{run}.out").write_text("".join(out))

    # Continua (wavelength and 8 nu L_nu columns, blue last) and the albedo
    cont, refl = [], []
    for k in range(500):
        lam = 1e6 * 1e-5 ** (k / 499)
        incident = 1e40 * (lam / 1e3) ** -1 * math.exp(-300 / lam)
        columns = [lam] + [
            scale * f * incident
            for f in (1, 0.5, 0.1, 0.6, 0.01, 0.61, 0, 0.01)
        ]
        cont.append("\t".join(f"{x:.18e}" for x in columns))
        refl.append("\t".join(f"{x:.18e}" for x in [lam] * 4 + [0.01]))
    Path(f"{run}.cont").write_text("\n".join(cont) + "\n")
    Path(f"{run}.refl").write_text("\n".join(refl) + "\n")

    # Every line of the line list, each brighter than the last
    ids = filter(None, (directory / "linelist.dat").read_text().split("\n"))
    Path(f"{run}.emergent_elin").write_text(
        "".join(
            f"{line_id}\t{lines * scale * 1e38 * (n + 1)}\n"
            for n, line_id in enumerate(ids)
        )
    )


def _assemble(
    tmp_path,
    behaviours=None,
    plans=(),
    faint=False,
    extra=None,
    output_lams=None,
    **kwargs,
):
    """Write the inputs, Cloudy's outputs, and assemble the grid.

    Args:
        behaviours (dict)
            Each model ("<i>_<j>") not run cleanly: its behaviour (see
            _write_outputs).
        plans (iterable of (str, dict, dict))
            Runs other than the grid's own: each (plan file name, plan,
            {run name ("<i>/<name>"): line scale}).
        faint (bool)
            Put one incident point below the ionising threshold.
        extra (str)
            An extra Cloudy parameter file, if any.
        output_lams (np.ndarray)
            The output resolution's wavelengths, if extra sets
            output_resolution.
        kwargs
            Passed to create_synthesizer_grid.

    Returns:
        (str, str)
            The assembled grid's path, and the Cloudy run directory.
    """
    grid_dir, cloudy_dir = tmp_path / "grids", tmp_path / "cloudy"
    grid_dir.mkdir(parents=True)
    name = _write_incident_grid(grid_dir, faint=faint)
    new_grid_name, n_incident, n_photo = _create_inputs(
        name, grid_dir, cloudy_dir, extra, output_lams
    )
    runs = cloudy_dir / new_grid_name
    for i in range(n_incident):
        for j in range(n_photo):
            if (runs / str(i) / f"{j}.in").exists():
                behaviour = (behaviours or {}).get(f"{i}_{j}", "ok")
                _write_outputs(runs / str(i), str(j), behaviour)
    for plan_file, plan, plan_runs in plans:
        (runs / plan_file).write_text(json.dumps(plan))
        for run, line_scale in plan_runs.items():
            i, run_name = run.split("/")
            _write_outputs(runs / i, run_name, lines=line_scale)
    kwargs.setdefault("include_spectra", True)
    path = create_synthesizer_grid(
        str(grid_dir), str(cloudy_dir), name, PARAMS, extra, **kwargs
    )
    return path, str(runs)


def _model(path, model):
    """A model's index in an assembled grid: (age, Z, then the Cloudy axes).

    Args:
        path (str)
            The assembled grid.
        model (str)
            "<i>_<j>".
    """
    i, j = (int(n) for n in model.split("_"))
    with h5py.File(path) as hdf:
        names = list(hdf.attrs["axes"])[2:]
        values = {name: hdf["axes"][name][...] for name in names}
    # The photoionisation models in the order the inputs were written
    index_list = get_grid_props_cloudy(names, values, verbose=False)[-1]
    return np.unravel_index(i, (2, 2)) + tuple(index_list[j])


def test_a_clean_grid(tmp_path):
    """Every point is clean, with finite spectra and lines."""
    path, _ = _assemble(tmp_path)
    with h5py.File(path) as hdf:
        assert hdf["quality"].shape == (2, 2) + hdf["quality"].shape[2:]
        assert np.all(hdf["quality"][...] == 0)
        assert np.all(hdf["failures"][...] == 0)
        assert np.all(hdf["below_threshold"][...] == 0)
        assert np.all(np.isfinite(hdf["spectra/nebular"][...]))
        assert np.all(np.isfinite(hdf["lines/luminosity"][...]))
        assert json.loads(hdf["quality"].attrs["bits"]) == QUALITY
        # The incident grid's provenance is copied over, with the Cloudy
        # version the models ran with
        assert "IncidentGrid" in hdf and "CloudyBuild" in hdf


def test_cloudy_caveats_and_failures_are_flagged(tmp_path):
    """Warnings and unintended stops are kept and flagged; crashes are NaN."""
    behaviours = {"0_1": "fail", "0_2": "warn", "0_3": "nzone"}
    path, _ = _assemble(tmp_path, behaviours)
    with h5py.File(path) as hdf:
        quality = hdf["quality"][...]
        lines = hdf["lines/luminosity"][...]
        failures = hdf["failures"][...]
    failed, warned, stopped = (_model(path, m) for m in ("0_1", "0_2", "0_3"))
    assert quality[failed] == QUALITY["failed"] and failures[failed] == 1
    assert np.all(np.isnan(lines[failed]))
    assert quality[warned] == QUALITY["warnings"]
    assert quality[stopped] == QUALITY["unintended_stop"]
    for point in (warned, stopped):
        assert np.all(np.isfinite(lines[point]))
    assert np.count_nonzero(quality) == 3 and failures.sum() == 1


def test_crashes_are_remedied_or_interpolated(tmp_path):
    """A crash is made from its remedied run, or between perturbed runs."""
    remedies = {
        "1_4": [
            {"name": "4r1", "changes": {"grain_qheat": False}},
        ]
    }
    # 1_5's hydrogen density perturbed either side, a quarter of the way
    # from the lower run to the upper (in log10)
    perturb = {
        "1_5": {
            "hydrogen_density": {
                "log": True,
                "x": 2.25,
                "minus": {"level": 1, "name": "5p0-1", "x": 2.0},
                "plus": {"level": 1, "name": "5p0+1", "x": 3.0},
            }
        }
    }
    path, _ = _assemble(
        tmp_path,
        {"1_4": "fail", "1_5": "fail"},
        plans=[
            ("remedies.json", remedies, {"1/4r1": 1.0}),
            ("perturb.json", perturb, {"1/5p0-1": 1.0, "1/5p0+1": 5.0}),
        ],
    )
    with h5py.File(path) as hdf:
        quality = hdf["quality"][...]
        lines = hdf["lines/luminosity"][...]
        interpolated = hdf["interpolated"][...]
        assert json.loads(hdf["quality"].attrs["remedies"]) == [
            {"grain_qheat": False}
        ]
    remedied, between, clean = (_model(path, m) for m in ("1_4", "1_5", "1_6"))
    assert quality[remedied] == QUALITY["remedied"]
    assert np.allclose(lines[remedied], lines[clean])
    assert quality[between] == QUALITY["interpolated"]
    assert interpolated[between] == 1
    # A quarter of the way from the lower run to the upper, whose lines are
    # 5 times brighter: twice the clean run's
    assert np.allclose(lines[between], 2 * lines[clean])


def test_points_below_the_ionising_threshold_arent_run(tmp_path):
    """A point too faint in ionising photons gets no inputs, and is marked."""
    path, runs = _assemble(tmp_path, faint=True)
    # The faint point is incident point 3 (oldest, most metal rich)
    assert not list(Path(runs, "3").glob("*.in"))
    assert list(Path(runs, "0").glob("*.in"))
    with h5py.File(path) as hdf:
        below = hdf["below_threshold"][...]
        assert np.all(below[1, 1] == 1) and below.sum() == below[1, 1].size
        assert np.all(hdf["quality"][1, 1] == 0)
        assert np.all(hdf["failures"][...] == 0)
        assert np.all(hdf["lines/luminosity"][1, 1] == 0)


def test_lines_only_grids_are_normalised_by_each_runs_q(tmp_path):
    """Lines-only grids are normalised like spectra grids, unless asked."""
    spectra, _ = _assemble(tmp_path / "spectra")
    lines_only, _ = _assemble(tmp_path / "lines", include_spectra=False)
    raw, _ = _assemble(
        tmp_path / "raw", include_spectra=False, norm_by_q=False
    )
    with h5py.File(spectra) as a, h5py.File(lines_only) as b:
        assert "spectra" not in b
        assert np.allclose(
            a["lines/luminosity"][...], b["lines/luminosity"][...]
        )
        normalised = b["lines/luminosity"][...]
    with h5py.File(raw) as c:
        assert not np.allclose(normalised, c["lines/luminosity"][...])


def test_cloudy_module_picks_the_version():
    assert cloudy_module("c17.03") is cloudy17
    assert cloudy_module("c23.01") is cloudy23
    assert cloudy_module("c25.00") is cloudy25
    with pytest.raises(ValueError, match="Unknown Cloudy version"):
        cloudy_module("c99.00")


def test_below_threshold_needs_no_q_without_a_threshold(tmp_path):
    """A grid with no Q dataset is fine when no threshold is set."""
    grid = GridFile(str(tmp_path / "no-q.hdf5"))
    grid.write_grid_common(
        axes={"ages": np.array([1e6, 1e7]) * yr},
        wavelength=np.array([500.0, 1000.0]) * Angstrom,
        spectra={"incident": np.ones((2, 2)) * erg / s / Hz},
        log_on_read={"ages": True},
        model={"sps_name": "fake"},
    )
    below = below_ionising_threshold(grid.filepath, None)
    assert below.shape == (2,) and not below.any()


def test_grain_quantum_heating_can_be_turned_off(tmp_path):
    """grain_qheat: false adds "no qheat" to the grains commands."""
    grid_dir, cloudy_dir = tmp_path / "grids", tmp_path / "cloudy"
    grid_dir.mkdir()
    name = _write_incident_grid(grid_dir)
    extra = tmp_path / "no-qheat.yaml"
    extra.write_text("grain_qheat: false\n")
    new_grid_name, _, _ = _create_inputs(name, grid_dir, cloudy_dir, extra)
    text = (cloudy_dir / new_grid_name / "0" / "0.in").read_text()
    grains = [line for line in text.splitlines() if line.startswith("grains")]
    assert grains and all("no qheat" in line for line in grains)


def test_spectra_are_written_at_the_output_resolution(tmp_path):
    """output_resolution resamples the spectra; lines are untouched."""
    native, _ = _assemble(tmp_path / "native")
    extra = tmp_path / "output.yaml"
    extra.write_text("output_resolution: 2.0\n")
    output_lams = np.geomspace(12, 8e5, 200)
    coarse, runs = _assemble(
        tmp_path / "coarse", extra=str(extra), output_lams=output_lams
    )
    with h5py.File(native) as a, h5py.File(coarse) as b:
        assert np.allclose(b["spectra/wavelength"][...], output_lams)
        assert b["CloudyParams"].attrs["output_resolution"] == 2.0
        assert np.array_equal(
            a["lines/luminosity"][...], b["lines/luminosity"][...]
        )
        assert np.array_equal(
            a["spectra/normalisation"][...], b["spectra/normalisation"][...]
        )
        # The light in each spectrum is kept, adding up the cells (as
        # spectres does) from 100 to 1e5 Angstrom
        for spec in ("incident", "transmitted", "nebular"):
            flux = []
            for hdf in (a, b):
                lam = hdf["spectra/wavelength"][...]
                lnu = hdf[f"spectra/{spec}"][...].reshape(-1, lam.size)
                edges = np.r_[lam[0], (lam[1:] + lam[:-1]) / 2, lam[-1]]
                cumulative = np.cumsum(lnu * np.diff(edges), axis=1)
                cumulative = np.c_[np.zeros(len(lnu)), cumulative]
                flux.append(
                    [
                        np.diff(np.interp([100, 1e5], edges, c))
                        for c in cumulative
                    ]
                )
            assert np.allclose(flux[1], flux[0], rtol=0.01), spec


def test_output_resolution_cant_be_finer_than_cloudys(tmp_path):
    """Asking for finer spectra than cloudy made is refused."""
    grid_dir, cloudy_dir = tmp_path / "grids", tmp_path / "cloudy"
    grid_dir.mkdir()
    name = _write_incident_grid(grid_dir)
    extra = tmp_path / "finer.yaml"
    extra.write_text("output_resolution: 0.5\n")
    with pytest.raises(ValueError, match="finer"):
        _create_inputs(name, grid_dir, cloudy_dir, str(extra))

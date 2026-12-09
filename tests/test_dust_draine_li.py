"""Tests for the Draine & Li dust opacity script (no downloads)."""

import math
from pathlib import Path

import h5py
import numpy as np
import pytest
from scipy.interpolate import interp1d

import syncretize.dust.create_dustextcurve_draine_li as dl

# np.trapezoid needs numpy >= 2 (not available on Python 3.8)
trapezoid = getattr(np, "trapezoid", None) or np.trapz

PARAMETER_FILES = Path(__file__).parents[1] / "parameter_files" / "dust"

# The densities (g cm^-3) of the released grids
DENSITIES = {
    "silicate": 3.5,
    "graphite": 2.24,
    "pah_ionised": 2.24,
    "pah_neutral": 2.24,
}

GRAIN_RADII = np.geomspace(1e-3, 10.0, 20)
PAH_RADII = np.geomspace(3.548e-4, 1e-2, 12)


def _synthetic_table(material, data_dir, download=False):
    """Smooth stand-in for a Draine table, wavelengths decreasing."""
    radii = PAH_RADII if material.startswith("pah") else GRAIN_RADII
    wav = np.geomspace(1e3, 1e-3, 40)
    x = 2 * np.pi * radii[np.newaxis, :] / wav[:, np.newaxis]
    Qext = 2 * x**2 / (1 + x**2)
    return {
        "radii": radii,
        "wav": wav,
        "Qext": Qext,
        "Qabs": 0.4 * Qext,
        "Qsca": 0.6 * Qext,
        "g": np.full_like(Qext, 0.3),
    }


@pytest.fixture
def synthetic_tables(monkeypatch):
    monkeypatch.setattr(dl, "load_optical_table", _synthetic_table)


def _densities(materials):
    """The released grids' densities of the given materials."""
    return {m: DENSITIES[m] for m in materials}


def _lognormal(a, sigma, materials=("silicate", "graphite"), **constants):
    """Checked parameters of a lognormal grid (Model, Constants, Axes)."""
    return dl.parse_params(
        {"shape": "lognormal", "materials": list(materials)},
        {"densities": _densities(materials), **constants},
        {"grain_size": a, "grain_size_sigma": sigma},
    )


def _powerlaw(a_min, a_max, materials=("silicate", "graphite"), **constants):
    """Checked parameters of a power-law grid (MRN unless power is given)."""
    return dl.parse_params(
        {"shape": "powerlaw", "materials": list(materials)},
        {"power": -3.5, "densities": _densities(materials), **constants},
        {"grain_size_min": a_min, "grain_size_max": a_max},
    )


def _write_param_file(path, model, constants, axes):
    """Write a parameter file in the Model/Constants/Axes/Sampling form."""
    lines = ["Model:"]
    lines += [f"  {key}: {value}" for key, value in model.items()]
    lines += ["Constants:"]
    lines += [f"  {key}: {value}" for key, value in constants.items()]
    lines += ["Axes:"]
    for name, entry in axes.items():
        lines += [f"  - name: {name}"]
        lines += [f"    {key}: {value}" for key, value in entry.items()]
    lines += ["Sampling:"]
    path.write_text("\n".join(lines) + "\n")
    return path


def test_restricted_weights_integrate_between_nodes_only():
    x = np.geomspace(1e-3, 1.0, 50)
    lo, hi = x[10], x[30]
    w = dl.restricted_trapezoid_weights(x, lo, hi)
    # trapezoid rule is exact for a linear integrand
    y = 2.0 * x * dl.MICRON_TO_CM
    expected = (hi**2 - lo**2) * dl.MICRON_TO_CM**2
    assert np.sum(w * y) == pytest.approx(expected, rel=1e-12)
    assert np.all(w[:10] == 0) and np.all(w[31:] == 0)
    # empty and NaN cells get no weight
    assert not np.any(dl.restricted_trapezoid_weights(x, hi, lo))
    assert not np.any(dl.restricted_trapezoid_weights(x, np.nan, hi))


def test_lognormal_a_axis_is_mass_median():
    a_m, sigma = 0.05, 0.7
    a = np.geomspace(1e-6, 1e4, 400001)
    mass_per_ln_a = a**4 * dl.lognormal_shape(a, a_m, sigma)
    cumulative = np.cumsum(mass_per_ln_a)
    median = a[np.searchsorted(cumulative, 0.5 * cumulative[-1])]
    assert median == pytest.approx(a_m, rel=1e-3)


def test_lognormal_mass_fraction_matches_numerical_integral():
    a_m, sigma, lo, hi = 0.004, 0.8, 1e-3, 1e-2
    a = np.geomspace(1e-7, 1e3, 200001)
    m = a**3 * dl.lognormal_shape(a, a_m, sigma)
    inside = (a >= lo) & (a <= hi)
    expected = trapezoid(m * inside, a) / trapezoid(m, a)
    frac = dl.lognormal_mass_fraction(lo, hi, a_m, sigma)
    assert frac == pytest.approx(expected, rel=1e-4)


@pytest.mark.parametrize(
    "a_m, sigma, lo, hi",
    [
        # PAH table range far below the peak (the in-table mass is ~1.6e-20)
        (0.1, 0.25, 3.548e-4, 1e-2),
        # grain table range far above the peak
        (1e-5, 0.25, 1e-3, 10.0),
    ],
)
def test_lognormal_mass_fraction_in_far_tail(a_m, sigma, lo, hi):
    # Both erf values round to +-1 here, so their difference would be 0.
    # norm.cdf and norm.sf are accurate deep in their tails.
    from scipy.stats import norm

    z_lo, z_hi = (np.log([lo, hi]) - np.log(a_m)) / sigma
    expected = (
        norm.cdf(z_hi) - norm.cdf(z_lo)
        if z_hi <= 0
        else norm.sf(z_lo) - norm.sf(z_hi)
    )
    assert 0 < expected < 1e-16
    frac = dl.lognormal_mass_fraction(lo, hi, a_m, sigma)
    # abs=0: pytest.approx would otherwise accept 0 (abs tolerance 1e-12)
    assert frac == pytest.approx(expected, rel=1e-6, abs=0)


def test_load_config_reads_parameter_file(tmp_path):
    path = _write_param_file(
        tmp_path / "params.yaml",
        {
            "grid_name": "my_grid",
            "shape": "lognormal",
            "materials": "[silicate]",
        },
        {"n_a_int": 50, "densities": "{silicate: 3.0}"},
        {
            "grain_size": {
                "type": "log-range",
                "min": 0.001,
                "max": 1.0,
                "n": 4,
            },
            "grain_size_sigma": {"type": "values", "values": "[0.75]"},
        },
    )
    cfg = dl.load_config(str(path))
    assert cfg["grid_name"] == "my_grid"
    assert list(cfg["axes"]) == ["grain_size", "grain_size_sigma"]
    np.testing.assert_allclose(
        cfg["axes"]["grain_size"], [0.001, 0.01, 0.1, 1.0]
    )
    np.testing.assert_array_equal(cfg["axes"]["grain_size_sigma"], [0.75])
    assert cfg["n_a_int"] == 50
    assert cfg["densities"] == {"silicate": 3.0}
    assert cfg["power"] is None


@pytest.mark.parametrize(
    "constants, axes, message",
    [
        ({"foo": 1}, None, "unknown Constants keys"),
        (
            {},
            {"grain_size": {"type": "values", "values": "[0.1, 0.01]"}},
            "strictly increasing",
        ),
        ({}, {"b": {"type": "values", "values": "[0.1]"}}, "must be one of"),
    ],
)
def test_load_config_rejects_bad_format(tmp_path, constants, axes, message):
    axes = axes or {"grain_size": {"type": "values", "values": "[0.1]"}}
    axes.setdefault("grain_size_sigma", {"type": "values", "values": "[0.75]"})
    path = _write_param_file(
        tmp_path / "params.yaml",
        {"shape": "lognormal", "materials": "[silicate]"},
        constants,
        axes,
    )
    with pytest.raises(ValueError, match=message):
        dl.load_config(str(path))


@pytest.mark.parametrize(
    "path",
    sorted(PARAMETER_FILES.glob("*.yaml")),
    ids=lambda path: path.name,
)
def test_shipped_parameter_files_load(path):
    cfg = dl.load_config(str(path))
    assert cfg["grid_name"]
    if "graphite_silicate" in path.name:
        assert set(cfg["materials"]) == {"graphite", "silicate"}
        assert cfg["family"] == "Draine & Li (Graphite & Silicate curves)"
    if "_pah_" in path.name:
        assert cfg["family"] == "Draine & Li (PAH curves)"


def test_missing_table_needs_download(monkeypatch, tmp_path):
    with pytest.raises(FileNotFoundError, match="--download"):
        dl.load_optical_table("silicate", str(tmp_path))

    def fake_download(url, timeout=30.0):
        raise RuntimeError(f"downloading {url}")

    monkeypatch.setattr(dl, "download_bytes", fake_download)
    with pytest.raises(RuntimeError, match="Sil_81.gz"):
        dl.load_optical_table("silicate", str(tmp_path), download=True)


def _write_draine_table(path, columns):
    """
    Write a small table in Draine's format: a header giving NRAD and NWAV,
    then for each radius a blank line, a radius line, a column header and
    one row per wavelength holding the given columns.
    """
    radii, wav = [1e-3, 1e-2], [1e2, 1.0, 1e-2]
    lines = [
        "Test table",
        f"  {len(radii)} 1.000E-03 1.000E-02 = NRAD, a_1, a_NRAD",
        f"  {len(wav)} 1.000E+02 1.000E-02 = NWAV, w_1, w_NWAV",
    ]
    for i, a in enumerate(radii):
        lines += ["", f"{a:.3E} = radius(micron)", " ".join(map(str, columns))]
        for j, w in enumerate(wav):
            # each column holds a distinct value, so a misread shows up
            values = [w] + [(k + 1) + 0.1 * j + 0.01 * i for k in columns[1:]]
            lines.append(" ".join(f"{v:.3E}" for v in values))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n")


@pytest.mark.parametrize(
    "relpath, columns",
    [
        # a grain table under a directory whose name contains "PAH"
        ("PAH_tables/draine_li/Sil_81.txt", ("w", 0, 1, 2)),
        ("tables/draine_li/PAHion_30.txt", ("w", 3, 0, 1, 2)),
    ],
)
def test_table_format_from_file_name(tmp_path, relpath, columns):
    # Column labels: 0 = Q_abs, 1 = Q_sca, 2 = g, 3 = Q_ext (PAH tables only)
    path = tmp_path / relpath
    _write_draine_table(path, columns)
    radii, wav, Qext, Qabs, Qsca, gcos = dl.parse_draine_file_lines(str(path))

    # Values written as (label + 1) + 0.1 * wavelength index + 0.01 * radius
    # index, with arrays of shape (wavelength, radius)
    offset = 0.1 * np.arange(3)[:, None] + 0.01 * np.arange(2)[None, :]
    np.testing.assert_allclose(Qabs, 1 + offset)
    np.testing.assert_allclose(Qsca, 2 + offset)
    np.testing.assert_allclose(gcos, 3 + offset)
    expected_Qext = 4 + offset if 3 in columns else Qabs + Qsca
    np.testing.assert_allclose(Qext, expected_Qext)
    np.testing.assert_allclose(wav, [1e2, 1.0, 1e-2])
    np.testing.assert_allclose(radii, [1e-3, 1e-2])


def test_unit_mass_per_gram(synthetic_tables):
    res = dl.compute_opacities(_lognormal([0.01, 0.1], [0.5, 0.9]))
    mat = res["materials"]["silicate"]
    a_cm = mat["a_grid"] * dl.MICRON_TO_CM
    m = 4 / 3 * math.pi * mat["rho"] * a_cm**3
    mass = trapezoid(m * mat["n_per_gram"], a_cm, axis=-1)
    np.testing.assert_allclose(mass, 1.0, rtol=1e-12)


def test_narrow_lognormal_uses_nearest_grid_radius(synthetic_tables):
    # sigma = 1e-4 is far narrower than the integration grid spacing in ln a
    # (about 0.018), and no grid radius lies within ~40 sigma of a = 0.01:
    # evaluated directly, n(a) would underflow to zero everywhere and the
    # cell would be NaN although all of its mass is in the table
    res = dl.compute_opacities(_lognormal([0.01], [1e-4], ["silicate"]))
    mat = res["materials"]["silicate"]
    a_grid = mat["a_grid"]
    nearest = np.argmin(np.abs(np.log(a_grid / 0.01)))
    assert np.abs(np.log(a_grid[nearest] / 0.01)) > 40 * 1e-4

    # The cell holds one gram of grains all at the nearest grid radius, so
    # kappa is that grain size's opacity per unit mass
    table = _synthetic_table("silicate", ".")
    Q = dl.efficiencies_on_grid(table, res["wav"])
    a_i = a_grid[nearest : nearest + 1]
    grain_mass = 4 / 3 * math.pi * mat["rho"] * (a_i * dl.MICRON_TO_CM) ** 3
    for ct in dl.CURVE_TYPES:
        expected = dl.build_kernel(table["radii"], Q[ct], a_i)[:, 0]
        np.testing.assert_allclose(
            mat["kappa"][ct][0, 0], expected / grain_mass, rtol=1e-6
        )


def test_lognormal_far_tail_in_table_is_kept(synthetic_tables):
    # About 1.6e-20 of this lognormal's mass is in the PAH table: tiny but
    # not zero, so the cell is kept (and flagged by the mass fraction)
    res = dl.compute_opacities(_lognormal([0.1], [0.25], ["pah_ionised"]))
    mat = res["materials"]["pah_ionised"]
    frac = mat["extra"]["untruncated_mass_fraction"][0]
    assert 0 < frac[0, 0] < 1e-16
    for ct in dl.CURVE_TYPES:
        assert np.all(np.isfinite(mat["kappa"][ct][0, 0]))


def test_lognormal_outside_table_is_nan(synthetic_tables):
    # a = 1000 micron with sigma = 0.1 has no mass in the 0.001 - 10 micron
    # table (to double precision), so it is empty rather than given the
    # opacity of the grains at the table edge. a = 5 micron is partly
    # inside and is kept.
    res = dl.compute_opacities(_lognormal([5.0, 1e3], [0.1], ["silicate"]))
    mat = res["materials"]["silicate"]
    frac = mat["extra"]["untruncated_mass_fraction"][0]
    assert frac[0, 0] > 0 and frac[1, 0] == 0
    for ct in dl.CURVE_TYPES:
        assert np.all(np.isfinite(mat["kappa"][ct][0, 0]))
        assert np.all(np.isnan(mat["kappa"][ct][1, 0]))
    assert np.all(np.isnan(mat["n_per_gram"][1, 0]))


def test_grid_nodes_match_single_node_runs(synthetic_tables):
    a, sigmas = [0.003, 0.03, 0.3], [0.3, 0.7]
    grid = dl.compute_opacities(_lognormal(a, sigmas))["materials"]
    assert grid["graphite"]["kappa"]["extinction"].shape[:2] == (3, 2)
    for i, a_i in enumerate(a):
        for j, s_j in enumerate(sigmas):
            single = dl.compute_opacities(_lognormal(a_i, s_j))["materials"]
            for ct in dl.CURVE_TYPES:
                np.testing.assert_allclose(
                    grid["graphite"]["kappa"][ct][i, j],
                    single["graphite"]["kappa"][ct][0, 0],
                    rtol=1e-12,
                )


def test_powerlaw_nan_only_for_unphysical_cells(synthetic_tables):
    # includes a bin narrower than the integration spacing, a range
    # clipped by the table (a_max = 30 > 10 um) and ranges that miss it
    a_min, a_max = [0.005, 0.01, 20.0], [0.0101, 1.0, 30.0]
    res = dl.compute_opacities(_powerlaw(a_min, a_max))
    lo_grid, hi_grid = np.meshgrid(a_min, a_max, indexing="ij")
    physical = (lo_grid < hi_grid) & (lo_grid < 10.0)
    for mat in res["materials"].values():
        for ct in dl.CURVE_TYPES:
            finite = np.all(np.isfinite(mat["kappa"][ct]), axis=-1)
            np.testing.assert_array_equal(finite, physical)
            assert np.all(mat["kappa"][ct][physical] > 0)
        int_hi = mat["extra"]["integrated_grain_size_max"][0]
        np.testing.assert_allclose(int_hi[physical & (hi_grid > 10)], 10.0)


def test_powerlaw_matches_direct_integral(synthetic_tables):
    a_min, a_max = 0.013, 0.37
    res = dl.compute_opacities(_powerlaw(a_min, a_max))
    kappa = res["materials"]["silicate"]["kappa"]["extinction"][0, 0]

    table = _synthetic_table("silicate", ".")
    Q = dl.efficiencies_on_grid(table, res["wav"])["extinction"]
    a = np.geomspace(a_min, a_max, 20001)
    Q_a = interp1d(table["radii"], Q, axis=1)(a)
    a_cm = a * dl.MICRON_TO_CM
    n = a**-3.5
    mass = trapezoid(4 / 3 * math.pi * 3.5 * a_cm**3 * n, a_cm)
    expected = trapezoid(math.pi * a_cm**2 * Q_a * n, a_cm, axis=-1) / mass
    np.testing.assert_allclose(kappa, expected, rtol=2e-3)


@pytest.mark.parametrize(
    "model, constants, axes, message",
    [
        ({"shape": "gaussian"}, {}, {}, "shape must be"),
        ({"materials": ["silicate", "iron"]}, {}, None, "Unknown materials"),
        (
            {"materials": ["silicate", "silicate"]},
            {},
            None,
            "must not repeat",
        ),
        (
            {"materials": ["silicate", "pah_neutral"]},
            {},
            None,
            "one family",
        ),
        ({}, {}, {"grain_size": [0.1]}, "must be exactly"),
        ({}, {"power": -3.5}, None, "only used by shape powerlaw"),
        ({"shape": "powerlaw"}, {}, None, "power is required"),
        (
            {},
            {},
            {"grain_size": [0.0, 0.1], "grain_size_sigma": [0.5]},
            "must be > 0",
        ),
        ({}, {"n_a_int": 1}, None, "n_a_int must be an integer"),
        ({}, {"n_a_int": 50.5}, None, "n_a_int must be an integer"),
        (
            {},
            {"densities": {"graphite": 2.24}},
            None,
            "not in Model.materials",
        ),
        ({}, {"densities": {"silicate": -1}}, None, "positive number"),
        ({}, {"densities": None}, None, "densities is required"),
        # a value that isn't a mapping must not fall back to anything
        ({}, {"densities": []}, None, "must map each material"),
        ({}, {"densities": False}, None, "must map each material"),
        ({}, {"densities": 0}, None, "must map each material"),
        ({}, {"densities": ""}, None, "must map each material"),
        (
            {"materials": ["silicate", "graphite"]},
            {"densities": {"silicate": 3.5}},
            None,
            "missing the density",
        ),
    ],
)
def test_invalid_params_raise(model, constants, axes, message):
    model = {"shape": "lognormal", "materials": ["silicate"], **model}
    known = [m for m in model["materials"] if m in DENSITIES]
    constants = {"densities": _densities(known), **constants}
    if axes is None:
        axes = (
            {"grain_size_min": [0.01], "grain_size_max": [0.1]}
            if model["shape"] == "powerlaw"
            else {"grain_size": [0.1], "grain_size_sigma": [0.5]}
        )
    with pytest.raises(ValueError, match=message):
        dl.parse_params(model, constants, axes)


def _decode(values):
    return [v.decode() if isinstance(v, bytes) else v for v in values]


def test_write_grid_layout(synthetic_tables, tmp_path):
    param_file = _write_param_file(
        tmp_path / "params.yaml",
        {
            "grid_name": "opacities",
            "shape": "lognormal",
            "materials": "[pah_ionised, pah_neutral]",
        },
        {"densities": "{pah_ionised: 2.24, pah_neutral: 2.24}"},
        {
            "grain_size": {
                "type": "log-range",
                "min": 0.001,
                "max": 0.01,
                "n": 3,
            },
            "grain_size_sigma": {
                "type": "linear-range",
                "min": 0.2,
                "max": 0.8,
                "n": 4,
            },
        },
    )
    results = dl.compute_opacities(dl.load_config(str(param_file)))
    # Named after Model.grid_name, whatever the path says
    path = dl.write_grid(
        str(tmp_path / "other_name.hdf5"), results, str(param_file)
    )
    assert Path(path) == tmp_path / "opacities.hdf5"

    with h5py.File(path, "r") as hf:
        assert _decode(hf.attrs["axes"]) == ["grain_size", "grain_size_sigma"]
        assert hf["axes/grain_size"].attrs["log_on_read"]
        assert not hf["axes/grain_size_sigma"].attrs["log_on_read"]
        np.testing.assert_allclose(
            hf["axes/grain_size_sigma"][()], [0.2, 0.4, 0.6, 0.8]
        )
        assert (
            "mu = ln(a_m / 1 micron) - 3 sigma^2"
            in (hf["axes/grain_size"].attrs["Description"])
        )
        n_wav = hf["wavelength"].shape[0]
        for ct, info in dl.CURVE_TYPES.items():
            group = hf[f"{ct}_curves"]
            assert group.attrs["efficiency"] == info["efficiency"]
            link = group.get("wavelength", getlink=True)
            assert isinstance(link, h5py.SoftLink)
            assert link.path == "/wavelength"
            assert set(group) == {"wavelength", "pahionised", "pahneutral"}
            assert group["pahneutral"].shape == (3, 4, n_wav)
            assert group["pahneutral"].attrs["Units"] == "cm**2/g"
        frac = hf["untruncated_mass_fraction/pahionised"]
        assert frac.shape == (3, 4)
        assert hf["Model"].attrs["shape"] == "lognormal"
        # The parameter file is stored verbatim, as for incident grids
        contents = hf["ParameterFile/contents"][()]
        if isinstance(contents, bytes):
            contents = contents.decode()
        assert contents == param_file.read_text()
        truncation = hf["Model"].attrs["truncation"]
        assert "untruncated_mass_fraction" in truncation
        assert "[0.0003548, 0.01] um" in truncation


@pytest.mark.parametrize(
    "params",
    [
        _lognormal([0.01, 0.1], [0.5, 0.75, 1.0]),
        _lognormal(0.1, 0.75),
        _powerlaw([0.005, 0.01], [0.25, 1.0, 10.0]),
    ],
)
def test_synthesizer_grid_reads_output(synthetic_tables, tmp_path, params):
    Grid = pytest.importorskip("synthesizer.grid").Grid
    results = dl.compute_opacities(params)
    dl.write_grid(str(tmp_path / "opacities.hdf5"), results)

    grid = Grid("opacities", str(tmp_path), ignore_lines=True)
    assert grid.axes == list(results["axes"])
    sizes = tuple(v.size for v in results["axes"].values())
    for material in ("silicate", "graphite"):
        assert grid.spectra[material].shape == sizes + (results["wav"].size,)
        np.testing.assert_allclose(
            grid.spectra[material],
            results["materials"][material]["kappa"]["extinction"],
        )

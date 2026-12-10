"""Check the incident SED is resampled onto cloudy's wavelengths properly.

Cloudy's cells have a resolving power of 300 divided by ``set continuum
resolution`` (above 6 Angstrom), so these tests use wavelengths like that at
a range of resolutions, against spectra sampled more finely and more coarsely
than them. Set SYNCRETIZE_TEST_CLOUDY to a cloudy version's directory (e.g.
.../c23.01) to also check the wavelengths cloudy itself makes.
"""

import os

import numpy as np
import pytest
from scipy.integrate import cumulative_trapezoid, trapezoid
from unyt import Angstrom, Hz, erg, s

from syncretize.grid_io import add_ionisation_edges
from syncretize.photoionisation import (
    EDGE_IONS,
    edge_wavelength,
    harmonise_with_cloudy_lams,
)

#: Cloudy's ``set continuum resolution`` factors to test
RESOLUTIONS = (0.05, 0.2, 1.0, 3.0)

#: Input sampling (Angstrom): BPASS's, FSPS 3.2's and coarser
STEPS = (1.0, 9.0, 40.0)

EDGES = sorted(edge_wavelength(ion) for ion in EDGE_IONS)


def _lams(resolution, phase=0.37):
    """Wavelengths with cloudy's resolving power, from 50 to 20000 A.

    Args:
        resolution (float)
            Cloudy's ``set continuum resolution`` factor.
        phase (float)
            Where the cells start, as a fraction of a cell, so their
            boundaries land anywhere relative to the edges.

    Returns:
        np.ndarray
            The cells' centres in Angstrom, increasing.
    """
    ratio = 1 + resolution / 300
    n = int(np.log(20000 / 50) / np.log(ratio))
    return 50.0 * ratio ** (np.arange(n) + phase)


def _spiky_sed(step):
    """A spiky SED with a drop at each edge, sampled every step Angstrom.

    Args:
        step (float)
            The sampling in Angstrom.

    Returns:
        (np.ndarray, np.ndarray)
            Its wavelengths (with grid_io's points either side of each edge)
            and the SED at them.
    """
    lam = np.arange(60.0, 15000.0, step)
    # Alternating by a factor of 3, rising redward, and 10 times brighter
    # past each edge
    lnu = np.where(np.arange(lam.size) % 2, 3.0, 1.0) * (lam / 1000)
    for edge in EDGES:
        lnu = lnu * np.where(lam > edge, 10.0, 1.0)
    lam, spectra = add_ionisation_edges(
        lam * Angstrom, {"incident": lnu * erg / s / Hz}
    )
    return lam.value, spectra["incident"].value


def _photons(lam, lnu, lo, hi):
    """Photons (the integral of lnu/lam) between two wavelengths.

    Args:
        lam, lnu (np.ndarray)
            The SED.
        lo, hi (float)
            The wavelength range.

    Returns:
        float
            The integral, with the SED linear between its points.
    """
    cumulative = cumulative_trapezoid(lnu / lam, lam, initial=0)
    return np.interp(hi, lam, cumulative) - np.interp(lo, lam, cumulative)


@pytest.mark.parametrize("resolution", RESOLUTIONS)
@pytest.mark.parametrize("step", STEPS)
def test_resampled_sed_is_on_cloudy_lams(resolution, step):
    """The SED comes back on cloudy's wavelengths, finite and positive."""
    lam, lnu = _spiky_sed(step)
    lams = _lams(resolution)
    new_lam, new_lnu = harmonise_with_cloudy_lams(lam, lnu, lams)
    assert np.all(np.diff(new_lam) > 0)
    assert np.all(np.isin(new_lam, lams))
    assert lam[0] < new_lam[0] and new_lam[-1] < lam[-1]
    assert np.all(np.isfinite(new_lnu)) and np.all(new_lnu > 0)
    # Every cell within the input is kept, bar those reaching past its ends
    inside = lams[(lams > lam[0]) & (lams < lam[-1])]
    assert new_lam.size >= inside.size - 2


@pytest.mark.parametrize("resolution", RESOLUTIONS)
@pytest.mark.parametrize("step", STEPS)
def test_resampling_keeps_the_photons_in_each_stretch(resolution, step):
    """Cloudy's samples hold each stretch's photons, edge to edge."""
    lam, lnu = _spiky_sed(step)
    new_lam, new_lnu = harmonise_with_cloudy_lams(lam, lnu, _lams(resolution))
    bounds = [lam[0], *EDGES, lam[-1]]
    for lo, hi in zip(bounds[:-1], bounds[1:]):
        cells = (new_lam > lo) & (new_lam < hi)
        x, y = new_lam[cells], new_lnu[cells]
        # What cloudy sees between its first and last cell in the stretch,
        # against the input over the same range
        seen = trapezoid(y / x, x)
        truth = _photons(lam, lnu, x[0], x[-1])
        assert seen == pytest.approx(truth, rel=0.01), (lo, hi)


@pytest.mark.parametrize("resolution", RESOLUTIONS)
@pytest.mark.parametrize("phase", (0.0, 0.25, 0.5, 0.75))
def test_resampling_never_mixes_across_any_edge(resolution, phase):
    """Each side of every edge keeps its own flux, wherever the cells lie."""
    lam = np.unique(
        np.r_[np.arange(100.0, 2000.0, 1.0), [e - 0.01 for e in EDGES]]
    )
    # A different flat level in each stretch, 100 times apart
    lnu = 100.0 ** np.searchsorted(EDGES, lam).astype(float)
    lams = _lams(resolution, phase)
    new_lam, new_lnu = harmonise_with_cloudy_lams(lam, lnu, lams)
    expected = 100.0 ** np.searchsorted(EDGES, new_lam).astype(float)
    assert np.allclose(new_lnu, expected)
    # The cells either side of each edge are kept
    for edge in EDGES:
        assert lams[lams < edge][-1] in new_lam
        assert lams[lams > edge][0] in new_lam


def test_resampling_without_an_edge_in_range():
    """An SED that ends before the first edge is resampled whole."""
    lam = np.arange(1000.0, 5000.0, 9.0)
    lnu = np.where(np.arange(lam.size) % 2, 3.0, 1.0)
    new_lam, new_lnu = harmonise_with_cloudy_lams(lam, lnu, _lams(1.0))
    assert trapezoid(new_lnu, new_lam) == pytest.approx(
        trapezoid(
            lnu[(lam > new_lam[0]) & (lam < new_lam[-1])],
            lam[(lam > new_lam[0]) & (lam < new_lam[-1])],
        ),
        rel=0.01,
    )


def test_resampling_with_unresolved_edges():
    """A coarse SED with no points near the edges is resampled whole."""
    lam = np.array([100.0, 300.0, 600.0, 1000.0, 2000.0])
    lams = _lams(1.0)
    new_lam, new_lnu = harmonise_with_cloudy_lams(lam, np.ones(5), lams)
    # The cells below the HI edge are kept, as well as those above it
    assert new_lam[0] < EDGES[0] and new_lam[-1] > EDGES[-1]
    assert np.allclose(new_lnu, 1.0)


def test_resampling_a_stretch_with_one_cell():
    """A stretch holding a single one of cloudy's cells keeps that cell."""
    lams = _lams(1.0)
    # Start the SED between the last two cells blueward of the HI edge
    last = lams[lams < EDGES[-1]][-1]
    lam = np.r_[
        np.arange(last - 2.0, EDGES[-1] - 0.01, 0.1),
        EDGES[-1] - 0.01,
        np.arange(EDGES[-1] + 0.01, 1500.0, 1.0),
    ]
    lnu = np.where(lam > EDGES[-1], 100.0, 1.0)
    new_lam, new_lnu = harmonise_with_cloudy_lams(lam, lnu, lams)
    assert new_lam[0] == last
    assert new_lnu[0] == pytest.approx(1.0)
    assert np.allclose(new_lnu[1:], 100.0)


@pytest.mark.skipif(
    not os.environ.get("SYNCRETIZE_TEST_CLOUDY"),
    reason="SYNCRETIZE_TEST_CLOUDY isn't set to a cloudy version directory",
)
@pytest.mark.parametrize("resolution", (0.5, 1.0, 2.0))
def test_cloudy_lams_from_cloudy(tmp_path, resolution):
    """Cloudy's own wavelengths follow its resolution, and keep photons."""
    from syncretize.cloudy.utils import get_cloudy_lams

    cloudy = os.environ["SYNCRETIZE_TEST_CLOUDY"].rstrip("/")
    lams = get_cloudy_lams(
        os.path.dirname(cloudy),
        os.path.basename(cloudy),
        resolution,
        tmp_path,
    )
    assert np.all(np.diff(lams) > 0)
    # Resolving power 300 / resolution in the UV and optical
    uv = lams[(lams > 1000) & (lams < 5000)]
    assert np.median(uv[1:] / uv[:-1] - 1) == pytest.approx(
        resolution / 300, rel=0.02
    )

    lam, lnu = _spiky_sed(1.0)
    new_lam, new_lnu = harmonise_with_cloudy_lams(lam, lnu, lams)
    for lo, hi in zip([lam[0], *EDGES], [*EDGES, lam[-1]]):
        cells = (new_lam > lo) & (new_lam < hi)
        x, y = new_lam[cells], new_lnu[cells]
        assert trapezoid(y / x, x) == pytest.approx(
            _photons(lam, lnu, x[0], x[-1]), rel=0.01
        )

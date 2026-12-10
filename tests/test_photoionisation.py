"""Check syncretize uses its own cloudy modules."""

from pathlib import Path

import numpy as np

from syncretize import cloudy

SRC = Path(__file__).parents[1] / "src" / "syncretize"


def test_cloudy_modules_are_local():
    """The cloudy modules must not resolve to synthesizer's copies."""
    for module in (cloudy.cloudy17, cloudy.cloudy23, cloudy.cloudy25):
        assert module.__name__.startswith("syncretize.cloudy.")
    offenders = [
        str(p)
        for p in SRC.rglob("*.py")
        if "synthesizer.photoionisation import cloudy" in p.read_text()
        or "synthesizer.photoionisation.cloudy" in p.read_text()
    ]
    assert not offenders, offenders


def test_ionisation_edges_stay_sharp():
    """Inserted edge points copy their own side of the edge (#151)."""
    from unyt import Angstrom, Hz, erg, s

    from syncretize.grid_io import EDGE_OFFSET, add_ionisation_edges
    from syncretize.photoionisation import edge_is_resolved, edge_wavelength

    # A coarse grid like M13/FSPS 3.2: 905 | 915 around the HI edge
    lam = np.array([100.0, 905.0, 915.0, 1e4]) * Angstrom
    lnu = np.array([[1e-3, 1e-2, 1.0, 2.0]]) * erg / s / Hz
    assert not edge_is_resolved(lam.value)

    new_lam, new_spectra = add_ionisation_edges(lam, {"incident": lnu})
    edge = edge_wavelength("HI")
    assert edge_is_resolved(new_lam.value)
    assert np.all(np.diff(new_lam.value) > 0)
    assert new_spectra["incident"].units == lnu.units
    flux = dict(
        zip(np.round(new_lam.value, 4), new_spectra["incident"][0].value)
    )
    assert flux[round(edge - EDGE_OFFSET, 4)] == 1e-2
    assert flux[round(edge + EDGE_OFFSET, 4)] == 1.0
    # HeI and HeII edges are inside the grid too: 6 new points in total
    assert new_lam.size == lam.size + 6
    # The original points are untouched
    assert np.all(np.isin(lam.value, new_lam.value))
    # Inserted either side of the HeII, HeI and HI edges (hc/E, written out
    # here rather than taken from edge_wavelength)
    edges = np.array([227.9121, 504.0008, 911.6485])
    expected = np.sort(np.r_[edges - EDGE_OFFSET, edges + EDGE_OFFSET])
    inserted = np.setdiff1d(new_lam.value, lam.value)
    np.testing.assert_allclose(inserted, expected, atol=1e-3)

    # A sample already just blueward of the HI edge is kept, not duplicated
    close = np.array([100.0, 905.0, edge - EDGE_OFFSET / 2, 915.0, 1e4])
    close_lam, _ = add_ionisation_edges(
        close * Angstrom, {"incident": np.ones((1, 5)) * erg / s / Hz}
    )
    # Only the redward HI point and the four He points are added
    assert close_lam.size == close.size + 5
    assert np.min(np.abs(close_lam.value - (edge + EDGE_OFFSET))) < 1e-6


def test_sed_is_harmonised_with_cloudy_lams():
    """Cloudy's samples of a spiky SED keep its ionising photons."""
    from scipy.integrate import trapezoid

    from syncretize.photoionisation import (
        edge_wavelength,
        harmonise_with_cloudy_lams,
    )

    # A spiky spectrum sampled every 9 Angstrom, like FSPS 3.2's, and
    # wavelengths with cloudy's default resolving power (300)
    lam = np.arange(100.0, 5000.0, 9.0)
    lnu = np.where(np.arange(lam.size) % 2, 3.0, 1.0)
    lams = 50.0 * (1 + 1 / 300) ** np.arange(2000)

    new_lam, new_lnu = harmonise_with_cloudy_lams(lam, lnu, lams)
    # The SED is now on cloudy's wavelengths, within the input's range
    assert np.all(np.isin(new_lam, lams))
    assert lam[0] < new_lam[0] and new_lam[-1] < lam[-1]

    # Ionising photons (a sum of lnu/lam) as cloudy sees them: the SED
    # interpolated log-log at its wavelengths, against the input's
    ionising = (lam > 110.0) & (lam < edge_wavelength("HI"))
    lams = lams[(lams > lam[ionising][0]) & (lams < lam[ionising][-1])]

    def photons(x, y):
        seen = np.exp(np.interp(np.log(lams), np.log(x), np.log(y)))
        return trapezoid(seen / lams, lams)

    truth = trapezoid(lnu[ionising] / lam[ionising], lam[ionising])
    assert abs(photons(lam, lnu) / truth - 1) > 0.03
    assert abs(photons(new_lam, new_lnu) / truth - 1) < 0.01


def test_cloudy_lams_come_from_cloudy(tmp_path):
    """Cloudy's saved wavelengths are reused, and a missing cloudy fails."""
    import pytest

    from syncretize.cloudy.utils import get_cloudy_lams

    with pytest.raises(FileNotFoundError):
        get_cloudy_lams(tmp_path / "nowhere", "c23.01", 1.0, tmp_path)

    # As cloudy saves them: decreasing wavelength, tab separated
    (tmp_path / "lams.cont").write_text("3000\t1\n2000\t1\n1000\t1\n")
    lams = get_cloudy_lams(tmp_path / "nowhere", "c23.01", 1.0, tmp_path)
    assert np.all(lams == [1000.0, 2000.0, 3000.0])


def test_resampling_never_mixes_across_an_edge():
    """Cells either side of an ionisation edge keep their own side's flux."""
    from syncretize.photoionisation import (
        edge_wavelength,
        harmonise_with_cloudy_lams,
    )

    # A spectrum 100 times brighter redward of the HI edge, with points
    # either side of it as grid_io.add_ionisation_edges makes
    edge = edge_wavelength("HI")
    lam = np.unique(np.r_[np.arange(500.0, 1500.0, 1.0), edge - 0.01])
    lnu = np.where(lam > edge, 100.0, 1.0)
    lams = 400.0 * (1 + 1 / 300) ** np.arange(400)

    new_lam, new_lnu = harmonise_with_cloudy_lams(lam, lnu, lams)
    assert np.all(np.diff(new_lam) > 0)
    assert np.allclose(new_lnu[new_lam < edge], 1.0)
    assert np.allclose(new_lnu[new_lam > edge], 100.0)
    # The cells next to the edge are kept
    assert new_lam[new_lam < edge][-1] == lams[lams < edge][-1]

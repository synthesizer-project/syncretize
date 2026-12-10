"""A submodule containing photoinisation utilities."""

from dataclasses import dataclass

import numpy as np
from spectres import spectres
from unyt import c, eV, h


@dataclass
class Ions:
    """A dataclass holding the ionisation energy of various ions.

    Used for calculating ionising photon luminosities (Q).

    Values taken from: \
        https://en.wikipedia.org/wiki/Ionization_energies_of_the_elements_(data_page)
    """

    energy = {
        "HI": 13.6 * eV,
        "HeI": 24.6 * eV,
        "HeII": 54.4 * eV,
        "CII": 24.4 * eV,
        "CIII": 47.9 * eV,
        "CIV": 64.5 * eV,
        "NI": 14.5 * eV,
        "NII": 29.6 * eV,
        "NIII": 47.4 * eV,
        "OI": 13.6 * eV,
        "OII": 35.1 * eV,
        "OIII": 54.9 * eV,
        "NeI": 21.6 * eV,
        "NeII": 41.0 * eV,
        "NeIII": 63.45 * eV,
    }


#: Ions whose ionisation edges are kept sharp in incident grids (#151).
EDGE_IONS = ("HI", "HeI", "HeII")


def edge_wavelength(ion):
    """Return the wavelength of an ion's ionisation edge in Angstrom.

    Uses Ions.energy, the same threshold the Q calculations use.

    Args:
        ion (str):
            The ion, a key of Ions.energy.

    Returns:
        float:
            The edge wavelength in Angstrom.
    """
    return float((h * c / Ions.energy[ion]).to("Angstrom").value)


def harmonise_with_cloudy_lams(lam, lnu, lams):
    """Resample an SED onto cloudy's wavelengths, conserving flux.

    Cloudy interpolates a tabulated SED log-log and samples it at the centres
    of its mesh's cells. Where the spectrum is spikier than the mesh (FSPS
    3.2's ~9 Angstrom steps, BPASS's 1 Angstrom ones) those samples miss up
    to ~5% of the input's ionising photons, and normalising the outputs to
    the input's Q then scales the whole spectrum up by as much. Giving cloudy
    the spectrum resampled onto its wavelengths (with spectres) makes its
    samples add up to the input's photons.

    Each stretch between the ionisation edges (EDGE_IONS) the input resolves
    is resampled on its own, as cloudy's cells end at the edges, so no cell
    mixes the flux either side of one. An edge the input doesn't resolve has
    no sharp drop to keep, so the SED is resampled straight across it.

    Args:
        lam (np.ndarray):
            Increasing wavelengths in Angstrom.
        lnu (np.ndarray):
            The SED at lam.
        lams (np.ndarray):
            Cloudy's wavelengths in Angstrom, increasing (see
            cloudy.utils.get_cloudy_lams).

    Returns:
        (np.ndarray, np.ndarray)
            Cloudy's wavelengths within the input's range and the SED
            resampled onto them.
    """
    lam, lnu = np.asarray(lam, dtype=float), np.asarray(lnu, dtype=float)
    # We only split at the edges the input resolves, there's no sharp drop
    # to keep at the others (and no points either side to resample from)
    edges = sorted(
        edge_wavelength(ion) for ion in EDGE_IONS if edge_is_resolved(lam, ion)
    )
    edges = [edge for edge in edges if lam[0] < edge < lam[-1]]
    bounds = [lam[0], *edges, lam[-1]]
    new_lams, new_lnu = [], []
    for lo, hi in zip(bounds[:-1], bounds[1:]):
        inside = (lam >= lo) & (lam <= hi)
        cells = lams[(lams > lo) & (lams < hi)]
        if cells.size == 0:
            continue
        x, y = lam[inside], lnu[inside]
        # spectres' cells reach halfway to the next centre, past the edge
        # cloudy's end at, so hold the stretch's end values past each edge
        # rather than drop those cells
        if lo in edges:
            x, y = np.r_[0.9 * lo, x], np.r_[y[0], y]
        if hi in edges:
            x, y = np.r_[x, 1.1 * hi], np.r_[y, y[-1]]
        # spectres needs two cells to work out its bins, so a lone cell
        # borrows its neighbours from the full mesh
        if cells.size == 1:
            i = np.searchsorted(lams, cells[0])
            near = lams[max(i - 1, 0) : i + 2]
            resampled = spectres(near, x, y, fill=np.nan, verbose=False)
            resampled = resampled[near == cells[0]]
        else:
            resampled = spectres(cells, x, y, fill=np.nan, verbose=False)
        # Cells reaching past the input can't be filled: drop them
        good = np.isfinite(resampled)
        new_lams.append(cells[good])
        new_lnu.append(resampled[good])
    return np.concatenate(new_lams), np.concatenate(new_lnu)


def edge_is_resolved(lam, ion="HI", window=1.0):
    """Check that a wavelength grid samples an ionisation edge closely.

    Cloudy interpolates a tabulated SED log-log onto its own mesh, so an input
    with no points close to an edge has that edge smeared out (#151).

    Args:
        lam (np.ndarray):
            Wavelengths in Angstrom.
        ion (str):
            The ion whose edge to check.
        window (float):
            How close (Angstrom) a point must be on each side of the edge.

    Returns:
        bool:
            True if lam has a point within window of the edge on both sides,
            or doesn't span the edge at all.
    """
    lam = np.asarray(lam)
    edge = edge_wavelength(ion)
    if not lam.min() < edge < lam.max():
        return True
    blue = np.any((lam > edge - window) & (lam < edge))
    red = np.any((lam > edge) & (lam < edge + window))
    return bool(blue and red)

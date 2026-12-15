"""Check cloudy's grains match its resolution, and the output resolution."""

import pytest

from syncretize.cloudy.utils import (
    check_grain_resolution,
    get_output_resolution,
)

#: The "check 4" lines cloudy writes in a grain opacity file (.opc) compiled
#: at each resolution
CHECK_4 = {
    1.0: "               3ff00000 00000000 # check 4\n",
    0.3: "               3fd33333 33333333 # check 4\n",
    0.05: "               3fa99999 9999999a # check 4\n",
}


def _cloudy(tmp_path, resolutions):
    """A cloudy directory whose grain files were compiled at resolutions.

    Args:
        resolutions (dict)
            Each .opc file's name and the resolution it records (None for
            none).

    Returns:
        str
            The cloudy directory, holding c25.00/data.
    """
    data = tmp_path / "c25.00" / "data"
    data.mkdir(parents=True)
    for name, resolution in resolutions.items():
        (data / name).write_text(
            "# this file was created by Cloudy\n"
            "e0b92543600cf56543c376f431586c7f # check 1\n"
            + CHECK_4.get(resolution, "")
            + "                            9245 # rfield.nflux_with_check\n"
        )
    return str(tmp_path)


@pytest.mark.parametrize("resolution", sorted(CHECK_4))
def test_grains_compiled_at_the_resolution_pass(tmp_path, resolution):
    """Grains compiled at the run's resolution are accepted."""
    cloudy = _cloudy(tmp_path, {"a.opc": resolution, "b.opc": resolution})
    check_grain_resolution(cloudy, "c25.00", resolution)


def test_grains_compiled_at_another_resolution_fail(tmp_path):
    """Any grain file compiled at another resolution is named."""
    cloudy = _cloudy(tmp_path, {"a.opc": 0.3, "b.opc": 1.0})
    with pytest.raises(ValueError, match=r"b\.opc \(1\.0\)"):
        check_grain_resolution(cloudy, "c25.00", 0.3)


def test_grains_recording_no_resolution_fail(tmp_path):
    """A grain file that records no resolution can't be trusted."""
    cloudy = _cloudy(tmp_path, {"a.opc": None})
    with pytest.raises(ValueError, match=r"a\.opc \(None\)"):
        check_grain_resolution(cloudy, "c25.00", 1.0)


@pytest.mark.parametrize(
    "params, expected",
    [
        ({}, None),
        ({"resolution": 0.3}, None),
        ({"resolution": 0.3, "output_resolution": None}, None),
        ({"resolution": 0.3, "output_resolution": 0.3}, None),
        ({"resolution": 0.3, "output_resolution": 1}, 1.0),
        ({"output_resolution": 2.0}, 2.0),
    ],
)
def test_output_resolution(params, expected):
    """The output resolution, or None when cloudy's own is written."""
    assert get_output_resolution(params) == expected


def test_output_resolution_finer_than_cloudys_fails():
    """Spectra can't be written finer than cloudy made them."""
    with pytest.raises(ValueError, match="finer"):
        get_output_resolution({"resolution": 1.0, "output_resolution": 0.3})

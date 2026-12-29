"""Check the Cloudy input writer."""

import pytest


@pytest.mark.parametrize("value, expected", [(True, 3), (False, 0), (None, 0)])
def test_on_off_options(tmp_path, value, expected):
    """On/off options add their command only when true."""
    pytest.importorskip("synthesizer.abundances")
    from synthesizer.abundances import Abundances

    from syncretize.cloudy import cloudy23

    cinput = cloudy23.create_cloudy_input(
        "model",
        [],
        Abundances(metallicity=0.01),
        output_dir=tmp_path,
        copy_linelist=False,
        geometry="planeparallel",
        ionisation_parameter=0.01,
        CMB=value,
        cosmic_rays=value,
        constant_density=value,
    )
    commands = [
        line
        for line in cinput
        if line.startswith(("CMB", "cosmic rays", "constant density"))
    ]
    assert len(commands) == expected


@pytest.mark.parametrize(
    "cosmic_rays, expected", [(True, True), (False, False)]
)
def test_cosmic_ray_floor_twin(tmp_path, cosmic_rays, expected):
    """A model with cosmic rays and an efrac stop gets a star-free twin."""
    pytest.importorskip("synthesizer.abundances")
    from synthesizer.abundances import Abundances

    from syncretize.cloudy import cloudy23

    cloudy23.create_cloudy_input(
        "model",
        [],
        Abundances(metallicity=0.01),
        output_dir=tmp_path,
        copy_linelist=False,
        geometry="planeparallel",
        ionisation_parameter=0.01,
        hydrogen_density=1.0,
        cosmic_rays=cosmic_rays,
        stop_efrac=-2,
    )
    twin = tmp_path / "model_floor.in"
    assert twin.exists() == expected

    # The twin is the same gas with no star, one warm zone and no stops
    if expected:
        text = twin.read_text()
        assert "ionization parameter = -12.000\n" in text
        assert "hden 0.0 log\n" in text
        assert "constant temperature 4\nstop column density 21\n" in text
        assert "stop efrac" not in text

    # and the model itself gets the lower zone limit
    limited = "set nend 600\n" in (tmp_path / "model.in").read_text()
    assert limited == expected

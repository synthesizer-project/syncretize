"""Parameter reading shared by the RELAGN-based (relagn, qsosed, relqso)
incident scripts."""

import numpy as np

from syncretize.parser import load_params


def read_parameters(config_file, axis_names=()):
    """
    Read a RELAGN-based script's parameter file.

    Every such script has mass and Eddington ratio axes, and a cosine
    inclination that is either a constant (an isotropic grid) or an axis.

    Args:
        config_file (str)
            The parameter file.
        axis_names (iterable of str)
            The script's other axes.

    Returns:
        str
            The grid name.
        dict
            Every parameter, constants and axes, by name.
        dict
            The mass and Eddington ratio axes' values (linear), and the
            cosine inclinations' if they're an axis.
        float or numpy.ndarray
            The cosine inclination(s).
        bool
            Is the grid isotropic (the cosine inclination a constant)?
    """
    config = load_params(
        config_file,
        model_keys=["grid_name"],
        constant_keys=["cosine_inclinations"],
        axis_names=[
            "log10masses",
            "log10accretion_rates_eddington",
            *axis_names,
            "cosine_inclinations",
        ],
    )
    parameters = {**config.constants, **config.axes}

    axes_values = {
        "masses": 10 ** np.array(parameters["log10masses"]),
        "accretion_rates_eddington": 10
        ** np.array(parameters["log10accretion_rates_eddington"]),
    }

    cosine_inclination = parameters["cosine_inclinations"]
    isotropic = np.isscalar(cosine_inclination)
    if isotropic:
        cosine_inclination = float(cosine_inclination)
    else:
        cosine_inclination = np.array(cosine_inclination)

    return (
        config.model["grid_name"],
        parameters,
        axes_values,
        cosine_inclination,
        isotropic,
    )

import os
import struct
import subprocess
from pathlib import Path

import numpy as np
import yaml

# Ready-made Cloudy parameter files shipped with syncretize
PARAM_DIR = Path(__file__).parent / "params"


def resolve_param_file(param_file, param_dir=None):
    """
    Find a Cloudy parameter file.

    The ".yaml" extension is optional. The first of these that exists is
    used: the path as given, the file in param_dir (e.g. the copy saved
    beside a grid's Cloudy runs), then the ready-made parameter file of that
    name (cloudy/params).

    Arguments:
        param_file (str or Path)
            path or name of the parameter file
        param_dir (str, optional)
            directory to look in after the path as given

    Returns:
        path (Path)
            path to the parameter file. If none exists, the last location
            tried in param_dir (or cloudy/params), so the error names it.
    """
    name = str(param_file)
    if Path(name).is_file():
        return Path(name)
    if not name.endswith(".yaml"):
        name += ".yaml"
    candidates = [Path(name)]
    if param_dir is not None:
        candidates.append(Path(param_dir) / name)
    candidates.append(PARAM_DIR / name)
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    return candidates[1] if param_dir is not None else candidates[-1]


def resolve_linelist(linelist):
    """
    Find a line list: the path as given, else the one of that name shipped
    with syncretize (e.g. linelist-standard.dat).

    Arguments:
        linelist (str or Path)
            path or name of the line list

    Returns:
        path (Path)
            path to the line list (the path as given if neither exists, so
            the error names it)
    """
    if Path(linelist).is_file():
        return Path(linelist)
    shipped = Path(__file__).parent / linelist
    return shipped if shipped.is_file() else Path(linelist)


def get_cloudy_params(param_file="c23.01-test", param_dir=None):
    """
    Read parameters from a yaml parameter file

    Arguments:
        param_file (str or Path)
            path or name of the parameter file
            (see resolve_param_file)
        param_dir (str)
            directory containing the parameter file

    Returns:
        fixed_params (dict)
            dictionary of parameters that are fixed
        grid_params (dict)
            dictionary of parameters that vary on the grid
    """

    # open paramter file
    with open(resolve_param_file(param_file, param_dir), "r") as stream:
        try:
            params = yaml.safe_load(stream)
        except yaml.YAMLError as exc:
            print(exc)

    grid_params = {}
    fixed_params = {}

    # loop over parameters
    for k, v in params.items():
        # if parameter is a list store it in the grid_parameters dictionary
        # and convert to a numpy array
        if isinstance(v, list):
            grid_params[k] = np.array(list(map(float, v)))

        # if a dictionary collect any parameters that are also lists
        elif isinstance(v, dict):
            for k_, v_ in v.items():
                if isinstance(v_, list):
                    grid_params[f"{k}.{k_}"] = np.array(list(map(float, v_)))
                else:
                    fixed_params[f"{k}.{k_}"] = v_

        # otherwise store it in fixed_params dictionary
        else:
            fixed_params[k] = v

    return fixed_params, grid_params


def get_grid_props_cloudy(axes, axes_values, verbose=True):
    """
    Get the cloudy related properties of a grid.

    This returns some basic properties needed for processing an incident
    grid through CLOUDY.

    Args:
        axes (list)
            List of axes to vary.
        axes_values (dict)
            Dictionary of axis values.
        verbose (bool)
            Are we talking or not?

    Returns:
        n_axes (int)
            Number of axes.
        shape (list)
            Shape of the grid.
        n_models (int)
            Number of models.
        mesh (numpy.ndarray)
            Mesh of the grid.
        model_list (numpy.ndarray)
            List of models.
        index_list (numpy.ndarray)
            List of indices of each model within the grid.
    """
    # The grid axes
    if verbose:
        print(f"axes: {axes}")

    # Number of axes
    n_axes = len(axes)
    if verbose:
        print(f"number of axes: {n_axes}")

    # The shape of the grid (useful for creating outputs)
    shape = list([len(axes_values[axis]) for axis in axes])
    if verbose:
        print(f"shape: {shape}")

    # Determine number of models
    n_models = np.prod(shape)
    if verbose:
        print(f"number of models to run: {n_models}")

    # Create the mesh of the grid
    mesh = np.array(
        np.meshgrid(*[np.array(axes_values[axis]) for axis in axes])
    )

    # Create the list of the models
    model_list = mesh.T.reshape(n_models, n_axes)
    if verbose:
        print("model list:")
        print(model_list)

    # Create a list of the indices
    index_mesh = np.array(np.meshgrid(*[range(n) for n in shape]))
    index_list = index_mesh.T.reshape(n_models, n_axes)
    if verbose:
        print("index list:")
        print(index_list)

    return n_axes, shape, n_models, mesh, model_list, index_list


#: The Cloudy config key of the ionising luminosity threshold
THRESHOLD_KEY = "ionising_luminosity_threshold"


def below_ionising_threshold(incident_grid_file, threshold):
    """Which incident points have too few ionising photons to run Cloudy on.

    Cloudy can fail on (and has nothing to do for) an incident spectrum with
    almost no ionising photons, so points whose log10 specific ionising
    luminosity of HI is below the threshold aren't run.

    Args:
        incident_grid_file (str)
            The incident grid.
        threshold (float)
            The lowest log10_specific_ionising_luminosity/HI run (the Cloudy
            config's ionising_luminosity_threshold), or None for none.

    Returns:
        numpy.ndarray of bool
            True at each incident grid point below the threshold.
    """
    import h5py

    with h5py.File(incident_grid_file, "r") as hf:
        # Not every incident grid has Q (e.g. Yggdrasil's nebular ones):
        # without a threshold it isn't needed
        if threshold is None:
            shape = [len(hf["axes"][axis]) for axis in hf.attrs["axes"]]
            return np.zeros(shape, dtype=bool)
        log10_q = hf["log10_specific_ionising_luminosity/HI"][...]
    # A point with no ionising photons at all is -inf (or NaN)
    return ~(log10_q >= float(threshold))


#: Where create_cloudy_inputs saves the output resolution's wavelengths
OUTPUT_LAMS_DIR = "output_lams"


def get_output_resolution(params):
    """The resolution a grid's spectra are written at, if not cloudy's.

    Cloudy runs at ``resolution``; ``output_resolution`` (coarser) has the
    spectra resampled onto that resolution's wavelengths when the grid is
    assembled, e.g. to run finely but store the standard wavelengths.

    Args:
        params (dict)
            The cloudy parameters.

    Returns:
        float or None
            The output resolution, or None if the spectra are written at
            cloudy's own.

    Raises:
        ValueError
            If the output resolution is finer than cloudy's.
    """
    resolution = float(params.get("resolution", 1.0))
    output_resolution = params.get("output_resolution")
    if output_resolution is None or float(output_resolution) == resolution:
        return None
    if float(output_resolution) < resolution:
        raise ValueError(
            f"output_resolution ({output_resolution}) can't be finer than "
            f"the resolution cloudy runs at ({resolution})."
        )
    return float(output_resolution)


def get_cloudy_lams(
    cloudy_executable_path, cloudy_version, resolution, directory
):
    """Cloudy's wavelengths, from a one-zone run of cloudy itself.

    Cloudy's cells aren't simply geometric (it nudges them at ionisation
    edges), so the only exact source of its wavelengths is cloudy. The run's
    continuum, saved as every grid run saves it, is kept in
    <directory>/lams.cont and reused if it's already there.

    Args:
        cloudy_executable_path (str)
            The cloudy directory, holding <cloudy_version>/source/cloudy.exe.
        cloudy_version (str)
            The cloudy version, e.g. "c23.01".
        resolution (float)
            Cloudy's ``set continuum resolution`` factor.
        directory (str)
            Where to run cloudy.

    Returns:
        np.ndarray
            Cloudy's wavelengths in Angstrom, increasing.
    """
    cont = Path(directory) / "lams.cont"
    if not cont.exists():
        (Path(directory) / "lams.in").write_text(
            "blackbody 50000\n"
            "ionization parameter -2\n"
            "hden 2\n"
            "stop zone 1\n"
            f"set continuum resolution {resolution}\n"
            'save last continuum "lams.cont" units Angstroms\n'
        )
        cloudy = f"{cloudy_executable_path}/{cloudy_version}"
        run = subprocess.run(
            [f"{cloudy}/source/cloudy.exe", "-r", "lams"],
            cwd=directory,
            env=os.environ | {"CLOUDY_DATA_PATH": f"{cloudy}/data/:./"},
            capture_output=True,
            text=True,
        )
        if not cont.exists():
            raise RuntimeError(
                f"Cloudy didn't save its wavelengths ({directory}/lams.out):"
                f"\n{run.stdout[-2000:]}{run.stderr[-2000:]}"
            )
    return read_cloudy_lams(directory)


def read_cloudy_lams(directory):
    """Cloudy's wavelengths saved by get_cloudy_lams.

    Args:
        directory (str)
            The directory holding lams.cont.

    Returns:
        np.ndarray
            Cloudy's wavelengths in Angstrom, increasing.
    """
    cont = Path(directory) / "lams.cont"
    return np.loadtxt(cont, delimiter="\t", usecols=0)[::-1]


def check_grain_resolution(cloudy_executable_path, cloudy_version, resolution):
    """Check cloudy's grain opacities were compiled at the run's resolution.

    Grain opacities are compiled for one continuum resolution, which each
    .opc file records (as the hex of a double, on its "check 4" line).
    Cloudy only refuses a mismatch once each model starts, so every model of
    a grid would fail; this catches it before any are made.

    Args:
        cloudy_executable_path (str)
            The cloudy directory, holding <cloudy_version>/data.
        cloudy_version (str)
            The cloudy version, e.g. "c23.01".
        resolution (float)
            Cloudy's ``set continuum resolution`` factor.

    Raises:
        ValueError
            If any grain opacity file was compiled at another resolution, or
            records none.
    """
    data = Path(f"{cloudy_executable_path}/{cloudy_version}/data")
    wrong = []
    for opc in sorted(data.glob("*.opc")):
        compiled = None
        with open(opc) as f:
            for line in f:
                if line.rstrip().endswith("# check 4"):
                    compiled = struct.unpack(
                        ">d", bytes.fromhex("".join(line.split()[:2]))
                    )[0]
                    break
        if compiled is None or not np.isclose(compiled, resolution):
            wrong.append(f"{opc.name} ({compiled})")
    if wrong:
        raise ValueError(
            f"The grain opacities in {data} weren't compiled at the run's "
            f"continuum resolution ({resolution}): {', '.join(wrong)}. "
            "Point the cloudy executable path at a cloudy whose grains were "
            "compiled with 'set continuum resolution "
            f"{resolution}' and 'compile grains'."
        )

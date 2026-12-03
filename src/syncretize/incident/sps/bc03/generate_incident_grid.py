"""
Download BC03 and convert to HDF5 synthesizer grid.

Example:
    python generate_incident_grid.py \
    --input-dir path/to/input/dir \
    --grid-dir path/to/grid/dir \
"""

import gzip
import os
import shutil
import tarfile

import numpy as np
import requests
from tqdm import tqdm
from unyt import Hz, angstrom, dimensionless, erg, s, yr

from syncretize.incident.builder import (
    GridSpec,
    Output,
    build_grid,
    table_point,
)
from syncretize.incident.sps.utils import get_model_filename, read_bc03
from syncretize.parser import Parser, load_params


def decompress_gz_recursively(directory):
    """Decompress all .gz files in a directory and its subdirectories."""
    for root, dirs, files in os.walk(directory):
        for file in files:
            if file.endswith(".gz"):
                gz_file_path = os.path.join(root, file)
                with gzip.open(gz_file_path, "rb") as gz_file:
                    with open(gz_file_path[:-3], "wb") as decompressed_file:
                        shutil.copyfileobj(gz_file, decompressed_file)
                os.remove(gz_file_path)


def extract_and_decompress_tgz(file_path, extract_path):
    """Extract and decompress a .tgz file."""
    with tarfile.open(file_path, "r:gz") as tar:
        tar.extractall(path=extract_path)

    decompress_gz_recursively(extract_path)


def download_data(input_dir):
    """Download BC03 data and extract it."""
    # Define base path
    save_path = "bc03.models.padova_2000_chabrier_imf.tar.gz"

    url = (
        "http://www.bruzual.org/bc03/Original_version_2003/"
        "bc03.models.padova_2000_chabrier_imf.tar.gz"
    )

    # Call the server and get the response
    response = requests.get(url, stream=True)

    # Sizes in bytes.
    total_size = int(response.headers.get("content-length", 0))
    block_size = 1024

    # Stream the file to disk with a nice progress bar.
    with tqdm(total=total_size, unit="B", unit_scale=True) as progress_bar:
        with open(save_path, "wb") as f:
            for chunk in response.iter_content(block_size):
                progress_bar.update(len(chunk))
                f.write(chunk)

    # Untar the file and uncompress the contents
    extract_and_decompress_tgz(save_path, input_dir)
    os.remove(save_path)


def setup(config_file, input_dir):
    """Read the config and the BC03 tables (see syncretize.incident.builder).

    Args:
        config_file (str)
            The parameter file.
        input_dir (str)
            The directory holding the source data, in a bc03 subdirectory.

    Returns:
        GridSpec
            The whole grid, as a single point.
    """
    # open the config file (BC03 2003 has nothing to choose)
    load_params(config_file)

    model = {
        "sps_name": "bc03",
        "sps_version": "2003",
        "sps_variant": "padova00",
        "imf_type": "chabrier03",  # named IMF or bpl (broken power law)
        "imf_masses": [0.1, 100],
        "imf_slopes": False,
        "alpha_enhancement": False,
    }

    # Create synthesizer style model name
    synthesizer_model_name = get_model_filename(model)
    print(synthesizer_model_name)

    # The downloaded data are in <input_dir>/bc03, which holds the bc03
    # release directory
    input_dir = f"{input_dir}/bc03"

    # Define base path
    basepath = f"{input_dir}/bc03/models/Padova2000/chabrier/"

    # Define files
    files = [
        "bc2003_hr_m122_chab_ssp.ised_ASCII",
        "bc2003_hr_m132_chab_ssp.ised_ASCII",
        "bc2003_hr_m142_chab_ssp.ised_ASCII",
        "bc2003_hr_m152_chab_ssp.ised_ASCII",
        "bc2003_hr_m162_chab_ssp.ised_ASCII",
        "bc2003_hr_m172_chab_ssp.ised_ASCII",
    ]

    out = read_bc03([basepath + s for s in files])

    metallicities = out[1]

    ages = out[2]
    ages[0] = 1e5

    lam = out[3]
    nu = 3e8 / (lam * 1e-10)

    spec = out[0]

    spec = np.swapaxes(spec, 0, 1)  # make (age, metallicity, wavelength)

    spec *= 3.826e33  # erg s^-1 AA^-1 Msol^-1
    spec *= lam / nu  # erg s^-1 Hz^-1 Msol^-1

    return GridSpec(
        grid_name=synthesizer_model_name,
        model=model,
        axes={
            "ages": ages * yr,
            "metallicities": metallicities * dimensionless,
        },
        wavelength=lam * angstrom,
        outputs={"incident": Output(units=erg / s / Hz)},
        alt_axes=("ages", "metallicities"),
        # A dictionary with Boolean values for each axis, where True
        # indicates that the attribute should be interpolated in
        # logarithmic space.
        log_on_read={"ages": True, "metallicities": False},
        weight="initial_masses",
        data={"outputs": {"incident": spec}},
    )


#: The whole table is read in setup, so the grid is a single point
generate_point = table_point


if __name__ == "__main__":
    # Set up the command line arguments
    parser = Parser(description="BC03 download and grid creation")

    # parameter file to use
    parser.add_argument("--config-file", type=str, required=True)

    # Unpack the arguments
    args = parser.parse_args()

    # the directory to store downloaded input files
    input_dir = f"{args.input_dir}/bc03"

    # create directory to store downloaded output if it doesn't exist
    if not os.path.exists(input_dir):
        os.mkdir(input_dir)

    # Download data if asked
    if args.download:
        download_data(input_dir)

    # Get and write the grid
    build_grid(
        setup(args.config_file, args.input_dir),
        generate_point,
        args.grid_dir,
        param_file=args.config_file,
        cores=args.cores,
    )

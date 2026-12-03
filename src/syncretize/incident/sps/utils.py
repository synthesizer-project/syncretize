import gzip
import os
import re
import shutil
import tarfile
from urllib.parse import parse_qs, quote, urlparse

import numpy as np
import requests
from tqdm import tqdm


def get_model_filename(model, axis_name=None):
    """Build an SPS grid filename following Synthesizer conventions."""
    synthesizer_model_name = f"{model['sps_name']}"

    if model["sps_version"] is not False:
        synthesizer_model_name += f"-{model['sps_version']}"

    if model["sps_variant"] is not False:
        synthesizer_model_name += f"-{model['sps_variant']}"

    # Mass limits label
    mass_limits_label = ",".join(
        map(lambda x: str(np.round(x, 2)), model["imf_masses"])
    )

    synthesizer_model_name += f"_{model['imf_type']}-{mass_limits_label}"

    # IMF slope label
    if model["imf_type"] == "bpl":
        imf_slopes_label = ",".join(
            map(lambda x: str(np.round(x, 2)), model["imf_slopes"])
        )
        synthesizer_model_name += "-" + imf_slopes_label

    # If alpha enhancement varies then say so
    if model["alpha_enhancement"] is not False:
        synthesizer_model_name += f"_alpha{model['alpha_enhancement']}"

    # Higher-dimensional axes extend the canonical SPS/IMF name.
    if axis_name is not None:
        synthesizer_model_name += f"_axis-{axis_name}"

    return synthesizer_model_name


def download_sharepoint_file(share_url, path, destination):
    """
    Download a file from a public SharePoint folder link.

    Opening the folder's sharing link gives the session access to the folder
    (no login), and SharePoint's REST API then serves its files.

    Args:
        share_url (str)
            The folder's sharing link, e.g.
            "https://<tenant>.sharepoint.com/:f:/s/<site>/<token>".
        path (str)
            The file's path within the folder, e.g. "subfolder/file.tar.gz".
        destination (str)
            The file to write.
    """
    session = requests.Session()
    response = session.get(share_url, timeout=60)
    response.raise_for_status()

    # The link redirects to the folder's page, whose "id" is the folder's
    # path on the server, /sites/<site>/<library>/...
    page = urlparse(response.url)
    folder = parse_qs(page.query)["id"][0]
    site = f"{page.scheme}://{page.netloc}" + "/".join(folder.split("/")[:3])
    url = (
        f"{site}/_api/web/GetFileByServerRelativeUrl("
        f"'{quote(f'{folder}/{path}')}')/$value"
    )

    # Written under a temporary name, so an interrupted download isn't
    # mistaken for a whole one
    with session.get(url, stream=True, timeout=60) as response:
        response.raise_for_status()
        total = int(response.headers.get("content-length", 0))
        with open(destination + ".part", "wb") as file, tqdm(
            total=total, unit="B", unit_scale=True, desc=os.path.basename(path)
        ) as progress:
            for chunk in response.iter_content(1 << 20):
                file.write(chunk)
                progress.update(len(chunk))
    os.replace(destination + ".part", destination)


def extract_gzipped_tables(archive, directory, prefixes):
    """
    Extract the gzipped tables (<name>.gz) an archive holds, decompressed.

    Args:
        archive (str)
            The (tar) archive.
        directory (str)
            The directory to write the tables to (as <name>).
        prefixes (tuple of str)
            Only tables whose names start with one of these are extracted.

    Returns:
        list of str
            The tables written.
    """
    os.makedirs(directory, exist_ok=True)
    written = []
    with tarfile.open(archive) as tar:
        for member in tar:
            name = os.path.basename(member.name)
            if not member.isfile() or not name.startswith(tuple(prefixes)):
                continue
            path = os.path.join(directory, name.removesuffix(".gz"))
            with tar.extractfile(member) as packed, open(path, "wb") as out:
                if name.endswith(".gz"):
                    with gzip.open(packed) as table:
                        shutil.copyfileobj(table, out)
                else:
                    shutil.copyfileobj(packed, out)
            written.append(path)
    return written


def _read_bc03_record(file, rest):
    """
    Read one record of a BC03 ASCII table.

    A record is a count N followed by N numbers. It may start part way
    through a line and run over several.

    Args:
        file (file)
            The open table.
        rest (list of float)
            The numbers left on the last line read.

    Returns:
        numpy.ndarray
            The record's numbers.
        list of float
            The numbers left on the last line read.
    """
    if not rest:
        rest = [float(x) for x in file.readline().split()]
    count, rest = int(rest[0]), rest[1:]
    values = []
    while len(values) + len(rest) < count:
        values += rest
        rest = [float(x) for x in file.readline().split()]
    used = count - len(values)
    return np.array(values + rest[:used]), rest[used:]


def read_bc03(files):
    """
    Read BC03 SSP spectra from their ASCII tables (*.ised_ASCII).

    Args:
        files (list of str)
            One table per metallicity.

    Returns:
        numpy.ndarray
            The spectra, [metallicity, age, wavelength], in Lsol/AA/Msol.
        numpy.ndarray
            The metallicities.
        numpy.ndarray
            The ages (yr).
        numpy.ndarray
            The wavelengths (AA).

    Raises:
        ValueError
            If the tables' ages or wavelengths differ, or a spectrum has
            the wrong length.
    """
    ages = lams = None
    metallicities, seds = [], []
    for path in files:
        print("Converting file", path)
        with open(path) as file:
            file_ages, rest = _read_bc03_record(file, [])
            if ages is None:
                ages = file_ages
            elif not np.array_equal(file_ages, ages):
                raise ValueError(f"{path}: age bins differ from {files[0]}")

            # Five header lines; the last holds the metallicity
            for _ in range(5):
                line = file.readline()
            metallicities.append(
                float(re.search(r"Z=([0-9]+\.?[0-9]*)", line).group(1))
            )

            file_lams, rest = _read_bc03_record(file, rest)
            if lams is None:
                lams = file_lams
            elif not np.array_equal(file_lams, lams):
                raise ValueError(f"{path}: wavelengths differ from {files[0]}")

            sed = np.empty((len(ages), len(lams)))
            for i in range(len(ages)):
                lums, rest = _read_bc03_record(file, rest)
                if len(lums) != len(lams):
                    raise ValueError(
                        f"{path}: age {i} has {len(lums)} wavelengths, "
                        f"not {len(lams)}"
                    )
                sed[i] = lums
                # Each spectrum is followed by a record we don't need
                _, rest = _read_bc03_record(file, rest)
            seds.append(sed)

    return np.array(seds), np.array(metallicities), ages, lams

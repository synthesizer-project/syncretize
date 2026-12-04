import gzip
import os
import re
import shutil
import sys
import tarfile
from urllib.parse import parse_qs, quote, urlparse

import numpy as np
import requests
from tqdm import tqdm

# import function from incident_utils module
# allow it to see anything two folders up so that grid_utils and
# incident_utils can be accessed
sys.path.append(os.path.join(os.path.dirname(__file__), "../.."))
# import incident_utils

# __tag__ = incident_utils.__tag__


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


def readBC03Array(file, lastLineFloat=None):
    """Read a record from bc03 ascii file. The record starts with the
       number of elements N and is followed by N numbers. The record may
       or may not start within a line, i.e. a line need not necessarily
       start with a record.
    Parameters:
    ----------------------------------------------------------------------
    file: handle on open bc03 ascii file
    lastLineFloat: still open line from last line read, in case of a
                   record starting mid-line.
    Returns array, lastLine, where:
    ----------------------------------------------------------------------
    array = The array values read from the file
    lastLine = The remainder of the last line read (in floating format),
               for continued reading of the file
    """

    if lastLineFloat is None or len(lastLineFloat) == 0:
        # Nothing in last line, so read next line
        line = file.readline()
        lineStr = line.split()
        lastLineFloat = [float(x) for x in lineStr]
    # Read array 'header' (i.e. number of elements)
    arrayCount = int(lastLineFloat[0])  # Length of returned array
    array = np.empty(arrayCount)  # Initialise the array
    lastLineFloat = lastLineFloat[1 : len(lastLineFloat)]
    iA = 0  # Running array index
    while True:  # Read numbers until array is full
        for iL in range(0, len(lastLineFloat)):  # Loop numbers in line
            array[iA] = lastLineFloat[iL]
            iA = iA + 1
            if iA >= arrayCount:  # Array is full so return
                return array, lastLineFloat[iL + 1 :]
        line = file.readline()  # Went through the line so get the next one
        lineStr = line.split()
        lastLineFloat = [float(x) for x in lineStr]


def convertBC03(files=None):
    """Convert BC03 outputs
    Parameters (user will be prompted for those if not present):
    ----------------------------------------------------------------------
    files: list of each BC03 SED ascii file, typically named
           bc2003_xr_mxx_xxxx_ssp.ised_ASCII
    """

    # Prompt user for files if not provided
    if files is None:
        print(
            "Please write the model to read",
        )
        files = []
        while True:
            filename = input("filename >")
            if filename == "":
                break
            files.append(filename)
        print("ok checking now")
        if not len(files):
            print("No BC03 files given, nothing do to")
            return

    # Initialise
    ageBins = None
    lambdaBins = None
    metalBins = [None] * len(files)
    seds = np.array([[[None]]])

    print("Reading BC03 files and converting...")
    # Loop SED tables for different metallicities
    for iFile, fileName in enumerate(files):
        print("Converting file ", fileName)
        file = open(fileName, "r")
        # file = gzip.open(f'{fileName}.gz', 'rb')

        ages, lastLine = readBC03Array(file)  # Read age bins
        nAge = len(ages)
        print("Number of ages: %s" % nAge)
        if ageBins is None:
            ageBins = ages
            seds.resize(
                (seds.shape[0], len(ageBins), seds.shape[2]), refcheck=False
            )
        if not np.array_equal(ages, ageBins):  # check for consistency
            raise ValueError(
                "Age bins are not identical everywhere: cancelling conversion"
            )
        # Read four (five ?) useless lines
        line = file.readline()
        line = file.readline()
        line = file.readline()
        line = file.readline()
        line = file.readline()

        print(line)
        # These last three lines are identical and contain the metallicity
        (jmetal,) = re.search(r"Z=([0-9]+\.?[0-9]*)", line).groups()
        metalBins[iFile] = eval(jmetal)
        seds.resize(
            (len(metalBins), seds.shape[1], seds.shape[2]), refcheck=False
        )
        # Read wavelength bins
        lambdas, lastLine = readBC03Array(file, lastLineFloat=lastLine)
        if lambdaBins is None:  # Write wavelengths to sed file
            lambdaBins = lambdas
            seds.resize(
                (seds.shape[0], seds.shape[1], len(lambdaBins)), refcheck=False
            )
        if not np.array_equal(lambdas, lambdaBins):  # check for consistency
            raise ValueError(
                "Wavelength bins are not identical everywhere: cancelling "
                "conversion"
            )
        # Read luminosities
        for iAge in range(0, nAge):
            lums, lastLine = readBC03Array(file, lastLineFloat=lastLine)
            if len(lums) != len(lambdaBins):
                raise ValueError(
                    "Inconsistent number of wavelength bins in BC03"
                )
            # Read useless array
            tmp, lastLine = readBC03Array(file, lastLineFloat=lastLine)
            seds[iFile, iAge] = lums
            progress = (iAge + 1) / nAge
            sys.stdout.write(
                "\rProgress: [{0:50s}] {1:.1f}%".format(
                    "#" * int(progress * 50), progress * 100
                )
            )
        print(" ")
        lastLine = None

    return (
        np.array(seds, dtype=np.float64),
        np.array(metalBins, dtype=np.float64),
        np.array(ageBins, dtype=np.float64),
        np.array(lambdaBins, dtype=np.float64),
    )

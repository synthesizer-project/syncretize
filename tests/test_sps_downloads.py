"""Tests for the helpers that unpack downloaded SPS model archives."""

import gzip
import io
import tarfile

import numpy as np
import pytest

from syncretize.incident.sps.utils import convertBC03, extract_gzipped_tables


def test_extract_gzipped_tables(tmp_path):
    archive = tmp_path / "model.tar.gz"
    with tarfile.open(archive, "w:gz") as tar:
        for name, data in (
            ("spectra-bin.z001.dat.gz", gzip.compress(b"1 2\n")),
            ("colours-bin.z001.dat.gz", gzip.compress(b"3 4\n")),
            ("starmass-bin.z001.dat", b"5 6\n"),
        ):
            member = tarfile.TarInfo(name)
            member.size = len(data)
            tar.addfile(member, io.BytesIO(data))

    written = extract_gzipped_tables(
        archive, tmp_path / "model", ("spectra-", "starmass-")
    )

    # Only the chosen tables, decompressed
    assert sorted(p.split("/")[-1] for p in map(str, written)) == [
        "spectra-bin.z001.dat",
        "starmass-bin.z001.dat",
    ]
    assert (
        tmp_path / "model" / "spectra-bin.z001.dat"
    ).read_bytes() == b"1 2\n"


def _bc03_table(path, z, lams="1000. 2000."):
    # Records run over lines and start part way through them
    path.write_text(
        f"3 0. 1e5\n2e5\nh\nh\nh\nh\n Z={z} X=0.7\n"
        f"2 {lams} 2 1. 2.\n1 9. 2 3.\n4. 1 9.\n2 5. 6. 1 9.\n"
    )
    return str(path)


def test_convertBC03(tmp_path):
    files = [
        _bc03_table(tmp_path / f"m{i}", z) for i, z in enumerate((0.02, 0.004))
    ]

    seds, metallicities, ages, lams = convertBC03(files)

    assert seds.shape == (2, 3, 2)
    assert np.array_equal(seds[1], [[1, 2], [3, 4], [5, 6]])
    assert np.array_equal(metallicities, [0.02, 0.004])
    assert np.array_equal(ages, [0, 1e5, 2e5])
    assert np.array_equal(lams, [1000, 2000])

    # Tables that disagree are an error, not a silent None
    files.append(_bc03_table(tmp_path / "bad", 0.008, lams="1000. 3000."))
    with pytest.raises(ValueError, match="Wavelength bins are not identical"):
        convertBC03(files)

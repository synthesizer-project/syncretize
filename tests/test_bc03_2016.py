"""Tests for the BC03 2016 incident grid script."""

import gzip

from syncretize.incident.sps.bc03.generate_incident_grid_2016 import (
    extract_and_decompress_ised_files,
)


def test_extract_moves_ised_files_to_the_top(tmp_path):
    """The ised and 3color files are decompressed into the given directory.

    Everything else the release unpacks is deleted.
    """
    top = tmp_path / "bc03-2016"
    nested = top / "BC03" / "Miles_Atlas" / "Chabrier_IMF"
    nested.mkdir(parents=True)
    for name in ("model.ised.gz", "model.3color.gz", "other.txt.gz"):
        with gzip.open(nested / name, "wb") as f:
            f.write(name.encode())

    extract_and_decompress_ised_files(str(top))

    assert sorted(p.name for p in top.iterdir()) == [
        "model.3color",
        "model.ised",
    ]
    assert (top / "model.ised").read_text() == "model.ised.gz"

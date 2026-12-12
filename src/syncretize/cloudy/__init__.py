"""The Cloudy subpackage for generating, running and collecting Cloudy grids.

Cloudy 25 shares the Cloudy 23 interface, so ``cloudy25`` is exposed here as a
single canonical alias of ``cloudy23``. Importing the version modules from this
package (rather than redefining the alias in each module) keeps the Cloudy
version handling consistent across the subpackage.
"""

from syncretize.cloudy import cloudy17, cloudy23

# Cloudy 25 uses the same interface as Cloudy 23; alias for semantic clarity.
cloudy25 = cloudy23

__all__ = ["cloudy17", "cloudy23", "cloudy25", "cloudy_module"]


def cloudy_module(cloudy_version):
    """The module writing inputs for, and reading outputs of, a Cloudy version.

    Args:
        cloudy_version (str)
            The version, e.g. "c23.01".

    Returns:
        module
            cloudy17, cloudy23 or cloudy25.
    """
    modules = {"c17": cloudy17, "c23": cloudy23, "c25": cloudy25}
    try:
        return modules[cloudy_version.split(".")[0]]
    except KeyError:
        raise ValueError(f"Unknown Cloudy version: {cloudy_version}") from None

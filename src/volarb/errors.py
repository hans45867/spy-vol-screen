"""Exceptions with a distinct exit code each, so a run fails loudly and recognisably."""


class VolarbError(RuntimeError):
    exit_code = 1


class ConfigError(VolarbError):
    """The configuration file is missing a field or is inconsistent."""
    exit_code = 4


class RequiredDataError(VolarbError):
    """Essential input data could not be obtained or is unusable.

    Raised instead of forward-filling, substituting or silently skipping, so that a run
    without the data it needs stops with a clear message and exit code 2.
    """
    exit_code = 2


class CheckFailedError(VolarbError):
    """An independent recomputation check did not match the pipeline's outputs."""
    exit_code = 3

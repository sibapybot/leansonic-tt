"""Settings from environment variables: LSTT_<NAME>. The tsugumi names TSUGUMI_<NAME> are still accepted, so an
existing tsugumi setup (cache directory, model directory) works unchanged."""
import os


def env(name, default):
    for prefix in ("LSTT_", "TSUGUMI_"):
        v = os.environ.get(prefix + name)
        if v is not None:
            return v
    return default

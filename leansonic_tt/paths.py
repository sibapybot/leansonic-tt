"""Model and weight-cache locations: LSTT_INKLING_DIR / LSTT_INKLING_CACHE (the tsugumi names TSUGUMI_INKLING_DIR /
TSUGUMI_INKLING_CACHE also work). The cache default reuses a tsugumi cache next to this repository when there is one
(the converted files are the same), else `cache/inkling` inside it."""
import os

from .env import env

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_DIR = env("INKLING_DIR", os.path.expanduser("~/models/Inkling-2-Mini"))
_tsugumi = os.path.normpath(os.path.join(ROOT, "..", "tsugumi-cache", "inkling"))
CACHE = env("INKLING_CACHE", _tsugumi if os.path.isdir(_tsugumi) else os.path.join(ROOT, "cache", "inkling"))

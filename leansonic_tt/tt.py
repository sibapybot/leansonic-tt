"""Small helpers for ttnn.generic_op programs: circular-buffer and core-set descriptors.

Every circular buffer of the engine's custom programs is built here, so the tile page sizes come from one
place: the table in `generated_spec.py`, emitted from the Lean 4 specification (spec/LeanSonicTT/Axioms.lean).
"""
import ttnn

from .generated_spec import TILE_BYTES


def tile_bytes(dtype):
    """Bytes of one 32x32 tile of `dtype` (Lean: `tileBytes`)."""
    return TILE_BYTES[str(dtype).split(".")[-1].upper()]


def _cbd(cores, index, ntiles, dtype):
    ps = tile_bytes(dtype)
    return ttnn.CBDescriptor(total_size=ntiles * ps, core_ranges=cores, format_descriptors=[
        ttnn.CBFormatDescriptor(buffer_index=index, data_format=dtype, page_size=ps)])


def _cores(coords):
    return ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(x, y), ttnn.CoreCoord(x, y)) for x, y in coords])

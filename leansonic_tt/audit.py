"""Resource audit of the engine's custom programs (Gate 3a: runtime <-> Lean kernel table).

Every custom program runs through ttnn.generic_op. With LSTT_AUDIT=<path.json>, `install()` wraps that call and
records, once per distinct program configuration, what the Lean specification reasons about:

  kernels     the kernel source files (basenames, sorted)
  cores       number of cores the program uses
  cb_bytes    the largest per-core sum of circular-buffer sizes (the L1 the program claims below the L1 buffers)
  cbs         (buffer index, data format, page size, total size) of every circular buffer
  fp32_acc    fp32_dest_acc_en of the compute kernel (None without one)

`dump()` writes the records plus the device's L1 state (bank size, the largest contiguous free block per bank,
measured after the engine finished allocating). `ci/check_kernel_table.py` compares the file against the table
emitted from spec/LeanSonicTT/Inkling/KernelTable.lean.
"""
import atexit
import json
import os

from .env import env

_records = {}
_l1 = {}
_installed = [False]


# tt::DataFormat codes (tt_backend_api_types.hpp) -> the names generated_spec.TILE_BYTES uses
_DF = {0: "FLOAT32", 5: "BFLOAT16", 6: "BFLOAT8_B", 7: "BFLOAT4_B", 24: "UINT32", 8: "INT32", 9: "UINT16", 30: "UINT8"}


def _fmt(fd):
    code = int(fd.data_format_as_uint8)
    return _DF.get(code, f"DF{code}")


def _record(prog):
    kernels = sorted(os.path.basename(str(k.kernel_source)) for k in prog.kernels)
    per_core = {}
    cbs = []
    for cb in prog.cbs:
        fds = list(cb.format_descriptors)
        for fd in fds:
            cbs.append((int(fd.buffer_index), _fmt(fd), int(fd.page_size), int(cb.total_size)))
        for r in cb.core_ranges.ranges():
            for x in range(r.start.x, r.end.x + 1):
                for y in range(r.start.y, r.end.y + 1):
                    per_core[(x, y)] = per_core.get((x, y), 0) + int(cb.total_size)
    cores = set()
    for k in prog.kernels:
        for r in k.core_ranges.ranges():
            for x in range(r.start.x, r.end.x + 1):
                for y in range(r.start.y, r.end.y + 1):
                    cores.add((x, y))
    fp32 = None
    for k in prog.kernels:
        cfg = k.config
        if hasattr(cfg, "fp32_dest_acc_en"):
            fp32 = bool(cfg.fp32_dest_acc_en)
    rec = dict(kernels=kernels, cores=len(cores), cb_bytes=max(per_core.values(), default=0),
               cbs=sorted(set(cbs)), fp32_acc=fp32,
               max_x=max((x for x, _ in cores), default=0), max_y=max((y for _, y in cores), default=0))
    key = json.dumps(rec, sort_keys=True)
    _records[key] = rec


def install():
    """Wrap ttnn.generic_op when LSTT_AUDIT is set. Safe to call more than once."""
    path = env("AUDIT", "")
    if not path or _installed[0]:
        return
    import ttnn

    orig = ttnn.generic_op

    def generic_op(ins, prog, *a, **kw):
        try:
            _record(prog)
        except Exception as e:  # the audit must never change what runs
            _records[f"error:{e}"] = dict(error=str(e))
        return orig(ins, prog, *a, **kw)

    ttnn.generic_op = generic_op
    _installed[0] = True
    atexit.register(dump, path)


def note_device(dev):
    """L1 state after the engine allocated its persistent buffers (call after load / trace capture)."""
    import ttnn
    v = ttnn.get_memory_view(dev, ttnn.BufferType.L1)
    g = dev.compute_with_storage_grid_size()
    _l1.update(bank_bytes=int(v.total_bytes_per_bank), allocated_per_bank=int(v.total_bytes_allocated_per_bank),
               largest_free_per_bank=int(v.largest_contiguous_bytes_free_per_bank), grid=[g.x, g.y],
               dram_banks=int(dev.dram_grid_size().x),
               noc_x=[int(dev.worker_core_from_logical_core(ttnn.CoreCoord(x, 0)).x) for x in range(g.x)],
               noc_y=[int(dev.worker_core_from_logical_core(ttnn.CoreCoord(0, y)).y) for y in range(g.y)])


def dump(path=None):
    path = path or env("AUDIT", "")
    if not path:
        return
    progs = sorted(_records.values(), key=lambda r: (r.get("kernels", []), r.get("cb_bytes", 0), r.get("cores", 0)))
    with open(path, "w") as f:
        json.dump(dict(device=_l1, programs=progs), f, indent=1)

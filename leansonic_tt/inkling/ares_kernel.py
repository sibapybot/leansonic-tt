"""Inkling decode: block attention residual (+ rms norm with weight) of one token in two programs
(kernels/ink_ar_*.cpp; by default fused into one program, phase 3). With T = [blocks (rows 0..nb-1, normalized) | h raw (row nb) | queries (rows 31, 30, ..)]:
  phase 1 (NC1 cores): Gram partials T T^T over column tiles
  phase 2 (NC2 cores): G = sum; scores, rms(h), softmax and the output rms from G (scalar, on the writer);
    AI_k = sum_j w_kj N_j, XN_k = rms_norm(AI_k) * ln_k, TOUT = stack with row nb = rmsnorm(h)
Replaces rms_norm(h), the stack (matmul + add), attn_res1 (6 ops) and the rms_norm with weight.

    ar = InkAres(dev, H=2304, eps=1e-6)
    QT = ar.queries(Q)          # Q [nq, H] pre-scaled queries -> DRAM tile tensor
    LN = ar.norm(w)             # [H] norm weight -> DRAM tile tensor (all rows)
    ai, xn, tout = ar(h, NB, nb, QT, nq, lns=[LN..] or None, tout=buffer or None)  # ai or xn is None
"""
import os
import struct

import torch
import ttnn

from ..env import env
from ..tt import _cbd, _cores

KDIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "kernels")


def fbits(x):
    return struct.unpack("<I", struct.pack("<f", float(x)))[0]


class InkAres:
    def __init__(self, dev, H=2304, eps=1e-6, NC1=12, NC2=24, maxnb=5):
        self.dev, self.H, self.eps = dev, H, eps
        HT = H // 32
        assert HT % NC1 == 0 and HT % NC2 == 0
        self.NC1, self.NC2, self.NT1, self.NT2 = NC1, NC2, HT // NC1, HT // NC2
        grid = dev.compute_with_storage_grid_size()
        self.c1 = [(i % grid.x, i // grid.x) for i in range(NC1)]
        self.c2 = [(i % grid.x, i // grid.x) for i in range(NC2)]
        bf, f32 = ttnn.bfloat16, ttnn.float32
        k1, k2 = _cores(self.c1), _cores(self.c2)
        N1, N2 = self.NT1, self.NT2
        self.cbs1 = [_cbd(k1, 0, N1, bf), _cbd(k1, 1, N1, bf), _cbd(k1, 2, N1, bf), _cbd(k1, 3, 1, bf),
                     _cbd(k1, 5, N1, bf), _cbd(k1, 8, 1, f32)]
        self.cbs2 = [_cbd(k2, 0, N2, bf), _cbd(k2, 1, N2, bf), _cbd(k2, 2, N2, bf), _cbd(k2, 3, 1, bf),
                     _cbd(k2, 4, 8, f32), _cbd(k2, 5, N2, bf), _cbd(k2, 6, 2, bf), _cbd(k2, 8, 1, f32),
                     _cbd(k2, 9, 9, bf), _cbd(k2, 10, 2, bf), _cbd(k2, 16, 2, bf), _cbd(k2, 17, 2, bf),
                     _cbd(k2, 18, 2, bf)]
        c = ttnn.ComputeConfigDescriptor()
        c.math_fidelity = ttnn.MathFidelity.HiFi4
        c.fp32_dest_acc_en = True
        c.math_approx_mode = False
        utd = [ttnn.UnpackToDestMode.Default] * 64
        utd[4] = ttnn.UnpackToDestMode.UnpackToDestFp32  # the Gram partials summed in full float32 (not via SrcA)
        c.unpack_to_dest_mode = utd
        self.ccfg = c
        L1 = ttnn.L1_MEMORY_CONFIG
        # fused (default): both phases in one program on the NC2 cores (one Gram partial per core + a barrier)
        self.fused = env("INKLING_ARES_FUSED", "1") == "1"
        self.part = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, 32 * max(NC1, NC2), 32]), f32, ttnn.TILE_LAYOUT,
                                                   dev, L1)
        self.noc2 = []
        for x, y in self.c2:
            w = dev.worker_core_from_logical_core(ttnn.CoreCoord(x, y))
            self.noc2 += [w.x, w.y]
        self.grid, self.maxnb, self.MT = grid, maxnb, 4  # MT: tokens of a verify step (one core copy each)
        self.part_m = None  # partials of a verify step (DRAM: L1 is at the edge), made on first use
        self.AIm = None  # L1 outputs of a verify step (alloc_multi): rows are written, not whole tiles
        z = lambda mem=L1: ttnn.from_torch(torch.zeros(1, 1, 32, H), dtype=bf, layout=ttnn.TILE_LAYOUT, device=dev,
                                           memory_config=mem)
        self.AI = [z()] + [z(ttnn.DRAM_MEMORY_CONFIG) for _ in range(2)]  # 1, 2: full layers only (whole tiles)
        self.XN = self.AI  # one of the two is written (XN with norm weights, AI without)
        self.XS = None  # set_sharded(): XN in the input sharding of the next (DRAM-sharded) linear
        self.zbuf = z
        sh = torch.zeros(1, 1, 32 * maxnb, 32)
        for r in range(maxnb):
            sh[0, 0, 32 * r + r, 0] = 1.0
        self.sh = ttnn.from_torch(sh, dtype=bf, layout=ttnn.TILE_LAYOUT, device=dev,
                                  memory_config=ttnn.DRAM_MEMORY_CONFIG)

    def alloc_multi(self):
        """Buffers of verify steps (before any trace capture): 4 L1 outputs (rows), the partials, the shift tiles."""
        if self.AIm is None:
            self.AIm = [self.zbuf() for _ in range(4)]  # L1: concurrent 32-byte row writes into DRAM race
            self._multi_consts()

    def set_sharded(self, mem):
        """Buffers for XN written directly in a linear's width-sharded input layout (no conversion op)."""
        self.XS = [ttnn.from_torch(torch.zeros(1, 1, 32, self.H), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT,
                                   device=self.dev, memory_config=mem)]  # one query only (L1 is tight in prefill)

    def queries(self, Q):
        Q = Q.float().reshape(-1, self.H)
        t = torch.zeros(1, 1, 32, self.H)
        for k in range(Q.shape[0]):
            t[0, 0, 31 - k] = Q[k]
        return ttnn.from_torch(t, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=self.dev,
                               memory_config=ttnn.DRAM_MEMORY_CONFIG)

    def norm(self, w):
        w = (w if isinstance(w, torch.Tensor) else ttnn.to_torch(w)).float().reshape(-1, w.shape[-1])[0, :self.H]
        return ttnn.from_torch(w.view(1, 1, 1, -1).expand(1, 1, 32, self.H).contiguous(), dtype=ttnn.bfloat16,
                               layout=ttnn.TILE_LAYOUT, device=self.dev, memory_config=ttnn.DRAM_MEMORY_CONFIG)

    def _multi_consts(self):
        if self.part_m is None:
            MT, mnb = self.MT, self.maxnb
            self.part_m = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, 32 * self.NC2 * MT, 32]), ttnn.float32,
                                                         ttnn.TILE_LAYOUT, self.dev, ttnn.DRAM_MEMORY_CONFIG)
            sh = torch.zeros(1, 1, 32 * mnb * MT, 32)
            for t in range(MT):
                for r in range(mnb):
                    sh[0, 0, 32 * (t * mnb + r) + r, t] = 1.0  # page t * maxnb + r: row t -> row r
            self.sh_m = ttnn.from_torch(sh, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=self.dev,
                                        memory_config=ttnn.DRAM_MEMORY_CONFIG)

    def _prog(self, phase, x, NB, nb, QT, nq, lns, tout, outs, ntok=1):
        coords, NT = (self.c1, self.NT1) if phase == 1 else (self.c2, self.NT2)
        part, sh = self.part, self.sh
        if ntok > 1:  # one copy of the NC2 cores per token
            assert phase == 3 and ntok <= self.MT
            self._multi_consts()
            part, sh = self.part_m, self.sh_m
            coords = [(i % self.grid.x, i // self.grid.x) for i in range(self.NC2 * ntok)]
        ncp = self.NC2 if phase == 3 else self.NC1  # partials summed in phase 2 / 3
        cores = _cores(coords)
        K = lambda src, ct, rt, cfg: ttnn.KernelDescriptor(
            kernel_source=os.path.join(KDIR, src), source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=cores, compile_time_args=ct, runtime_args=rt, config=cfg)
        nbt = NB if NB is not None else x
        ln = (list(lns) + [lns[0]] * 3)[:3] if lns else [QT] * 3
        r_ct = []
        for t in (x, nbt, QT, sh, part, ln[0]):
            r_ct += ttnn.TensorAccessorArgs(t).get_compile_time_args()
        to = tout if tout is not None else self.AI[0]
        use_ln = int(bool(lns))
        ai = (list(outs[:nq]) + [outs[0]] * 4)[:4]
        w_ct = ttnn.TensorAccessorArgs(part).get_compile_time_args()
        for t in ai + [to]:  # one accessor per output: the buffers may live in different memories
            w_ct += ttnn.TensorAccessorArgs(t).get_compile_time_args()
        r_rt, c_rt, w_rt = [], [], []
        HT = self.H // 32
        n2 = self.NC2
        if ntok > 1:
            nocs = [self.dev.worker_core_from_logical_core(ttnn.CoreCoord(*xy)) for xy in coords]
        for i, (cx, cy) in enumerate(coords):
            t, ci = (i // n2, i % n2) if ntok > 1 else (0, i)
            j0 = ci * NT
            grp = self.noc2 if ntok == 1 else [v for w in nocs[t * n2:(t + 1) * n2] for v in (w.x, w.y)]
            r_rt.append(((cx, cy), [x.buffer_address(), nbt.buffer_address(), QT.buffer_address(),
                                    sh.buffer_address(), part.buffer_address()]
                         + [t_.buffer_address() for t_ in ln]
                         + [j0, NT, int(NB is not None), nb, phase, ncp, nq, use_ln]
                         + ([t * self.maxnb, t * HT, t * n2] if phase == 3 else [])))
            c_rt.append(((cx, cy), [phase, NT, int(NB is not None), ncp, nq, use_ln, int(tout is not None)]))
            w_rt.append(((cx, cy), [phase, part.buffer_address(), t * n2 + ci, nb, nq, use_ln, int(tout is not None),
                                    fbits(1.0 / self.H), fbits(self.eps)]
                         + [t_.buffer_address() for t_ in ai] + [to.buffer_address(), j0, NT]
                         + ([n2] + grp + [t, ntok, t * HT] if phase == 3 else [])))
        prog = ttnn.ProgramDescriptor(kernels=[
            K("ink_ar_reader.cpp", r_ct, r_rt, ttnn.ReaderConfigDescriptor()),
            K("ink_ar_writer.cpp", w_ct, w_rt, ttnn.WriterConfigDescriptor()),
            K("ink_ar_compute.cpp", [], c_rt, self.ccfg),
        ], cbs=self.cbs1 if phase == 1 else self.cbs2 if ntok == 1 else [
            ttnn.CBDescriptor(total_size=c.total_size, core_ranges=cores, format_descriptors=list(c.format_descriptors))
            for c in self.cbs2],
            semaphores=[ttnn.SemaphoreDescriptor(id=0, core_ranges=cores, initial_value=0)] if phase == 3 else [])
        ins = [x] + ([NB] if NB is not None else []) + [QT, sh, part]
        if phase >= 2:
            seen = set()
            for t in (lns or []):
                if id(t) not in seen:
                    seen.add(id(t))
                    ins.append(t)
            ins = ins + list(outs[:nq]) + ([tout] if tout is not None else [])
        ttnn.generic_op(ins, prog)

    def __call__(self, x, NB, nb, QT, nq=1, lns=None, tout=None, sharded=False, outs=None, ntok=1):
        """sharded: XN into the set_sharded() buffers (only with norm weights); outs: output buffers (default the
        persistent AI buffers; up to 4 queries with outs).
        ntok > 1 (a verify step): token t = row t of x; NB / tout [1, 1, ntok * 32, H] with token t's block matrix
        in tile row t; results in row t of the outputs (only that row is written: outputs must be in L1; in DRAM,
        cores writing neighbouring 32-byte rows of one 64-byte unit overwrite each other)."""
        assert nb < 5 and (tout is None or nq == 1) and (not sharded or (lns and nq == 1))
        assert nq <= (4 if outs is not None else 3)
        if outs is None:
            outs = self.XS if sharded else self.AI if ntok == 1 else self.AIm
        if ntok > 1:
            self._prog(3, x, NB, nb, QT, nq, lns, tout, outs, ntok)
        elif self.fused:
            self._prog(3, x, NB, nb, QT, nq, lns, tout, outs)
        else:
            self._prog(1, x, NB, nb, QT, nq, lns, tout, outs)
            self._prog(2, x, NB, nb, QT, nq, lns, tout, outs)
        return (None if lns else outs[:nq]), (outs[:nq] if lns else None), tout

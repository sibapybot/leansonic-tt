"""Inkling 2 DSpark draft (mtp.safetensors) on the device, for speculative decoding. Same math as draft_ref.py.

The draft runs a block of 8 rows (row 0 = the anchor token at position p0, rows 1..7 = the mask embedding) through
3 dense layers. Attention keys: the context K / V of the committed positions (made from the target's features,
`commit`) and the block's own K / V (bidirectional), both in one cache per layer: the block's rows are written at
p0..p0+7 (overwritten by context K / V once those positions are committed). The 8 rows are the 8 "users" of a
decode SDPA sharing one cache, every user at cur_pos = p0 + 7. The Markov head then picks the drafts one by one
on the device (base logits + folded hidden_out term, argmax, next markov_w1 row).

    dr = Draft(eng)                       # eng: the target Engine (embedding table, lm_head, cache dir)
    dr.commit(feats, p0)                  # feats [1,1,32,4H] (rows = positions p0.., up to 32): context K / V
    dr.write_inputs(anchor, p0)           # host writes (positions, RoPE, the anchor)
    toks = dr.forward(k)                  # device: k draft tokens (uint32 [1, 32], first k) for p0+1..p0+k
"""
import json
import os

import torch
import ttnn
from safetensors import safe_open

from ..kv_kernel import KVWriteRows
from ..ops import DecodeLinear, cache_path, has_cache

L1 = ttnn.L1_MEMORY_CONFIG
DRAM = ttnn.DRAM_MEMORY_CONFIG
U, UWP = ttnn.UnaryOpType, ttnn.UnaryWithParam


def _ck(fid=ttnn.MathFidelity.HiFi2):
    return ttnn.WormholeComputeKernelConfig(math_fidelity=fid, math_approx_mode=False, fp32_dest_acc_en=True,
                                            packer_l1_acc=True)


class Draft:
    B = 8  # block rows

    def __init__(self, eng, wdtype=ttnn.bfloat8_b):
        self.eng, self.dev = eng, eng.dev
        c = eng.cfg
        model_dir = eng.ck.dir
        with open(os.path.join(model_dir, "config.json")) as f:
            mc = json.load(f)["mtp_config"]
        self.mc = mc
        self.H, self.NH, self.NKV, self.HD = mc["hidden_size"], mc["num_attention_heads"], mc["num_key_value_heads"], \
            mc["head_dim"]
        self.L, self.eps, self.theta = mc["num_hidden_layers"], mc["rms_norm_eps"], mc["rope_theta"]
        self.local = set(mc["local_layer_ids"])
        self.window = mc["sliding_window_size"]
        self.r = mc["markov_rank"]
        self.visits = mc["target_layer_ids"][:-1]
        self.V = c.vocab_unpadded
        H, NH, NKV, HD = self.H, self.NH, self.NKV, self.HD
        self.S = eng.max_seq + 128  # cache rows (a multiple of the SDPA k chunk); the last one is the scratch row
        self.scratch = self.S - 1
        self.kvdt = ttnn.bfloat8_b  # bf16 K / V measured no closer to the reference
        h = safe_open(os.path.join(model_dir, "mtp.safetensors"), framework="pt")
        w = lambda k: h.get_tensor(k).float()
        cache = os.path.join(eng.cache, "draft")
        os.makedirs(cache, exist_ok=True)
        def lin(name, build, shape, dt=wdtype, **kw):
            f = f"{cache}/{name}"
            wt = None if has_cache(f, dt) else build().to(torch.bfloat16)
            return self._lin(DecodeLinear(self.dev, wt, dt, cache_file=f, name=f"draft.{name}", shape=shape, **kw))

        self.alpha = torch.softmax(w("fuse_weight"), dim=-1)  # [L + 1, taps]
        self.layers = []
        for i in range(self.L):
            a = f"layers.{i}."
            s = a + "self_attn."
            d = {}
            I = mc["intermediate_size"]
            d["qkv"] = lin(f"L{i}.qkv", lambda: torch.cat([w(s + "q_proj.weight"), w(s + "k_proj.weight"),
                                                           w(s + "v_proj.weight")]).T, (H, (NH + 2 * NKV) * HD))
            d["o"] = lin(f"L{i}.o", lambda: w(s + "o_proj.weight").T, (NH * HD, H))
            d["gu"] = lin(f"L{i}.gu", lambda: torch.cat([w(a + "mlp.gate_proj.weight"),
                                                         w(a + "mlp.up_proj.weight")]).T, (H, 2 * I))
            # 3 workers per bank: N = H exactly (2 would pad it to 2560)
            d["dn"] = lin(f"L{i}.dn", lambda: w(a + "mlp.down_proj.weight").T, (I, H), workers=3)
            d["I"] = I
            d["ctx"] = lin(f"L{i}.ctx", lambda: torch.cat([w(s + "k_proj_ctx.weight"),
                                                           w(s + "v_proj_ctx.weight")]).T, (H, 2 * NKV * HD))
            d["ln_in"] = self._tt(w(a + "input_layernorm.weight").view(1, H))
            d["ln_post"] = self._tt(w(a + "post_attention_layernorm.weight").view(1, H))
            d["ln_ctx"] = self._tt(w(a + "dflare_norm.weight").view(1, H))
            d["qn"] = self._tt(w(s + "q_norm.weight").view(1, HD))
            d["kn"] = self._tt(w(s + "k_norm.weight").view(1, HD))
            d["kn_ctx"] = self._tt(w(s + "k_norm_ctx.weight").view(1, HD))
            d["kc"] = self._zeros_cache()
            d["vc"] = self._zeros_cache()
            self.layers.append(d)
        self.ln_final = self._tt(w("norm.weight").view(1, H))
        self.mask_rows = self._tt(torch.cat([torch.zeros(1, H), w("mask_embed")[None].expand(self.B - 1, H),
                                             torch.zeros(32 - self.B, H)]).view(1, 1, 32, H))
        # RoPE (neox): x * cos + rot(x) * sin, rot(x) = [-x2, x1] = x @ ROT
        rot = torch.zeros(HD, HD)
        for j in range(HD // 2):
            rot[j + HD // 2, j] = -1.0
            rot[j, j + HD // 2] = 1.0
        self.ROT = self._tt(rot.view(1, 1, HD, HD))
        self.inv = 1.0 / (self.theta ** (torch.arange(0, HD, 2).float() / HD))
        # Markov head: rnn_proj columns [state r | markov_w1[prev] r | hidden H | f_rnn H] -> [gate | cand | o]
        r = self.r
        mh = "markov_head."
        self.mk_ln = self._tt(w(mh + "dflare_norm.weight").view(1, H))
        W = w(mh + "rnn_proj.weight")  # [3r, 2r + 2H]
        self.Wsp = self._tt(W[:, :2 * r].T.contiguous().view(1, 1, 2 * r, 3 * r))
        self.Lh = lin("mk.h", lambda: W[:, 2 * r:2 * r + H].T, (H, 3 * r), dt=ttnn.bfloat16)
        self.Lf = lin("mk.f", lambda: W[:, 2 * r + H:].T, (H, 3 * r), dt=ttnn.bfloat16)
        self.rb = self._tt(w(mh + "rnn_proj.bias").view(1, 1, 1, 3 * r))
        self.W1 = self._cached(f"{cache}/mk.w1", lambda: torch.cat([w(mh + "markov_w1.weight")[:self.V],
                                                                    torch.zeros(1, r)]).view(1, 1, self.V + 1, r),
                               layout=ttnn.ROW_MAJOR_LAYOUT)
        # folded hidden_out: logits_i = base_i + fold_b + tanh(o_i) @ (lm @ hidden_out.weight)^T, in the lm_head's
        # vocabulary chunks (cw columns each; padding columns get -1e4 through fold_b)
        cw, nch = eng.cw, len(eng.lm_chunks)
        self.cw, self.nch = cw, nch
        lm = None

        def lm_rows(j):
            nonlocal lm
            if lm is None:
                lm = eng.ck.get_slice("unembed.weight")[:self.V].float()
            return lm[j * cw:min(self.V, (j + 1) * cw)]

        def fold_chunk(j):
            part = lm_rows(j) @ w(mh + "hidden_out.weight")  # [n, r]
            out = torch.zeros(r, cw)
            out[:, :part.shape[0]] = part.T
            return out
        # the draft's vocabulary projections only steer which tokens get proposed (the verify step decides): bfp4
        # (LSTT_INKLING_DRAFT_HEAD=bfp8 for the target's precision) halves their weight reads
        hd = ttnn.bfloat4_b if os.environ.get("LSTT_INKLING_DRAFT_HEAD", "bfp4") == "bfp4" else wdtype
        self.fold = [lin(f"mk.fold{j}", lambda j=j: fold_chunk(j), (r, cw), dt=hd) for j in range(nch)]
        if hd == wdtype:
            self.head = eng.lm_chunks
        else:
            def head_chunk(j):
                part = lm_rows(j)
                w_ = torch.zeros(H, cw)
                w_[:, :part.shape[0]] = part.T
                return w_
            self.head = [lin(f"lm_head{j}", lambda j=j: head_chunk(j), (H, cw), dt=hd) for j in range(nch)]

        def fold_bias():
            b = torch.full((nch * cw,), -1e4)
            for j in range(nch):
                part = lm_rows(j) @ w(mh + "hidden_out.bias")
                b[j * cw:j * cw + part.numel()] = part
            return b.view(1, 1, 1, -1)
        self.fold_b = self._cached(f"{cache}/mk.fold_b", fold_bias)
        self.FR = self._tt(torch.zeros(1, 1, 32, 3 * r))  # Lf(f_rnn) + bias (row 0), set by commit
        self.CSEL = self._tt(torch.zeros(1, 1, 32, 32))  # row 0 picks the last committed row (host-written)
        # per-step inputs
        self.COS = self._tt(torch.ones(1, self.B, 1, HD))
        self.SIN = self._tt(torch.zeros(1, self.B, 1, HD))
        self.CUR = ttnn.from_torch(torch.zeros(1, dtype=torch.int32), dtype=ttnn.int32, device=self.dev)
        self.KPOS = ttnn.from_torch(torch.full((32,), self.scratch, dtype=torch.int32), dtype=ttnn.int32,
                                    device=self.dev)
        self.TOK = ttnn.from_torch(torch.full((1, 32), self.V, dtype=torch.int32), dtype=ttnn.uint32, device=self.dev)
        self.kvw = KVWriteRows(self.dev, 32, NKV, HD, self.S, self.kvdt)
        # context K / V of committed positions (commit): rows = positions, their own RoPE and KV row tensors
        self.CCOS = self._tt(torch.ones(1, 32, 1, HD))
        self.CSIN = self._tt(torch.zeros(1, 32, 1, HD))
        self.CPOS = ttnn.from_torch(torch.full((32,), self.scratch, dtype=torch.int32), dtype=ttnn.int32,
                                    device=self.dev)
        self.ck = _ck()
        self.ck_hi = _ck(ttnn.MathFidelity.HiFi4)
        self.dbg = None  # a list: forward() appends each depth's intermediates (untraced checks)
        self.sdpa_cfg = ttnn.SDPAProgramConfig(compute_with_storage_grid_size=(8, 8), exp_approx_mode=False,
                                               q_chunk_size=32, k_chunk_size=64)  # 64: L1 room for verify

    # ---------------------------------------------------------------------------------------------- helpers
    def _lin(self, lin):
        fid = {ttnn.bfloat16: ttnn.MathFidelity.HiFi4, ttnn.bfloat4_b: ttnn.MathFidelity.LoFi}.get(
            lin.w.dtype, ttnn.MathFidelity.HiFi2)  # LoFi is exact for bfp4 weights x bf16
        lin.ck = ttnn.WormholeComputeKernelConfig(math_fidelity=fid, math_approx_mode=False,
                                                  fp32_dest_acc_en=True, packer_l1_acc=True)
        return lin

    def _tt(self, x, dt=ttnn.bfloat16, mem=DRAM, layout=ttnn.TILE_LAYOUT):
        return ttnn.from_torch(x.contiguous(), dtype=dt, layout=layout, device=self.dev, memory_config=mem)

    def _cached(self, f, fn, dt=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT):
        if not has_cache(f, dt):
            ttnn.dump_tensor(cache_path(f, dt), ttnn.from_torch(fn().contiguous(), dtype=dt, layout=layout))
        return ttnn.to_device(ttnn.load_tensor(cache_path(f, dt)), self.dev, memory_config=DRAM)

    def _zeros_cache(self):
        return ttnn.from_torch(torch.zeros(1, self.NKV, self.S, self.HD), dtype=self.kvdt,
                               layout=ttnn.TILE_LAYOUT, device=self.dev, memory_config=DRAM)

    def _rope_tabs(self, pos):
        f = torch.tensor(pos, dtype=torch.float32)[:, None] * self.inv[None]  # [n, HD/2]
        cos = torch.cat([f.cos(), f.cos()], -1)
        sin = torch.cat([f.sin(), f.sin()], -1)
        return cos, sin

    def mm(self, a, b, **kw):
        kw.setdefault("memory_config", L1)
        kw.setdefault("compute_kernel_config", self.ck_hi)
        return ttnn.matmul(a, b, **kw)

    def rope(self, x, cos, sin):
        return ttnn.add(ttnn.multiply(x, cos, memory_config=L1),
                        ttnn.multiply(self.mm(x, self.ROT), sin, memory_config=L1), memory_config=L1)

    def heads(self, y, lo, n, rows):
        """Columns lo..lo + n*HD of y [1,1,32,W] rows 0..rows-1 -> [1, rows, n, HD]."""
        t = ttnn.slice(y, (0, 0, 0, lo), (1, 1, rows, lo + n * self.HD), memory_config=L1)
        return ttnn.reshape(t, (1, rows, n, self.HD), memory_config=L1)

    def mix(self, feats, row, ln):
        """feats [1,1,32,taps*H] -> rms_norm(sum_i alpha[row, i] feats_i) * ln [1,1,32,H]."""
        H = self.H
        acc = None
        for i in range(self.alpha.shape[1]):
            t = ttnn.multiply(ttnn.slice(feats, (0, 0, 0, i * H), (1, 1, 32, (i + 1) * H), memory_config=L1),
                              float(self.alpha[row, i]), memory_config=L1)
            acc = t if acc is None else ttnn.add(acc, t, memory_config=L1)
        return ttnn.rms_norm(acc, weight=ln, epsilon=self.eps, memory_config=L1)

    # ---------------------------------------------------------------------------------------------- host side
    @staticmethod
    def _h(v, dt=ttnn.bfloat16, lay=ttnn.TILE_LAYOUT):
        return ttnn.from_torch(v, dtype=dt, layout=lay)

    @staticmethod
    def put(pairs):
        """Write host tensors made by the *_host methods: [(device tensor, host tensor)]."""
        for t, h in pairs:
            ttnn.copy_host_to_device_tensor(h, t)

    def commit_host(self, p0, n):
        """Inputs of a commit of positions p0..p0+n-1 (rows 0..n-1; the rest go to the scratch row)."""
        cos, sin = self._rope_tabs(list(range(p0, p0 + 32)))
        pos = [p0 + j if j < n else self.scratch for j in range(32)]
        sel = torch.zeros(1, 1, 32, 32)
        sel[0, 0, 0, n - 1] = 1.0
        return [(self.CCOS, self._h(cos.view(1, 32, 1, self.HD))), (self.CSIN, self._h(sin.view(1, 32, 1, self.HD))),
                (self.CPOS, self._h(torch.tensor(pos, dtype=torch.int32), ttnn.int32, ttnn.ROW_MAJOR_LAYOUT)),
                (self.CSEL, self._h(sel))]

    def pos_host(self, p0):
        """Position inputs of a draft from anchor position p0."""
        B = self.B
        cos, sin = self._rope_tabs(list(range(p0, p0 + B)))
        pos = [p0 + j if j < B else self.scratch for j in range(32)]
        return [(self.COS, self._h(cos.view(1, B, 1, self.HD))), (self.SIN, self._h(sin.view(1, B, 1, self.HD))),
                (self.CUR, self._h(torch.tensor([p0 + B - 1], dtype=torch.int32), ttnn.int32, ttnn.ROW_MAJOR_LAYOUT)),
                (self.KPOS, self._h(torch.tensor(pos, dtype=torch.int32), ttnn.int32, ttnn.ROW_MAJOR_LAYOUT))]

    def tok_host(self, anchor):
        ids = torch.full((1, 32), self.V, dtype=torch.int32)
        ids[0, 0] = anchor
        return [(self.TOK, self._h(ids, ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT))]

    def write_commit_inputs(self, p0, n):
        self.put(self.commit_host(p0, n))

    def write_inputs(self, anchor, p0):
        self.put(self.pos_host(p0) + self.tok_host(anchor))

    # ---------------------------------------------------------------------------------------------- device
    def commit(self, feats):
        """Context K / V of rows 0..n-1 of feats (positions from write_commit_inputs) into every layer's cache."""
        NKV, HD = self.NKV, self.HD
        for i, d in enumerate(self.layers):
            cx = self.mix(feats, i, d["ln_ctx"])
            y = d["ctx"](cx, out_mem=L1)  # [1,1,32,2 NKV HD]
            k = ttnn.rms_norm(self.heads(y, 0, NKV, 32), weight=d["kn_ctx"], epsilon=self.eps, memory_config=L1)
            k = self.rope(k, self.CCOS, self.CSIN)  # [1, 32, NKV, HD]
            v = self.heads(y, NKV * HD, NKV, 32)
            k = ttnn.permute(k, (0, 2, 1, 3), memory_config=L1)  # head-major [1, NKV, 32, HD]
            v = ttnn.permute(v, (0, 2, 1, 3), memory_config=L1)
            self.kvw(k, v, d["kc"], d["vc"], self.CPOS)
        # the Markov head's f_rnn term from the last committed row (row 0 of FR)
        last = self.mm(self.CSEL, feats)
        fr = self.Lf(self.mix(last, self.L, self.mk_ln), out_mem=L1)
        ttnn.copy(ttnn.add(fr, self.rb, memory_config=L1), self.FR)

    def hidden(self):
        """Block hidden states after the final norm: [1,1,32,H] (rows 0..7)."""
        e = self.eng
        B, NH, NKV, HD = self.B, self.NH, self.NKV, self.HD
        x = ttnn.reshape(ttnn.embedding(self.TOK, e.EMB, layout=ttnn.TILE_LAYOUT, memory_config=L1),
                         (1, 1, 32, self.H))
        res = ttnn.add(x, self.mask_rows, memory_config=L1)
        for i, d in enumerate(self.layers):
            h = ttnn.rms_norm(res, weight=d["ln_in"], epsilon=self.eps, memory_config=L1)
            y = d["qkv"](h, out_mem=L1)  # [1,1,32,(NH + 2 NKV) HD]
            q = ttnn.rms_norm(self.heads(y, 0, NH, B), weight=d["qn"], epsilon=self.eps, memory_config=L1)
            k = ttnn.rms_norm(self.heads(y, NH * HD, NKV, B), weight=d["kn"], epsilon=self.eps, memory_config=L1)
            v = self.heads(y, (NH + NKV) * HD, NKV, B)
            q = self.rope(q, self.COS, self.SIN)  # [1, B, NH, HD]
            k = self.rope(k, self.COS, self.SIN)
            kh = ttnn.permute(k, (0, 2, 1, 3), memory_config=L1)  # [1, NKV, B, HD]
            vh = ttnn.permute(v, (0, 2, 1, 3), memory_config=L1)
            self.kvw(kh, vh, d["kc"], d["vc"], self.KPOS)
            # one user, NH * B query heads ordered (head, row): head h's rows use KV head h // (NH / NKV)
            qh = ttnn.reshape(ttnn.permute(q, (0, 2, 1, 3), memory_config=L1), (1, 1, NH * B, HD))
            qh = ttnn.to_memory_config(qh, DRAM)  # SDPA decode: interleaved Q in DRAM
            o = ttnn.transformer.scaled_dot_product_attention_decode(
                qh, d["kc"], d["vc"], is_causal=True, cur_pos_tensor=self.CUR,
                sliding_window_size=(self.window + B) if i in self.local else None, scale=HD ** -0.5,
                program_config=self.sdpa_cfg, compute_kernel_config=self.ck_hi, memory_config=L1)  # [1,1,NH B,HD]
            o = ttnn.permute(ttnn.reshape(o, (1, NH, B, HD), memory_config=L1), (0, 2, 1, 3), memory_config=L1)
            o = ttnn.reshape(o, (1, 1, B, NH * HD), memory_config=L1)
            o = ttnn.pad(o, [(0, 0), (0, 0), (0, 32 - B), (0, 0)], 0.0)
            res = ttnn.add(res, d["o"](o, out_mem=L1), memory_config=L1)
            h = ttnn.rms_norm(res, weight=d["ln_post"], epsilon=self.eps, memory_config=L1)
            gu = d["gu"](h, out_mem=L1)
            I = d["I"]
            g = ttnn.slice(gu, (0, 0, 0, 0), (1, 1, 32, I), memory_config=L1)
            u = ttnn.slice(gu, (0, 0, 0, I), (1, 1, 32, 2 * I), memory_config=L1)
            a = ttnn.multiply(g, u, input_tensor_a_activations=[UWP(U.SILU)], memory_config=L1)
            res = ttnn.add(res, d["dn"](a, out_mem=L1), memory_config=L1)
        return ttnn.rms_norm(res, weight=self.ln_final, epsilon=self.eps, memory_config=L1)

    def forward(self, k, out_tok=None):
        """k <= 7 greedy drafts for positions p0 + 1 .. p0 + k: a list of k uint32 [1,1,1,1] device tensors.
        out_tok (uint32 [1, 32], the target's verify input): set to [anchor, drafts, V...] on the device."""
        r = self.r
        hid = self.hidden()
        hx = ttnn.to_memory_config(hid, self.head[0].xmem)
        # chunk outputs are padded past cw columns; + fold_b once for every row
        base = ttnn.concat([ttnn.slice(lin(hx, out_mem=None), (0, 0, 0, 0), (1, 1, 32, self.cw), memory_config=DRAM)
                            for lin in self.head], dim=-1, memory_config=DRAM)  # [1,1,32,nch cw]: row i + 1 = depth i
        base = ttnn.add(base, self.fold_b, memory_config=DRAM)
        ctxh = ttnn.add(self.Lh(hid, out_mem=L1), ttnn.slice(self.FR, (0, 0, 0, 0), (1, 1, 1, 3 * r),
                                                             memory_config=L1), memory_config=L1)
        w1 = ttnn.reshape(ttnn.embedding(self.TOK, self.W1, layout=ttnn.TILE_LAYOUT, memory_config=L1),
                          (1, 1, 32, r))  # row 0 = markov_w1[anchor]
        w1 = ttnn.slice(w1, (0, 0, 0, 0), (1, 1, 1, r), memory_config=L1)
        state = None
        outs = []
        for i in range(k):
            ci = ttnn.slice(ctxh, (0, 0, i + 1, 0), (1, 1, i + 2, 3 * r), memory_config=L1)
            if state is None:  # state 0
                raw = ttnn.add(ci, self.mm(w1, ttnn.slice(self.Wsp, (0, 0, r, 0), (1, 1, 2 * r, 3 * r))),
                               memory_config=L1)
            else:
                raw = ttnn.add(ci, self.mm(ttnn.concat([state, w1], dim=-1, memory_config=L1), self.Wsp),
                               memory_config=L1)
            gate = ttnn.slice(raw, (0, 0, 0, 0), (1, 1, 1, r), memory_config=L1)
            cand = ttnn.tanh(ttnn.slice(raw, (0, 0, 0, r), (1, 1, 1, 2 * r), memory_config=L1), memory_config=L1)
            o = ttnn.tanh(ttnn.slice(raw, (0, 0, 0, 2 * r), (1, 1, 1, 3 * r), memory_config=L1), memory_config=L1)
            g = ttnn.sigmoid(gate, memory_config=L1)
            if self.dbg is not None:
                self.dbg.append(dict(raw=raw, w1=w1, state_in=state))
            if state is None:
                state = ttnn.subtract(cand, ttnn.multiply(g, cand, memory_config=L1), memory_config=L1)
            else:  # g state + (1 - g) cand = cand + g (state - cand)
                state = ttnn.add(cand, ttnn.multiply(g, ttnn.subtract(state, cand, memory_config=L1),
                                                     memory_config=L1), memory_config=L1)
            fx = ttnn.to_memory_config(ttnn.pad(o, [(0, 0), (0, 0), (0, 31), (0, 0)], 0.0), self.fold[0].xmem)
            fold = ttnn.concat([ttnn.slice(lin(fx, out_mem=L1), (0, 0, 0, 0), (1, 1, 1, self.cw), memory_config=DRAM)
                                for lin in self.fold], dim=-1, memory_config=DRAM)
            # vocabulary-wide rows live in DRAM (a row slice goes through row major: 400 KB pages)
            lg = ttnn.add(ttnn.slice(base, (0, 0, i + 1, 0), (1, 1, i + 2, self.nch * self.cw), memory_config=DRAM),
                          fold, memory_config=DRAM)
            # row major (one 400 KB page: DRAM) for argmax -> uint32 [1,1,1,1]
            idx = ttnn.argmax(ttnn.to_layout(lg, ttnn.ROW_MAJOR_LAYOUT, memory_config=DRAM), dim=-1, keepdim=True)
            if self.dbg is not None:
                self.dbg[-1].update(lg=lg, fold=fold)
            outs.append(idx)
            if i + 1 < k:
                w1 = ttnn.reshape(ttnn.embedding(ttnn.reshape(idx, (1, 1)), self.W1, layout=ttnn.TILE_LAYOUT,
                                                 memory_config=L1), (1, 1, 1, r))
        if out_tok is not None:  # [anchor, d_1..d_k, the padding of TOK]
            parts = [ttnn.slice(self.TOK, (0, 0), (1, 1))] + [ttnn.reshape(x, (1, 1)) for x in outs] \
                + [ttnn.slice(self.TOK, (0, k + 1), (1, 32))]
            ttnn.copy(ttnn.concat(parts, dim=1), out_tok)
        return outs

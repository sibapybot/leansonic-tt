"""Greedy speculative decoding for the Inkling engine: the device draft (draft.py), the verify steps
(Engine.verify), the suffix drafter and the per-cycle choice (spec_policy.py), the conv-history slots.

    spec = SpecDecoder(eng)          # before eng.capture(); then eng.capture() captures the draft's traces too
    toks = spec.generate(last, n, eos)   # yields tokens equal to greedy decoding from the state after `last`

Every processed position is committed to the draft's context: prefill chunks (Engine.prefill calls
commit_prefill), single decode steps (commit_step), and the kept rows of verify steps. A cycle: the source (suffix
proposal, or DSpark at depth k) chosen by DraftPolicy; inputs written once (the previous cycle's commit, the
draft's positions, the verify positions, the history slots); commit + draft + verify traces back to back (the
draft writes [anchor, drafts] into the verify input on the device); the next cycle's inputs prepared for every
kept count while the device runs; one read. The kept rows' histories are in a bank slot; sync_hist copies it
back when the generation ends.
"""
import torch
import ttnn

from .draft import Draft
from .spec_policy import DraftPolicy, SuffixDrafter


def greedy(v, i):
    """argmax of a (values, ids) top-k; among equal maxima the lowest id (as InklingGenerator)."""
    return int(i[v == v[0]].min())


class SpecDecoder:
    def __init__(self, eng, K=3):
        self.eng, self.K = eng, K
        self.dr = dr = Draft(eng)
        eng.set_feature_apps(dr.visits)
        eng.init_verify(tuple(range(2, K + 2)))
        eng.spec = self
        # compile the draft's programs before any trace exists (Engine.capture runs capture_draft at its end)
        dr.write_commit_inputs(0, 1)
        dr.commit(eng.FEATS)
        dr.write_inputs(0, 1)
        for k in range(1, K + 1):
            dr.forward(k, out_tok=eng.TOK)
        ttnn.synchronize_device(eng.dev)
        self.tr = {}
        self.FR_snap = ttnn.clone(dr.FR)
        self.suffix = SuffixDrafter()
        self.policy = DraftPolicy(K=K)

    # ------------------------------------------------------------------------------------------ traces / context
    def capture_draft(self):
        dev, dr, eng = self.eng.dev, self.dr, self.eng
        progs = [("commit", lambda: dr.commit(eng.FEATS))] + [
            (k, lambda k=k: dr.forward(k, out_tok=eng.TOK)) for k in range(1, self.K + 1)]
        for name, fn in progs:
            tid = ttnn.begin_trace_capture(dev, cq_id=0)
            out = fn()
            ttnn.end_trace_capture(dev, tid, cq_id=0)
            self.tr[name] = (tid, out)
        ttnn.synchronize_device(dev)

    def run(self, name):
        ttnn.execute_trace(self.eng.dev, self.tr[name][0], cq_id=0, blocking=False)

    def commit_step(self, p):
        """After a decode step at position p (its features are in FEATS row 0)."""
        self.dr.put(self.dr.commit_host(p, 1))
        self.run("commit")

    def commit_prefill(self, p0, n):
        """After a prefill step of n rows from p0 (features in Engine.PFH): 32 rows per commit."""
        e = self.eng
        for r in range(0, n, 32):
            m = min(32, n - r)
            rows = [ttnn.slice(f, (0, 0, r, 0), (1, 1, r + 32, f.shape[-1])) for f in e.PFH]
            ttnn.copy(ttnn.concat(rows, dim=-1), e.FEATS)
            self.dr.put(self.dr.commit_host(p0 + r, m))
            self.run("commit")

    def snapshot_save(self):
        ttnn.copy(self.dr.FR, self.FR_snap)

    def snapshot_load(self):
        ttnn.copy(self.FR_snap, self.dr.FR)

    def set_history(self, tokens):
        """The tokens of the device state (prompt + replies) for the suffix drafter."""
        self.suffix = SuffixDrafter()
        self.suffix.extend(tokens)

    # ------------------------------------------------------------------------------------------ generation
    def generate(self, last, max_new, eos=(), stats=None):
        """Yields up to max_new tokens (stops after an eos token), equal to greedy decoding from the engine state
        whose next-token logits are `last` (at position eng.pos). Afterwards the yielded tokens except a final eos are
        processed (eng.pos, histories, the draft's context) and self.last = the logits after them, except that a
        last token the cycle had not verified yet is left in self.unprocessed (the caller runs one decode step for
        it, as plain decoding processes every yielded token)."""
        e, dr, K = self.eng, self.dr, self.K
        eos = set(eos)
        stats = {} if stats is None else stats
        anchor, p = greedy(*last), e.pos
        rslot, bank, n_out = 0, 0, 0
        nxt = dict(commit=[], dpos=dr.pos_host(p), vpos={T: e.verify_pos_host(p, T) for T in range(2, K + 2)})
        commit = False
        self.last, self.unprocessed = last, None
        try:
            while n_out < max_new:
                yield anchor
                n_out += 1
                if anchor in eos:  # not processed (as plain decoding stops)
                    return
                if n_out >= max_new:
                    self.unprocessed = anchor
                    return
                prop, n_ = self.suffix.propose(anchor, K)
                src, k = self.policy.choose(len(prop), n_)
                T = k + 1
                wbase = 1 + 4 * bank
                ins = nxt["commit"] + nxt["vpos"][T] + e.slots_host(rslot, wbase)
                if src.startswith("suffix"):
                    drafts = prop[:k]
                    ids = torch.full((1, 32), e.cfg.vocab_unpadded, dtype=torch.int32)
                    ids[0, :T] = torch.tensor([anchor] + drafts, dtype=torch.int32)
                    ins += [(e.TOK, ttnn.from_torch(ids, dtype=ttnn.uint32))]
                else:
                    ins += nxt["dpos"] + dr.tok_host(anchor)
                dr.put(ins)
                if commit:
                    self.run("commit")
                if src == "dspark":
                    self.run(k)
                ttnn.execute_trace(e.dev, e.vtraces[T][0], cq_id=0, blocking=False)
                cand = [dict(commit=dr.commit_host(p, kp + 1), dpos=dr.pos_host(p + kp + 1),
                             vpos={t2: e.verify_pos_host(p + kp + 1, t2) for t2 in range(2, K + 2)})
                        for kp in range(T)]
                if src == "dspark":
                    drafts = ttnn.to_torch(e.TOK).flatten()[1:T].tolist()
                rows = e.read_topk(e.vtraces[T][1], T)
                kept = 0
                while kept < k and greedy(*rows[kept]) == drafts[kept]:
                    kept += 1
                self.policy.update(src, k, kept)
                stats["cycles"] = stats.get("cycles", 0) + 1
                stats[src] = stats.get(src, 0) + 1
                # processed: anchor (row 0) .. drafts[kept - 1]; yield the kept drafts
                done = 0  # tokens of this cycle whose state is final: rows 0..done
                stop = False
                for j in range(kept):
                    if n_out >= max_new:
                        stop = True
                        break
                    t = drafts[j]
                    yield t
                    n_out += 1
                    if t in eos:  # eos itself not processed: the state is after row j
                        stop = True
                        break
                    done = j + 1
                    if n_out >= max_new:
                        stop = True
                        break
                self.suffix.extend([anchor] + drafts[:done])
                self.last = rows[done]
                rslot = wbase + done
                e.pos = p + done + 1
                if stop:
                    nxt = dict(commit=dr.commit_host(p, done + 1))
                    return
                anchor = greedy(*rows[kept])
                p += kept + 1
                bank = 1 - bank
                nxt, commit = cand[kept], True
        finally:
            if nxt.get("commit"):  # the last cycle's kept rows into the draft's context
                dr.put(nxt["commit"])
                self.run("commit")
            e.sync_hist(rslot)

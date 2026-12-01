"""Host side of speculative decoding: a zero-weight suffix (n-gram) drafter and the per-cycle draft choice.

SuffixDrafter (LeanSonic #300's idea, written here from scratch): n-gram indices over the prompt and the generated
tokens; the latest earlier occurrence of the current suffix proposes the tokens that followed it. An n-gram is
indexed only once the token after it exists, so the current suffix never matches itself.

DraftPolicy: each cycle, the source (suffix, or the DSpark draft at depth 1..K) with the most expected tokens per
millisecond; expected tokens = 1 + sum_j prod_{i<=j} p_i with p_i the running (EMA) acceptance of depth i of that
source, costs from measured step times. With greedy verification any draft keeps the output equal to plain greedy
decoding, so the policy only changes the speed.
"""


class SuffixDrafter:
    def __init__(self, ns=(8, 5, 3, 2), max_len=3):
        self.ns, self.max_len = ns, max_len
        self.h = []
        self.idx = {n: {} for n in ns}

    def extend(self, toks):
        for t in toks:
            self.h.append(t)
            j = len(self.h) - 1  # H[j] exists now: index the n-grams ending at j - 1 -> continuation j
            for n in self.ns:
                if j - n >= 0:
                    self.idx[n][tuple(self.h[j - n:j])] = j

    def propose(self, anchor, k):
        """Tokens after [history, anchor] (the anchor is not in the history yet): (tokens, n) or ([], 0)."""
        h = self.h + [anchor]
        for n in self.ns:
            if len(h) < n:
                continue
            j = self.idx[n].get(tuple(h[-n:]))
            if j is not None:
                # continuation: h[j..]; the anchor sits at len(h) - 1, the history ends before it
                return h[j:j + min(k, self.max_len)], n
        return [], 0


class DraftPolicy:
    def __init__(self, K=3, verify_ms=None, draft_ms=None, fixed_ms=1.3, alpha=0.1):
        self.K = K
        self.verify_ms = verify_ms or {2: 34.7, 3: 41.0, 4: 46.2}
        self.draft_ms = draft_ms or {1: 3.65, 2: 4.43, 3: 5.22}
        self.fixed_ms, self.alpha = fixed_ms, alpha
        # conditional acceptance per depth; suffix matches in two tiers (n >= 4: long, else short)
        self.p = {"dspark": [0.59, 0.56, 0.45], "suffix": [0.5, 0.6, 0.65], "suffix_s": [0.3, 0.5, 0.6]}
        self.stats = {"dspark": 0, "suffix": 0, "suffix_s": 0}

    def expected(self, src, k):
        e, run = 1.0, 1.0
        for i in range(k):
            run *= self.p[src][i]
            e += run
        return e

    def choose(self, suffix_len, n=8):
        """-> (source, k): the best tokens per ms (n: the suffix match length; short matches have their own
        acceptance)."""
        best = None
        for k in range(1, self.K + 1):
            c = (k, "dspark", self.expected("dspark", k) / (self.draft_ms[k] + self.verify_ms[k + 1] + self.fixed_ms))
            if best is None or c[2] > best[2]:
                best = c
        if suffix_len:
            src = "suffix" if n >= 4 else "suffix_s"
            for k in range(1, suffix_len + 1):
                c = (k, src, self.expected(src, k) / (self.verify_ms[k + 1] + self.fixed_ms))
                if c[2] > best[2]:
                    best = c
        return best[1], best[0]

    def update(self, src, k, kept):
        """k drafts of src were verified, the first `kept` accepted."""
        self.stats[src] += 1
        for i in range(min(kept + 1, k)):  # depths reached: 0..kept (kept < k: depth kept was rejected)
            hit = 1.0 if i < kept else 0.0
            self.p[src][i] += self.alpha * (hit - self.p[src][i])

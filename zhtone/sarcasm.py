"""Small domain-specific linear readouts of the same frozen Chinese encoder."""

from collections import Counter
from itertools import chain
from zlib import crc32

import numpy as np
from scipy import sparse
from scipy.special import expit

from .data import norm

WIDTH = 16384
READOUTS = ("social", "dialogue")
DOMAINS = (*READOUTS, "weibo-irony", "standalone")


def lexical(replies, contexts):
    """Signed hashing keeps the vocabulary fixed. Use both ends of long online comments."""
    index, values, offsets = [], [], [0]
    for text, previous in zip(replies, contexts):
        counts = Counter()
        for src, s in ((b"r", text), (b"p", previous)):
            s = norm(s)
            chunks = [s] if len(s) <= 256 else [s[:128], s[-128:]]
            for chunk in chunks:
                t = "^" + chunk + "$"
                for tok in chain.from_iterable(
                    (t[i : i + n] for i in range(len(t) - n + 1)) for n in (1, 2, 3)
                ):
                    h = crc32(src + tok.encode())
                    counts[h % WIDTH] += 1 if h & 0x80000000 else -1
        k = list(counts)
        v = np.array([counts[x] for x in k])
        v = np.sign(v) * np.log1p(abs(v))
        index.extend(k)
        values.extend(v / max(np.linalg.norm(v), 1e-8))
        offsets.append(len(index))
    return sparse.csr_matrix(
        (values, index, offsets), shape=(len(offsets) - 1, WIDTH), dtype=np.float64
    )


class Readout:
    def __init__(self, folder, meta):
        self.meta = meta
        with np.load(folder / "sarcasm.npz", allow_pickle=False) as f:
            self.weights = {
                d: (f[d + "_dense"], f[d + "_lex"], f[d + "_bias"]) for d in READOUTS
            }

    def probabilities(self, domain, features, replies, contexts):
        if domain not in (*READOUTS, "weibo-irony"):
            raise ValueError("Unknown sarcasm domain")
        wd, wl, b = self.weights["social" if domain == "weibo-irony" else domain]
        s = (
            np.einsum("ij,j->i", features, wd)
            + lexical(replies, contexts) @ wl
            + float(b.item())
        )
        slope, intercept = self.meta[domain]["platt"]
        return expit(s * slope + intercept)


def context_features(net, tok, previous, earlier, device, maxlen, width):
    """Read the preceding utterance in its original role, with up to two older utterances."""
    from .model import batch, encode
    from .train import buckets

    if len(previous) != len(earlier):
        raise ValueError("History batch size mismatch")
    output = np.zeros((len(previous), width), dtype=np.float32)
    ix = [i for i, p in enumerate(previous) if p.strip()]
    if not ix:
        return output
    pairs = encode(
        tok,
        [previous[i] for i in ix],
        [" ".join(reversed(earlier[i][-2:])) for i in ix],
        maxlen,
    )
    for group in buckets(pairs, np.arange(len(ix)), 96):
        _, features = net(
            *batch([pairs[j] for j in group], device), return_features=True
        )
        output[[ix[j] for j in group]] = features.cpu().float().numpy()
    return output

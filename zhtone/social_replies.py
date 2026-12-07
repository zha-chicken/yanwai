"""Small contextual sarcasm classifier. All other outputs retain the v0.2 path."""

from collections import Counter
from zlib import crc32

import numpy as np
from scipy import sparse
from scipy.special import expit, logit

from .data import norm

WIDTH = 8192


def features(replies, contexts):
    rows, cols, vals = [], [], []
    struct = []
    for i, (reply, parent) in enumerate(zip(replies, contexts)):
        r, p = norm(reply), norm(parent)

        def ends(s):
            return [s] if len(s) <= 256 else [s[:128], s[-128:]]

        def grams(s, n):
            return {v[k : k + n] for v in ends(s) for k in range(len(v) - n + 1)}

        # Only the reply contributes n-grams. Topic identity is never a feature.
        bag = Counter(crc32(x.encode()) % WIDTH for n in (1, 2, 3) for x in grams(r, n))
        den = np.sqrt(sum(v * v for v in bag.values())) or 1.0
        for k, v in bag.items():
            rows.append(i)
            cols.append(k)
            vals.append(v / den)
        overlap = []
        for n in (1, 2):
            a, b = grams(r, n), grams(p, n)
            overlap.extend((len(a & b) / max(1, len(a)), len(a & b) / max(1, len(b))))
        struct.append(
            [
                np.log1p(len(r)),
                np.log1p(len(p)),
                *overlap,
                *[
                    min(r.count(t), 4)
                    for t in (
                        "?",
                        "!",
                        "。",
                        "…",
                        "哈哈",
                        "呵呵",
                        "“",
                        "😂",
                        "[",
                        "你",
                        "我",
                    )
                ],
            ]
        )
    return np.asarray(struct), sparse.csr_matrix(
        (vals, (rows, cols)), shape=(len(replies), WIDTH)
    )


def preserve_context(C):
    # v0.2 already learned these matched praise/agreement context contrasts.
    return np.any(C[:, 13:17] != 0, axis=1)


class SocialReplies:
    def __init__(self, folder, meta):
        with np.load(folder / "social_replies.npz", allow_pickle=False) as a:
            self.dense, self.lex, self.bias = (
                a["dense"],
                a["lex"],
                float(a["bias"].item()),
            )
        self.meta = meta

    def probabilities(self, F, replies, parents, inherited, C):
        d, x = features(replies, parents)
        z = np.dot(np.column_stack((F, d)), self.dense) + x @ self.lex + self.bias
        a, b = self.meta["platt"]
        p = expit(
            a
            * (self.meta["base_weight"] * logit(np.clip(inherited, 1e-8, 1 - 1e-8)) + z)
            + b
        )
        return np.where(preserve_context(C), inherited, p)

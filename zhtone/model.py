import json
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file
from torch import nn
from transformers import BertConfig, BertModel, BertTokenizerFast

from .data import LABELS

MAX_LEN = 80
_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODEL = str(
    _ROOT.parent
    if (_ROOT.parent / "release.json").is_file() and _ROOT.name == "runtime"
    else _ROOT / "artifacts" / "v0.4"
)


def tokenizer(folder):
    return BertTokenizerFast(
        vocab_file=str(Path(folder) / "vocab.txt"), do_lower_case=True
    )


def encode(tok, replies, previous, max_len=MAX_LEN):
    # Keep the reply first and give it priority when the budget runs out.
    if len(replies) != len(previous) or max_len < 4:
        raise ValueError("Invalid pair batch")
    if any(not isinstance(t, str) or not t.strip() for t in replies):
        raise ValueError("A nonempty reply is required")
    if any(not isinstance(t, str) for t in previous):
        raise ValueError("Context must be text")

    def pieces(texts):
        return tok(
            list(texts),
            add_special_tokens=False,
            truncation=True,
            max_length=max_len - 3,
            verbose=False,
        )["input_ids"]

    output = []
    for r, p in zip(pieces(replies), pieces(previous)):
        p = p[: max_len - 3 - len(r)]
        ids = [tok.cls_token_id] + r + [tok.sep_token_id] + p + [tok.sep_token_id]
        output.append((ids, [0] * (len(r) + 2) + [1] * (len(p) + 1)))
    return output


def batch(pairs, device):
    w = max(len(x[0]) for x in pairs)
    ids = np.zeros((len(pairs), w), np.int64)
    types = np.zeros_like(ids)
    mask = np.zeros_like(ids)
    for i, (a, b) in enumerate(pairs):
        ids[i, : len(a)] = a
        types[i, : len(a)] = b
        mask[i, : len(a)] = 1
    return tuple(torch.from_numpy(x).to(device) for x in (ids, types, mask))


class JointModel(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.bert = BertModel(config, add_pooling_layer=False)
        h = config.hidden_size
        self.combine = nn.Sequential(
            nn.Linear(5 * h, 128), nn.LayerNorm(128), nn.GELU(), nn.Dropout(0.15)
        )
        self.head = nn.Linear(128, len(LABELS) + 2)

    def forward(self, ids, types, mask, return_features=False):
        h = self.bert(
            input_ids=ids, token_type_ids=types, attention_mask=mask
        ).last_hidden_state
        # Both input segments can attend to each other. Exclude CLS and SEP from pooling.
        words = mask.bool() & (ids != 101) & (ids != 102)

        def mean(active):
            m = active.unsqueeze(-1).to(h.dtype)
            return (h * m).sum(1) / m.sum(1).clamp(min=1)

        r, p = mean(words & (types == 0)), mean(words & (types == 1))
        mid = self.combine(torch.cat([h[:, 0], r, p, r * p, (r - p).abs()], dim=-1))
        logits = self.head(mid)
        if return_features:
            return logits, torch.cat([h[:, 0], r, p, mid, logits], dim=-1)
        return logits


def calibrated(logits, cal):
    from scipy.special import expit, softmax

    v = np.asarray(logits, dtype=np.float64)
    return (
        softmax(v[:, :7] / cal["temperature"], axis=1),
        expit(v[:, 7] * cal["sarcasm"][0] + cal["sarcasm"][1]),
        expit(v[:, 8] * cal["hostility"][0] + cal["hostility"][1]),
    )


def export_config(source, destination):
    raw = json.loads(Path(source).read_text(encoding="utf-8"))
    # Prevent loading the custom three-head checkpoint as a vanilla HF classifier.
    raw.update(
        model_type="zhtone_joint_bert",
        architectures=["JointModel"],
        problem_type=None,
        id2label={str(i): label for i, label in enumerate(LABELS)},
        label2id={label: i for i, label in enumerate(LABELS)},
        outputs=["emotions", "sarcasm_probability", "implied_hostility_probability"],
    )
    Path(destination).write_text(json.dumps(raw, indent=2) + "\n", encoding="utf-8")


class Predictor:
    def __init__(self, folder=DEFAULT_MODEL, device="cpu"):
        folder = Path(folder)
        self.device = torch.device(device)
        config_data = json.loads((folder / "config.json").read_text(encoding="utf-8"))
        config_data["model_type"] = "bert"
        config = BertConfig.from_dict(config_data)
        self.net = JointModel(config)
        self.net.load_state_dict(
            load_file(str(folder / "model.safetensors")), strict=True
        )
        self.net.to(self.device).eval()
        self.tok = tokenizer(folder)
        self.meta = json.loads((folder / "metadata.json").read_text(encoding="utf-8"))
        if self.meta.get("labels") != list(LABELS):
            raise ValueError("Incompatible checkpoint labels")

        from .sarcasm import Readout

        self.readout = (
            Readout(folder, self.meta["sarcasm_domains"])
            if self.meta["format_version"] in (2, 3, 4, 5, 6, 7)
            else None
        )

        from .phrases import Standalone

        self.standalone = (
            Standalone(folder, self.meta["standalone"])
            if self.meta["format_version"] in (3, 4, 5, 6, 7)
            else None
        )

        self.modern = self.meta["format_version"] in (4, 5, 6, 7)
        self.stance = None
        if self.meta["format_version"] == 7:
            from .stance import Stance

            self.stance = Stance(folder, self.meta["stance"])
        self.pragmatics = None
        if self.meta["format_version"] in (6, 7):
            from .pragmatics import Pragmatics

            self.pragmatics = Pragmatics(folder)
        self.social_replies = None
        if self.meta["format_version"] == 5:
            from .social_replies import SocialReplies

            self.social_replies = SocialReplies(folder, self.meta["social_replies"])
        self.revision = None
        if self.modern:
            from .revision import Revision

            self.revision = Revision(folder, self.meta["revision"])

    def domain_for(self, domain, previous):
        if domain is not None:
            return domain
        if (
            self.standalone is not None
            and isinstance(previous, str)
            and not previous.strip()
        ):
            return self.meta["auto_without_context"]
        return self.meta.get("default_domain")

    def hostility_profile(self, profile, domain):
        if (profile or self.meta.get("default_profiles", {}).get(domain)) == "cautious":
            return "balanced"
        if profile is None and domain in self.meta.get(
            "default_hostility_profiles", {}
        ):
            return self.meta["default_hostility_profiles"][domain]
        return profile or ("balanced" if domain == "standalone" else "sensitive")

    def thresholds(self, profile, domain=None):
        from .sarcasm import DOMAINS

        if profile == "cautious":
            d = domain or self.meta.get("default_domain")
            if d != "social" or "cautious" not in self.meta.get(
                "sarcasm_domains", {}
            ).get("social", {}).get("thresholds", {}):
                raise ValueError(
                    "The cautious profile requires v0.2 social topic–reply scoring"
                )
        elif profile not in (None, "balanced", "sensitive"):
            raise ValueError("Unknown threshold profile")
        if domain is not None and domain not in DOMAINS:
            raise ValueError("Unknown sarcasm domain")
        if domain is not None and self.readout is None:
            raise ValueError("Domain selection requires a v2 model")
        if domain == "standalone":
            if self.standalone is None:
                raise ValueError("Standalone sarcasm requires a v3 model")
            return {
                k: self.meta["standalone"][k]["thresholds"][profile or "balanced"]
                for k in ("sarcasm", "hostility")
            }
        limits = self.meta["thresholds"][
            self.hostility_profile(profile, domain or self.meta.get("default_domain"))
        ].copy()
        if self.readout is not None:
            d = domain or self.meta["default_domain"]
            limits["sarcasm"] = self.meta["sarcasm_domains"][d]["thresholds"][
                profile or self.meta["default_profiles"][d]
            ]
        return limits

    @torch.inference_mode()
    def probabilities(
        self, replies, contexts, domain=None, earlier=None, *, components=False
    ):
        """Score a batch in one domain. Both CLI inference and evaluation use this path."""
        from .train import buckets

        if len(replies) != len(contexts) or any(
            not isinstance(t, str) for t in contexts
        ):
            raise ValueError("Provide one text context per reply")
        if earlier is not None and len(earlier) != len(replies):
            raise ValueError("History batch size mismatch")
        if domain is None and self.standalone is not None and len(replies):
            routes = [self.domain_for(None, p) for p in contexts]
            if len(set(routes)) == 1:
                domain = routes[0]
            else:
                e, s, h = (
                    np.empty((len(replies), 7)),
                    np.empty(len(replies)),
                    np.empty(len(replies)),
                )
                if components:
                    raise ValueError("Feature export needs a single domain")
                for route in dict.fromkeys(routes):
                    ix = [i for i, d in enumerate(routes) if d == route]
                    e[ix], s[ix], h[ix] = self.probabilities(
                        [replies[i] for i in ix],
                        [contexts[i] for i in ix],
                        route,
                        [earlier[i] for i in ix] if earlier is not None else None,
                    )
                return e, s, h
        self.thresholds("sensitive", domain)
        if earlier is None:
            earlier = [()] * len(replies)
        if len(earlier) != len(replies) or any(
            not isinstance(turns, (list, tuple))
            or any(not isinstance(t, str) or not t.strip() for t in turns)
            for turns in earlier
        ):
            raise ValueError("Earlier turns must be sequences of nonempty strings")
        if any(earlier) and (
            self.readout is None
            or (domain or self.meta["default_domain"]) != "dialogue"
        ):
            raise ValueError("Earlier turns require the dialogue domain on v2")
        if any(
            turns and (not isinstance(p, str) or not p.strip())
            for turns, p in zip(earlier, contexts)
        ):
            raise ValueError("Supply the preceding line when using earlier turns")
        if domain == "standalone" and any(p.strip() for p in contexts):
            raise ValueError("Standalone mode expects a reply without a previous turn")
        if domain == "weibo-irony" and any(contexts):
            raise ValueError("The Weibo irony calibration expects a standalone post")
        if self.modern:
            from .revision import clean, pack

            if any(not isinstance(r, str) or not r.strip() for r in replies):
                raise ValueError("A nonempty reply is required")
            cleaned = [clean(r) for r in replies]
            replies = [v[0] for v in cleaned]
            marks = [v[1] for v in cleaned]
            contexts = [clean(t)[0] for t in contexts]
            earlier = [tuple(clean(t)[0] for t in ts[-2:]) for ts in earlier]
            pairs = pack(self.tok, replies, contexts, earlier, self.meta["max_length"])
        else:
            marks = [()] * len(replies)
            pairs = encode(self.tok, replies, contexts, self.meta["max_length"])
        if components:
            Fout = np.empty(
                (len(pairs), self.net.bert.config.hidden_size * 3 + 128 + 9), np.float32
            )
        if not pairs:
            raise ValueError("Empty batch")
        e, s, h = np.empty((len(pairs), 7)), np.empty(len(pairs)), np.empty(len(pairs))
        for idx in buckets(pairs, np.arange(len(pairs)), 96):
            inputs = batch([pairs[i] for i in idx], self.device)
            if self.readout is None:
                v = self.net(*inputs)
            else:
                v, features = self.net(*inputs, return_features=True)
            e[idx], s[idx], h[idx] = calibrated(
                v.cpu().numpy(), self.meta["calibration"]
            )
            if self.readout is not None:
                d = domain or self.meta["default_domain"]
                features = features.cpu().numpy()
                original_features = features
                if components:
                    Fout[idx] = features
                if d == "standalone":
                    s[idx], h[idx] = self.standalone.probabilities(
                        features, [replies[i] for i in idx]
                    )
                elif d == "dialogue":
                    from .sarcasm import context_features

                    past = context_features(
                        self.net,
                        self.tok,
                        [contexts[i] for i in idx],
                        [earlier[i] for i in idx],
                        self.device,
                        self.meta["max_length"],
                        features.shape[1],
                    )
                    features = np.concatenate([features, past], axis=1)
                if d != "standalone":
                    s[idx] = self.readout.probabilities(
                        d,
                        features,
                        [replies[i] for i in idx],
                        [contexts[i] for i in idx],
                    )
                if self.revision is not None:
                    e[idx], s[idx], h[idx] = self.revision.apply(
                        original_features,
                        [replies[i] for i in idx],
                        [contexts[i] for i in idx],
                        [earlier[i] for i in idx],
                        [marks[i] for i in idx],
                        e[idx],
                        s[idx],
                        h[idx],
                        d,
                        self.social_replies,
                        self.pragmatics,
                    )
                if self.stance is not None:
                    e[idx], s[idx], h[idx] = self.stance.apply(
                        self,
                        [replies[i] for i in idx],
                        [contexts[i] for i in idx],
                        [marks[i] for i in idx],
                        e[idx],
                        s[idx],
                        h[idx],
                        d,
                    )
        if components:
            from .revision import indicators

            C = np.stack(
                [indicators(*vs) for vs in zip(replies, contexts, earlier, marks)]
            )
            return Fout, C, e, s, h, replies, contexts
        return e, s, h

    def predict(self, reply, previous=None, profile=None, domain=None, earlier=None):
        domain = self.domain_for(domain, "" if previous is None else previous)
        th = self.thresholds(profile, domain)
        e, s, h = self.probabilities(
            [reply],
            ["" if previous is None else previous],
            domain,
            [() if earlier is None else earlier],
        )
        from .phrases import wording

        note = wording(reply) if domain == "standalone" else None
        ambiguous = bool(note and note["reading"] == "ambiguous")
        return {
            **({"wording_reading": note} if note else {}),
            **(
                {
                    "sarcasm_decision": "needs_context"
                    if ambiguous
                    else "flagged"
                    if s[0] >= th["sarcasm"]
                    else "below_threshold"
                }
                if domain == "standalone"
                else {}
            ),
            **(
                {
                    "emotion_caveat": "The same wording supports different emotions. The leading emotion score is inconclusive here."
                }
                if ambiguous
                else {}
            ),
            "emotions": dict(zip(LABELS, map(float, e[0]))),
            (
                "irony_probability"
                if domain == "weibo-irony"
                else "sarcasm_probability"
            ): float(s[0]),
            "implied_hostility_probability": float(h[0]),
            "flags": {
                ("irony" if domain == "weibo-irony" else "sarcasm"): bool(
                    s[0] >= th["sarcasm"]
                ),
                "implied_hostility": bool(h[0] >= th["hostility"]),
            },
            "profile": profile or ("domain-default" if self.readout else "sensitive"),
            **(
                {
                    "domain": domain or self.meta["default_domain"],
                    "profiles": {
                        ("irony" if domain == "weibo-irony" else "sarcasm"): profile
                        or self.meta["default_profiles"][
                            domain or self.meta["default_domain"]
                        ],
                        "implied_hostility": self.hostility_profile(profile, domain),
                    },
                    **(
                        {
                            "context_warning": "Social sarcasm was calibrated on topic–reply pairs. Supply the topic for this score."
                        }
                        if (domain or self.meta["default_domain"]) == "social"
                        and not (previous or "").strip()
                        else {}
                    ),
                }
                if self.readout is not None
                else {}
            ),
        }

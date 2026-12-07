"""Label and split contracts. A -1 target means that the source did not label that task."""

import csv
import hashlib
import json
import unicodedata
from dataclasses import dataclass
from pathlib import Path

LABELS = ("neutral", "joy", "sadness", "anger", "fear", "disgust", "surprise")


def digest(s):
    return int.from_bytes(hashlib.sha256(s.encode()).digest()[:8], "big")


def norm(s):
    return "".join(unicodedata.normalize("NFKC", s).lower().split())


@dataclass(frozen=True)
class Row:
    previous: str
    reply: str
    emotion: int
    sarcasm: int
    hostility: int
    source: str
    group: str
    uid: str
    subtype: str = ""
    earlier: tuple = ()


def cmma(file):
    out, seen, last = [], set(), {}
    with open(file, encoding="gb18030", newline="") as f:
        for r in csv.DictReader(f):
            if not any(r.values()):
                continue
            group = r.get("ConversationID") or r.get("CoversationID")
            uid, reply = r["UtteranceID"], r["Utterance"].strip()
            if (
                not group
                or not reply
                or not uid.startswith(group + "_U_")
                or uid in seen
            ):
                raise ValueError(f"Invalid CMMA row {uid!r}")
            seen.add(uid)
            emotion = {"digust": "disgust"}.get(r["Emotion"], r["Emotion"])
            out.append(
                Row(
                    last[group][-1] if group in last else "",
                    reply,
                    LABELS.index(emotion),
                    {"none": 0, "sarcastic": 1}[r["Sarcasm"]],
                    -1,
                    "cmma",
                    group,
                    uid,
                    earlier=tuple(last.get(group, [])[:-1]),
                )
            )
            # Transcript order is authoritative. Two source IDs lack a numeric suffix.
            last[group] = (last.get(group, []) + [reply])[-3:]
    return out


def toxicn(file):
    rows = []
    for x in json.loads(Path(file).read_text(encoding="utf-8")):
        e = x["expression"]
        if e not in (0, 1, 2, 3) or (e and x["toxic"] != 1):
            raise ValueError("Unexpected ToxiCN taxonomy")
        # General offense was never annotated for explicitness. Do not mark it benign.
        if x["toxic_type"] == 1:
            continue
        reply = x["content"].strip()
        if not reply:
            continue
        uid = hashlib.sha256(norm(reply).encode()).hexdigest()
        rows.append(
            Row(
                "",
                reply,
                -1,
                -1,
                int(e == 2),
                "toxicn",
                uid,
                uid,
                ("benign", "explicit", "implicit", "reporting")[e],
            )
        )
    return rows


def split_data(root, include_test=False):
    root = Path(root)
    out = {k: [] for k in ("train", "select", "cal", "test")}
    out["train"] += cmma(root / "train.csv")
    for row in cmma(root / "dev.csv"):
        out["select" if digest(row.group) % 2 else "cal"].append(row)
    for row in toxicn(root / "tox-train.json"):
        b = digest(row.group) % 10
        out["cal" if b == 0 else "select" if b == 1 else "train"].append(row)
    if include_test:
        out["test"] = cmma(root / "test.csv") + toxicn(root / "tox-test.json")
    groups = set()
    for rows in out.values():
        keys = {(r.source, r.group) for r in rows}
        if keys & groups:
            raise ValueError("Conversation or ToxiCN post shared by splits")
        groups |= keys
    return out


def topic_data(file):
    rows = []
    for x in json.loads(Path(file).read_text(encoding="utf-8")):
        reply = x["text"].strip()
        prev = x["topic"].strip()
        key = hashlib.sha256((norm(prev) + "\n" + norm(reply)).encode()).hexdigest()
        if not reply:
            raise ValueError("Blank topic reply")
        rows.append(
            Row(
                prev, reply, -1, {"0": 0, "1": 1}[x["label"]], -1, "tosarcasm", key, key
            )
        )
    return rows


def ciron(file):
    """Ciron irony is auxiliary supervision. Omit the explicitly undecidable middle."""
    rows = []
    with open(file, encoding="utf-8") as f:
        for line in f:
            reply, label = line.rstrip("\r\n").rsplit("\t", 1)
            if label not in ("1", "2", "3", "4", "5") or not reply.strip():
                raise ValueError("Invalid Ciron record")
            if label == "3":
                continue
            uid = hashlib.sha256(norm(reply).encode()).hexdigest()
            rows.append(
                Row(
                    "",
                    reply,
                    -1,
                    int(label in ("4", "5")),
                    -1,
                    "ciron",
                    uid,
                    uid,
                    label,
                )
            )
    return rows

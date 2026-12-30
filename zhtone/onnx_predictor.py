"""Zero-PyTorch, Zero-Transformers ONNX Runtime Edge Predictor for Yanwai (v8–v16).

Designed for on-device smartwatch / mobile / ultra-low-cost CPU deployment:
  - Runtime dependencies: ONLY `onnxruntime` + `numpy` (zero PyTorch, zero transformers, zero pypinyin)
  - Supports `<= 18 MiB` INT4 / Pure-INT8 (`V=10K` pruned or full vocab), `mini`, and `lite` ONNX models
  - Supports Yanwai v16 (`feature_version=16`) native multi-turn speaker-framed chat windows (`predict_chat_window`)
  - Drop-in API parity with `GeminiPredictor.predict(...)` for seamless use in `YanwaiStreamEngine`
"""

from __future__ import annotations

import json
import math
import re
import unicodedata
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from zhtone.chat_window import (
    MODE_CHAT_TOKEN,
    TURN_TOKEN,
    TurnInput,
    V16_CHAT_TOKENS,
    format_chat_window,
    truncate_chat_context_ids,
)

SPECIAL_TOKENS: Tuple[str, ...] = (
    "[EMO_IRONIC_SMILE]",
    "[EMO_WARM_SMILE]",
    "[EMO_DOGE]",
    "[EMO_ROLL_EYE]",
    "[EMO_CELEBRATE]",
    "[EMO_ANGRY]",
    "[EMO_DISGUST]",
    "[EMO_SAD]",
    "[EMO_FEAR]",
    "[EMO_SURPRISE]",
    "[MODE_EVENT]",
)
ALL_SPECIAL_TOKENS: Tuple[str, ...] = SPECIAL_TOKENS + V16_CHAT_TOKENS

EMOJI_SPECS_V6: Tuple[Tuple[str, Tuple[str, ...]], ...] = (
    ("[EMO_IRONIC_SMILE]", ("🙂", "[微笑]")),
    ("[EMO_WARM_SMILE]", ("😊", "😄", "😃", "😁", "🥰", "☺️", "[开心]", "[嘻嘻]", "[愉快]")),
    ("[EMO_DOGE]", ("🙃", "[狗头]", "[doge]", "[二哈]")),
    ("[EMO_ROLL_EYE]", ("🙄", "[白眼]")),
    ("[EMO_CELEBRATE]", ("🎉", "🎊", "🥳", "[庆祝]", "[撒花]")),
    ("[EMO_ANGRY]", ("😡", "😠", "🤬", "[怒]", "[愤怒]")),
    ("[EMO_DISGUST]", ("🤢", "🤮", "[吐]", "[恶心]")),
    ("[EMO_SAD]", ("😢", "😭", "😞", "😔", "[泪]", "[悲伤]", "[大哭]")),
    ("[EMO_FEAR]", ("😨", "😱", "😰", "[害怕]", "[惊恐]")),
    ("[EMO_SURPRISE]", ("😲", "😮", "🤯", "[吃惊]", "[惊讶]")),
)

DEFAULT_CLDR_PATH = Path(__file__).resolve().parent / "cldr_emoji_zh.json"

# Pure-text Unicode & CJK obfuscation-separator cleanup (100% bit-identical to zhtone/gemini_model.py).
_ZERO_WIDTH_RE = re.compile(r"[\u200b\u200c\ufeff\u2060\u00ad]+")
_CJK_PUNCT_SEP_RE = re.compile(
    r"[\u4e00-\u9fff](?:[ \t]*[/·•・∙‧|.][ \t]*[\u4e00-\u9fff]){2,}"
)
_CJK_PUNCT_STRIP_RE = re.compile(r"[ \t]*[/·•・∙‧|.][ \t]*")
_CJK_SPACE_SEP_RE = re.compile(
    r"(?<![\u4e00-\u9fff])[\u4e00-\u9fff](?:[ \t]+[\u4e00-\u9fff]){2,}(?![\u4e00-\u9fff])"
)
_CJK_SPACE_STRIP_RE = re.compile(r"[ \t]+")


def _collapse_cjk_obf_separators(text: str) -> str:
    if not text:
        return ""
    out = _CJK_PUNCT_SEP_RE.sub(lambda m: _CJK_PUNCT_STRIP_RE.sub("", m.group(0)), text)
    out = _CJK_SPACE_SEP_RE.sub(lambda m: _CJK_SPACE_STRIP_RE.sub("", m.group(0)), out)
    return out


def _is_cjk(cp: int) -> bool:
    return (
        (0x4E00 <= cp <= 0x9FFF)
        or (0x3400 <= cp <= 0x4DBF)
        or (0x20000 <= cp <= 0x2A6DF)
        or (0x2A700 <= cp <= 0x2B73F)
        or (0x2B740 <= cp <= 0x2B81F)
        or (0x2B820 <= cp <= 0x2CEAF)
        or (0xF900 <= cp <= 0xFAFF)
        or (0x2F800 <= cp <= 0x2FA1F)
    )


def _is_punctuation(ch: str) -> bool:
    cp = ord(ch)
    if (33 <= cp <= 47) or (58 <= cp <= 64) or (91 <= cp <= 96) or (123 <= cp <= 126):
        return True
    return unicodedata.category(ch).startswith("P")


def _is_whitespace(ch: str) -> bool:
    if ch in (" ", "\t", "\n", "\r"):
        return True
    return unicodedata.category(ch) == "Zs"


def _is_control(ch: str) -> bool:
    if ch in ("\t", "\n", "\r"):
        return False
    cp = ord(ch)
    if cp == 0 or cp == 0xFFFD:
        return True
    return unicodedata.category(ch) in ("Cc", "Cf")


def _sigmoid(x: float) -> float:
    if x >= 0.0:
        return 1.0 / (1.0 + math.exp(-x))
    e = math.exp(x)
    return e / (1.0 + e)


class PureChineseWordPieceTokenizer:
    """Zero-dependency pure-Python BERT Chinese WordPiece tokenizer matching `hf/static_space/assets/backend-onnx.js`."""

    def __init__(
        self,
        vocab_path: Path,
        *,
        cldr_map: Optional[Dict[str, str]] = None,
        max_len: int = 224,
        cldr_emoji: bool = True,
        enable_v16_tokens: Optional[bool] = None,
    ):
        self.vocab: Dict[str, int] = {}
        vpath = Path(vocab_path)
        if vpath.is_file():
            raw_text = vpath.read_text(encoding="utf-8").replace("\r\n", "\n")
            idx = 0
            for line in raw_text.split("\n"):
                if len(line) > 0 or idx == 0:
                    self.vocab[line] = idx
                    idx += 1
        elif vpath.with_name("tokenizer.json").is_file():
            # transformers 5.x save_pretrained() writes tokenizer.json without vocab.txt
            tj = json.loads(vpath.with_name("tokenizer.json").read_text(encoding="utf-8"))
            for tok, tid in (tj.get("model", {}).get("vocab") or {}).items():
                self.vocab[str(tok)] = int(tid)
            for item in tj.get("added_tokens") or []:
                if isinstance(item, dict) and "content" in item and "id" in item:
                    self.vocab[str(item["content"])] = int(item["id"])
        else:
            raise FileNotFoundError(f"Neither {vpath} nor sibling tokenizer.json exists.")
        for i, tok in enumerate(SPECIAL_TOKENS):
            if tok not in self.vocab:
                self.vocab[tok] = 21128 + i

        # Enable V16_CHAT_TOKENS only when present in vocab.txt (pruned or expanded) or explicitly active (fv>=16)
        # so legacy fv<=15 models (vocab_size=21139 / 10000) never emit OOB token IDs.
        has_v16_in_vocab = any(t in self.vocab for t in V16_CHAT_TOKENS)
        if enable_v16_tokens is None:
            enable_v16 = has_v16_in_vocab
            if not enable_v16:
                tok_cfg = vpath.with_name("tokenizer_config.json")
                if tok_cfg.is_file():
                    try:
                        if MODE_CHAT_TOKEN in tok_cfg.read_text(encoding="utf-8", errors="ignore"):
                            enable_v16 = True
                    except OSError:
                        pass
        else:
            enable_v16 = bool(enable_v16_tokens) or has_v16_in_vocab

        if enable_v16:
            base_v16_id = 21128 + len(SPECIAL_TOKENS)
            for j, tok in enumerate(V16_CHAT_TOKENS):
                if tok not in self.vocab:
                    self.vocab[tok] = base_v16_id + j

        self.cls_id = self.vocab.get("[CLS]", 101)
        self.sep_id = self.vocab.get("[SEP]", 102)
        self.unk_id = self.vocab.get("[UNK]", 100)
        self.ev_tok_id = self.vocab.get("[MODE_EVENT]", 21138)
        self.chat_tok_id = self.vocab.get(MODE_CHAT_TOKEN, -1)
        self.turn_tok_id = self.vocab.get(TURN_TOKEN, -1)
        self.max_len = int(max_len)
        self.cldr_emoji = bool(cldr_emoji)

        self.sym_to_tok: Dict[str, str] = {}
        for tok, syms in EMOJI_SPECS_V6:
            for s in syms:
                self.sym_to_tok[s.lower()] = tok
        self.sym_to_tok_legacy: Dict[str, str] = dict(self.sym_to_tok)
        self.sym_to_tok_legacy["🐶"] = "[EMO_DOGE]"
        sym_keys = sorted(self.sym_to_tok.keys(), key=len, reverse=True)
        self.emoji_re = re.compile("|".join(re.escape(k) for k in sym_keys), re.IGNORECASE)
        leg_keys = sorted(self.sym_to_tok_legacy.keys(), key=len, reverse=True)
        self.emoji_re_legacy = re.compile("|".join(re.escape(k) for k in leg_keys), re.IGNORECASE)

        self.cldr_map = cldr_map or {}
        if self.cldr_map:
            cldr_keys = sorted(
                [k for k in self.cldr_map.keys() if k.lower() not in self.sym_to_tok],
                key=len,
                reverse=True,
            )
            self.cldr_re: Optional[re.Pattern] = (
                re.compile("|".join(re.escape(k) for k in cldr_keys)) if cldr_keys else None
            )
        else:
            self.cldr_re = None

        self._active_special_tokens = frozenset(t for t in ALL_SPECIAL_TOKENS if t in self.vocab)
        sp_keys = sorted(self._active_special_tokens, key=len, reverse=True)
        self.special_re = re.compile("(" + "|".join(re.escape(k) for k in sp_keys) + ")")

    def normalize(self, text: str) -> str:
        if not isinstance(text, str):
            return ""
        if len(text) > 8000:
            text = text[:4000] + " " + text[-4000:]
        text = _ZERO_WIDTH_RE.sub("", text)

        if self.cldr_emoji:
            sym_map = self.sym_to_tok
            sym_re = self.emoji_re
        else:
            sym_map = self.sym_to_tok_legacy
            sym_re = self.emoji_re_legacy

        text = sym_re.sub(lambda m: f" {sym_map[m.group().lower()]} ", text)

        if self.cldr_emoji:
            text = "".join(
                unicodedata.normalize("NFKC", ch) if 0x1F200 <= ord(ch) <= 0x1F2FF else ch
                for ch in text
            )
            if self.cldr_re is not None:
                text = self.cldr_re.sub(lambda m: self.cldr_map.get(m.group(), m.group()), text)

        cleaned = []
        for ch in text:
            cp = ord(ch)
            if cp in (0xFE0E, 0xFE0F, 0x200D):
                continue
            if cp >= 0x10000:
                continue
            if 0x2600 <= cp <= 0x27BF or 0x2300 <= cp <= 0x23FF:
                continue
            cleaned.append(ch)
        out = unicodedata.normalize("NFKC", "".join(cleaned))
        out = _collapse_cjk_obf_separators(out)
        out = re.sub(r"\s+", " ", out).strip()
        return out

    def _basic_tokenize(self, text: str) -> List[str]:
        chars: List[str] = []
        for ch in text:
            if _is_control(ch):
                continue
            if _is_whitespace(ch):
                chars.append(" ")
            elif _is_cjk(ord(ch)):
                chars.append(f" {ch} ")
            else:
                chars.append(ch)
        out: List[str] = []
        for raw in "".join(chars).split():
            # Lowercase + strip combining diacritics (matches BERT BasicTokenizer)
            clean = "".join(
                c for c in unicodedata.normalize("NFD", raw.lower()) if unicodedata.category(c) != "Mn"
            )
            buf: List[str] = []
            for ch in clean:
                if _is_punctuation(ch):
                    if buf:
                        out.append("".join(buf))
                        buf = []
                    out.append(ch)
                else:
                    buf.append(ch)
            if buf:
                out.append("".join(buf))
        return out

    def _wordpiece(self, token: str) -> List[int]:
        if token in self.vocab:
            return [self.vocab[token]]
        if len(token) > 100:
            return [self.unk_id]
        ids: List[int] = []
        start = 0
        n = len(token)
        while start < n:
            end = n
            cur_id = None
            while start < end:
                sub = token[start:end] if start == 0 else "##" + token[start:end]
                if sub in self.vocab:
                    cur_id = self.vocab[sub]
                    break
                end -= 1
            if cur_id is None:
                return [self.unk_id]
            ids.append(cur_id)
            start = end
        return ids

    def encode(self, text: str) -> List[int]:
        clean = self.normalize(text)
        if not clean:
            return []
        ids: List[int] = []
        for part in self.special_re.split(clean):
            if not part:
                continue
            if part in self._active_special_tokens:
                ids.append(self.vocab[part])
            else:
                for tok in self._basic_tokenize(part):
                    ids.extend(self._wordpiece(tok))
        return ids

    @staticmethod
    def _clip_head_tail(ids: List[int], limit: int) -> List[int]:
        if len(ids) <= limit:
            return ids
        if limit <= 0:
            return []
        head = limit // 3
        return ids[:head] + ids[-(limit - head) :]

    def pack(
        self,
        reply: str,
        previous: Optional[str] = None,
        *,
        domain: str = "standalone",
        earlier: Optional[Sequence[str]] = None,
    ) -> Tuple[List[int], List[int], List[int], float]:
        is_event = domain == "event"
        is_chat = domain == "chat"
        r_raw = self.encode(reply or "。") or self.encode("。")
        p_ids = self.encode(previous or "")
        e_str = " ; ".join(self.normalize(x) for x in (earlier or ()) if x and x.strip())
        e_ids = self.encode(e_str) if e_str else []

        is_chat_row = (is_chat or (self.chat_tok_id >= 0 and len(p_ids) > 0 and p_ids[0] == self.chat_tok_id)) and (
            not is_event
        )
        if is_chat_row and len(p_ids) > 0:
            r_ids = self._clip_head_tail(r_raw, max(16, self.max_len - 3))
            ctx_budget = self.max_len - 3 - len(r_ids)
            p_eff = list(p_ids)
            if self.chat_tok_id >= 0 and (not p_eff or p_eff[0] != self.chat_tok_id):
                p_eff = [self.chat_tok_id] + p_eff
            tail = truncate_chat_context_ids(
                p_eff,
                ctx_budget,
                mode_chat_id=self.chat_tok_id,
                turn_id=self.turn_tok_id,
            )
        else:
            r_ids = r_raw[: self.max_len - 4]
            tail = list(p_ids)
            if e_ids:
                tail = tail + [self.sep_id] + e_ids
            if is_event and (not tail or tail[0] != self.ev_tok_id):
                tail = [self.ev_tok_id] + tail

            budget = self.max_len - len(r_ids) - 3
            if budget <= 0:
                tail = []
            elif len(tail) > budget:
                if is_event and budget >= 2:
                    tail = [self.ev_tok_id] + tail[-(budget - 1) :]
                else:
                    tail = tail[-budget:]

        has_ctx = 1.0 if tail else 0.0
        if tail:
            ids = [self.cls_id] + r_ids + [self.sep_id] + tail + [self.sep_id]
            types = [0] * (len(r_ids) + 2) + [1] * (len(tail) + 1)
        else:
            ids = [self.cls_id] + r_ids + [self.sep_id]
            types = [0] * (len(r_ids) + 2)
        mask = [1] * len(ids)
        return ids, types, mask, has_ctx


class YanwaiOnnxPredictor:
    """Drop-in edge predictor running Yanwai INT8/FP32 ONNX models via `onnxruntime`."""

    def __init__(
        self,
        onnx_path: str | Path,
        *,
        meta_path: Optional[str | Path] = None,
        vocab_path: Optional[str | Path] = None,
        cldr_path: Optional[str | Path] = None,
        num_threads: int = 2,
        providers: Optional[Sequence[str]] = None,
    ):
        import numpy as np
        import onnxruntime as ort

        self._np = np
        onnx_file = Path(onnx_path)
        parent = onnx_file.parent
        # Auto-discover metadata.json / vocab.txt in either ONNX dir, parent dir (hf_bundles/*/onnx/), or checkpoint
        meta_file = Path(meta_path) if meta_path else self._discover(parent, "metadata.json")
        vocab_file = Path(vocab_path) if vocab_path else self._discover(parent, "vocab.txt")
        cldr_file = Path(cldr_path) if cldr_path else (
            self._discover(parent, "cldr_emoji_zh.json", optional=True) or DEFAULT_CLDR_PATH
        )

        self.meta: Dict[str, object] = json.loads(meta_file.read_text(encoding="utf-8"))
        self.feature_version: int = int(self.meta.get("feature_version", 1))
        self.cldr_emoji: bool = bool(self.meta.get("cldr_emoji", True))
        cldr_map = json.loads(cldr_file.read_text(encoding="utf-8")) if cldr_file and cldr_file.exists() else {}
        self.tok = PureChineseWordPieceTokenizer(
            vocab_file,
            cldr_map=cldr_map,
            max_len=int(self.meta.get("max_length", 224)),
            cldr_emoji=self.cldr_emoji,
            enable_v16_tokens=(self.feature_version >= 16),
        )

        so = ort.SessionOptions()
        so.intra_op_num_threads = int(num_threads)
        so.inter_op_num_threads = 1
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.session = ort.InferenceSession(
            str(onnx_file),
            sess_options=so,
            providers=list(providers) if providers else ["CPUExecutionProvider"],
        )
        self.device = "onnxruntime-cpu"

    @staticmethod
    def _discover(base: Path, filename: str, *, optional: bool = False) -> Optional[Path]:
        for cand in (base / filename, base.parent / filename):
            if cand.exists():
                return cand
        if optional:
            return None
        raise FileNotFoundError(f"Could not locate {filename} near {base}; pass explicit path.")

    def predict(
        self,
        text: str,
        *,
        previous: Optional[str] = None,
        domain: str = "standalone",
        earlier: Optional[Sequence[str]] = None,
        profile: str = "balanced",
    ) -> Dict[str, object]:
        np = self._np
        dom = domain
        ctx = "" if dom == "standalone" else (previous or "").strip()
        if dom in ("dialogue", "social", "chat") and not ctx and not (earlier and any(earlier)):
            dom = "standalone"

        ids, types, mask, has_ctx = self.tok.pack(text or "", ctx, domain=dom, earlier=earlier)
        feeds = {
            "input_ids": np.asarray([ids], dtype=np.int64),
            "token_type_ids": np.asarray([types], dtype=np.int64),
            "attention_mask": np.asarray([mask], dtype=np.int64),
            "has_ctx": np.asarray([[has_ctx]], dtype=np.float32),
        }
        emo_l, sarc_l, host_l, surf_l = self.session.run(None, feeds)

        cal = self.meta.get("calibration", {})
        e_t = float(cal.get("emotion_temperature", 1.0))
        scaled = [float(v) / e_t for v in emo_l[0]]
        mx = max(scaled)
        exps = [math.exp(v - mx) for v in scaled]
        sum_e = sum(exps) or 1.0
        labels = self.meta.get("labels") or ["neutral", "joy", "sadness", "anger", "fear", "disgust", "surprise"]
        emotions = {lbl: exps[i] / sum_e for i, lbl in enumerate(labels)}

        idx = 0 if dom in ("standalone", "weibo-irony") else (2 if dom == "event" else 1)
        sc = (
            cal.get("sarcasm", {}).get(dom)
            or cal.get("sarcasm", {}).get("social")
            or cal.get("sarcasm", {}).get("dialogue")
            or [1.0, 0.0]
        )
        hc = (
            cal.get("hostility", {}).get(dom)
            or (cal.get("hostility", {}).get("social") if dom == "chat" else None)
            or (cal.get("hostility", {}).get("dialogue") if dom == "chat" else None)
            or cal.get("hostility", {}).get("standalone")
            or [1.0, 0.0]
        )
        fc = (
            cal.get("surface_hostile", {}).get(dom)
            or (cal.get("surface_hostile", {}).get("social") if dom == "chat" else None)
            or cal.get("surface_hostile", {}).get("standalone")
            or [1.0, 0.0]
        )

        sarc_p = _sigmoid(float(sarc_l[0][idx]) * float(sc[0]) + float(sc[1]))
        impl_p = _sigmoid(float(host_l[0][idx]) * float(hc[0]) + float(hc[1]))
        surf_p = _sigmoid(float(np.asarray(surf_l).reshape(-1)[0]) * float(fc[0]) + float(fc[1]))

        ths = self.meta.get("thresholds", {})

        def _get_th(head: str) -> float:
            hd = ths.get(head, {})
            cands = (dom, "social", "dialogue", "standalone") if dom == "chat" else (dom,)
            for cand in cands:
                if cand in hd and profile in hd[cand]:
                    return float(hd[cand][profile])
            return 0.5

        s_th = _get_th("sarcasm")
        h_th = _get_th("hostility")
        f_th = _get_th("surface_hostile")

        sarc_key = "irony_probability" if dom == "weibo-irony" else "sarcasm_probability"
        sarc_flag_key = "irony" if dom == "weibo-irony" else "sarcasm"
        return {
            "emotions": emotions,
            sarc_key: sarc_p,
            "implied_hostility_probability": impl_p,
            "surface_hostile_probability": surf_p,
            "flags": {
                sarc_flag_key: sarc_p >= s_th,
                "implied_hostility": impl_p >= h_th,
                "surface_hostile": surf_p >= f_th,
            },
            "profile": profile,
            "domain": dom,
        }

    def predict_chat_window(
        self,
        turns: Sequence[TurnInput],
        *,
        max_turns: int = 6,
        normalize_mentions: bool = True,
        profile: str = "balanced",
    ) -> Dict[str, object]:
        """Predict directly from a raw multi-turn smartwatch/IM ring buffer `[(speaker, text), ...]`.

        Uses `zhtone.chat_window.format_chat_window` (zero LLM summarization!) to canonically frame
        the last `<= max_turns` messages with relative speaker markers (`[SELF]`, `[U1..U4]`, `[TURN]`,
        `[MODE_CHAT]`). Single-turn inputs automatically fall back to `domain="standalone"`.
        """
        cw = format_chat_window(turns, max_turns=max_turns, normalize_mentions=normalize_mentions)
        res = self.predict(
            cw["reply"],
            previous=cw["context"],
            domain=cw["domain"],
            profile=profile,
        )
        res["chat_window"] = {
            "num_turns": cw["num_turns"],
            "speaker_map": cw["speaker_map"],
            "domain": cw["domain"],
        }
        return res

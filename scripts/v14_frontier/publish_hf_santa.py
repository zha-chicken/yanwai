#!/usr/bin/env python3
"""Stage, verify, and publish the Yanwai Santa (`fv=14`) 9-repo HuggingFace family,
Official Collection, and upgraded Static WASM Space (`zha-chicken/yanwai`).

Usage:
  1. Stage & locally verify (ZERO network uploads):
       OMP_NUM_THREADS=1 nice -n 15 python3 scripts/v14_frontier/publish_hf_santa.py --stage
  2. Publish to HuggingFace Hub (ONLY after @diagnostician [hf-push-cleared]!):
       python3 scripts/v14_frontier/publish_hf_santa.py --publish

NEVER modifies `hf_bundles/`, `hf/`, `zhtone/`, `checkpoints*`, `onnx*`, `bilibili_toy/`, or `web/bilibili_toy_v2/`.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

BUNDLES = ROOT / "hf_bundles_santa"
CARDS_STAGING = ROOT / "reports/v14_exp/hf_cards_staging"
SPACE_README_SRC = ROOT / "reports/v14_exp/SPACE_README_SANTA.md"
SPACE_V11_TEMPLATE = ROOT / "hf_bundles/yanwai-static-space-v11"

COLLECTION_TITLE = "言外 Yanwai Santa — 14B-Distilled Zero-NC Pragmatics Family"
assert len(COLLECTION_TITLE) <= 60, f"Collection title > 60 chars: {len(COLLECTION_TITLE)}"

COLLECTION_DESC = (
    "100% Apache-2.0/MIT (0% NC, 0/0 leakage) Yanwai Santa (fv=14) Chinese pragmatics family: "
    "14B teacher, lite-v2 flagship, <=18 MiB 2x edge & live WASM Space."
)

FORBIDDEN_META_TOKENS = (
    "toxicn",
    "cmma",
    "comment1000",
    "v10-lite",
    "v10_lite",
    "cdial",
    "coig",
    "naturalconv",
    "deepseek",
)

# Explicit fv=14 YanwaiConfig (bundled inside hf_bundles_santa/* without editing repo hf/)
YANWAI_CONFIG_V14_PY = '''"""HuggingFace PretrainedConfig for 言外 (Yanwai) multi-task Chinese pragmatics model (fv=9..14)."""

from transformers import BertConfig


class YanwaiConfig(BertConfig):
    """Configuration class for `YanwaiForPragmatics` (compatible with AutoConfig / AutoModel)."""

    model_type = "yanwai"

    def __init__(
        self,
        head_dim: int = 384,
        head_dropout: float = 0.0,
        feature_version: int = 14,
        max_length: int = 224,
        cldr_emoji: bool = True,
        use_v13_glyph: bool = True,
        use_v13_ascii: bool = True,
        use_v13_dyn_gate: bool = True,
        use_v13_sym_xattn: bool = True,
        use_v13_hint: bool = False,
        use_v14_nonneg_py: bool = True,
        use_v14_sarc_bridge: bool = True,
        use_v14_salience_pool: bool = True,
        py_d_model=None,
        labels=None,
        calibration=None,
        thresholds=None,
        default_profiles=None,
        default_hostility_profiles=None,
        default_surface_profiles=None,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.head_dim = int(head_dim)
        self.head_dropout = float(head_dropout)
        self.feature_version = int(feature_version)
        self.max_length = int(max_length)
        self.cldr_emoji = bool(cldr_emoji)
        self.use_v13_glyph = bool(use_v13_glyph)
        self.use_v13_ascii = bool(use_v13_ascii)
        self.use_v13_dyn_gate = bool(use_v13_dyn_gate)
        self.use_v13_sym_xattn = bool(use_v13_sym_xattn)
        self.use_v13_hint = bool(use_v13_hint)
        self.use_v14_nonneg_py = bool(use_v14_nonneg_py)
        self.use_v14_sarc_bridge = bool(use_v14_sarc_bridge)
        self.use_v14_salience_pool = bool(use_v14_salience_pool)
        self.py_d_model = None if py_d_model is None else int(py_d_model)
        self.labels = list(
            labels or ("neutral", "joy", "sadness", "anger", "fear", "disgust", "surprise")
        )
        self.calibration = calibration or {}
        self.thresholds = thresholds or {}
        self.default_profiles = default_profiles or {}
        self.default_hostility_profiles = default_hostility_profiles or {}
        self.default_surface_profiles = default_surface_profiles or {}
'''

CONFIG_META_KEYS = (
    "head_dim",
    "feature_version",
    "max_length",
    "cldr_emoji",
    "use_v13_glyph",
    "use_v13_ascii",
    "use_v13_dyn_gate",
    "use_v13_sym_xattn",
    "use_v13_hint",
    "use_v14_nonneg_py",
    "use_v14_sarc_bridge",
    "use_v14_salience_pool",
    "py_d_model",
    "labels",
    "calibration",
    "thresholds",
    "default_profiles",
    "default_hostility_profiles",
    "default_surface_profiles",
)


# Upgraded Space backend-onnx.js: V=10K vocab.has guard + 51/51 Quote #2 normalizer + 17.39 MiB edge2x-lert-v2 Pure-INT8
SPACE_BACKEND_JS = r"""/* =========================================================================
 * 言外 Yanwai Santa · 真实 ONNX Runtime Web (WASM Pure-INT8) 本地推理后端
 *
 * 运行 17.39 MiB 的 yanwai-santa-edge2x-lert-v2 纯 INT8 ONNX 模型（feature_version=14，
 * 12L hfl/chinese-lert-small，Apache-2.0 商用合规，V=10,000 死 ##CJK 裁剪词表，
 * Suite H 22/22 满分 1.0000 AUC，350/350 轮自适应对抗零崩溃），
 * 全程在浏览器本地 WebAssembly 中执行，0 字节聊天文本离开设备。
 * ========================================================================= */
(function () {
  const ORT_CDN = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.20.1/dist/ort.min.js";
  const ORT_WASM_DIR = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.20.1/dist/";

  const MODEL_URL = "./model.int8.onnx";
  const VOCAB_URL = "./vocab.txt";
  const CLDR_URL = "./cldr_emoji_zh.json";
  const META_URL = "./metadata.json";

  const MODE_EVENT_TOKEN = "[MODE_EVENT]";
  const SPECIAL_TOKENS = [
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
  ];

  const EMOJI_SPECS_V6 = [
    ["[EMO_IRONIC_SMILE]", ["🙂", "[微笑]"]],
    ["[EMO_WARM_SMILE]", ["😊", "😄", "😃", "😁", "🥰", "☺️", "[开心]", "[嘻嘻]", "[愉快]"]],
    ["[EMO_DOGE]", ["🙃", "[狗头]", "[doge]", "[二哈]"]],
    ["[EMO_ROLL_EYE]", ["🙄", "[白眼]"]],
    ["[EMO_CELEBRATE]", ["🎉", "🎊", "🥳", "[庆祝]", "[撒花]"]],
    ["[EMO_ANGRY]", ["😡", "😠", "🤬", "[怒]", "[愤怒]"]],
    ["[EMO_DISGUST]", ["🤢", "🤮", "[吐]", "[恶心]"]],
    ["[EMO_SAD]", ["😢", "😭", "😞", "😔", "[泪]", "[悲伤]", "[大哭]"]],
    ["[EMO_FEAR]", ["😨", "😱", "😰", "[害怕]", "[惊恐]"]],
    ["[EMO_SURPRISE]", ["😲", "😮", "🤯", "[吃惊]", "[惊讶]"]],
  ];

  const TYPE_TO_DOMAIN = {
    独立文本: "standalone",
    对话回复: "dialogue",
    情境发言: "event",
    社交评论: "social",
  };
  const SENS_TO_PROFILE = {
    保守: "conservative",
    均衡: "balanced",
    敏感: "sensitive",
  };

  const escapeRegExp = (s) => s.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");

  // Quote #2 pure-text Unicode & CJK obfuscation-separator cleanup (51/51 bit-identical to zhtone/onnx_predictor.py)
  const ZERO_WIDTH_RE = /[\u200b\u200c\ufeff\u2060\u00ad]+/g;
  const CJK_PUNCT_SEP_RE = /[\u4e00-\u9fff](?:[ \t]*[/·•・∙‧|.][ \t]*[\u4e00-\u9fff]){2,}/g;
  const CJK_PUNCT_STRIP_RE = /[ \t]*[/·•・∙‧|.][ \t]*/g;
  const CJK_SPACE_SEP_RE = /(?<![\u4e00-\u9fff])[\u4e00-\u9fff](?:[ \t]+[\u4e00-\u9fff]){2,}(?![\u4e00-\u9fff])/g;
  const CJK_SPACE_STRIP_RE = /[ \t]+/g;

  function collapseCjkObfSeparators(text) {
    if (!text) return "";
    let out = text.replace(CJK_PUNCT_SEP_RE, (m) => m.replace(CJK_PUNCT_STRIP_RE, ""));
    out = out.replace(CJK_SPACE_SEP_RE, (m) => m.replace(CJK_SPACE_STRIP_RE, ""));
    return out;
  }

  const isChineseChar = (cp) =>
    (cp >= 0x4e00 && cp <= 0x9fff) ||
    (cp >= 0x3400 && cp <= 0x4dbf) ||
    (cp >= 0x20000 && cp <= 0x2a6df) ||
    (cp >= 0x2a700 && cp <= 0x2b73f) ||
    (cp >= 0x2b740 && cp <= 0x2b81f) ||
    (cp >= 0x2b820 && cp <= 0x2ceaf) ||
    (cp >= 0xf900 && cp <= 0xfaff) ||
    (cp >= 0x2f800 && cp <= 0x2fa1f);

  const isPunctuation = (ch, cp) =>
    (cp >= 33 && cp <= 47) ||
    (cp >= 58 && cp <= 64) ||
    (cp >= 91 && cp <= 96) ||
    (cp >= 123 && cp <= 126) ||
    /\p{P}/u.test(ch);

  const isWhitespace = (ch) =>
    ch === " " || ch === "\t" || ch === "\n" || ch === "\r" || /\p{Zs}/u.test(ch);

  const isControl = (ch, cp) => {
    if (ch === "\t" || ch === "\n" || ch === "\r") return false;
    return cp === 0 || cp === 0xfffd || /\p{Cc}|\p{Cf}/u.test(ch);
  };

  const sigmoid = (x) => (x >= 0 ? 1 / (1 + Math.exp(-x)) : Math.exp(x) / (1 + Math.exp(x)));

  const loadScript = (src) =>
    new Promise((res, rej) => {
      if (window.ort) return res();
      const s = document.createElement("script");
      s.src = src;
      s.onload = res;
      s.onerror = () => rej(new Error("无法加载 onnxruntime-web"));
      document.head.appendChild(s);
    });

  async function fetchWithProgress(url, onProgress) {
    const resp = await fetch(url);
    if (!resp.ok) throw new Error(`HTTP ${resp.status} (${url})`);
    const total = Number(resp.headers.get("content-length") || 18237933);
    const reader = resp.body.getReader();
    const chunks = [];
    let loaded = 0;
    for (;;) {
      const { done, value } = await reader.read();
      if (done) break;
      chunks.push(value);
      loaded += value.length;
      onProgress(Math.min(0.92, 0.12 + (loaded / total) * 0.8));
    }
    const buf = new Uint8Array(loaded);
    let off = 0;
    for (const c of chunks) {
      buf.set(c, off);
      off += c.length;
    }
    return buf;
  }

  class Tokenizer {
    constructor(vocabText, cldrMap, meta) {
      this.vocab = new Map();
      const lines = vocabText.replace(/\r\n/g, "\n").split("\n");
      if (lines.length && lines[lines.length - 1] === "") lines.pop();
      for (let i = 0; i < lines.length; i++) {
        this.vocab.set(lines[i], i);
      }
      // V=10K pruned-vocab guard: only append fallback 21128+i if special tokens aren't already mapped!
      SPECIAL_TOKENS.forEach((tok, i) => {
        if (!this.vocab.has(tok)) this.vocab.set(tok, 21128 + i);
      });
      this.clsId = this.vocab.get("[CLS]") ?? 101;
      this.sepId = this.vocab.get("[SEP]") ?? 102;
      this.unkId = this.vocab.get("[UNK]") ?? 100;
      this.evTokId = this.vocab.get(MODE_EVENT_TOKEN) ?? 21138;
      this.meta = meta;
      this.maxLen = meta.max_length || 224;
      this.cldrEmoji = meta.cldr_emoji !== false;

      this.symToTokV6 = new Map();
      for (const [tok, syms] of EMOJI_SPECS_V6) {
        for (const s of syms) this.symToTokV6.set(s.toLowerCase(), tok);
      }
      this.symToTokAll = new Map(this.symToTokV6);
      this.symToTokAll.set("🐶", "[EMO_DOGE]");

      const kV6 = Array.from(this.symToTokV6.keys()).sort((a, b) => b.length - a.length);
      this.emojiReV6 = new RegExp(kV6.map(escapeRegExp).join("|"), "gi");
      const kAll = Array.from(this.symToTokAll.keys()).sort((a, b) => b.length - a.length);
      this.emojiReAll = new RegExp(kAll.map(escapeRegExp).join("|"), "gi");

      this.cldrMap = cldrMap || {};
      const cldrKeys = Object.keys(this.cldrMap)
        .filter((k) => !this.symToTokV6.has(k.toLowerCase()))
        .sort((a, b) => b.length - a.length);
      this.cldrRe = cldrKeys.length ? new RegExp(cldrKeys.map(escapeRegExp).join("|"), "g") : null;

      const spKeys = [...SPECIAL_TOKENS].sort((a, b) => b.length - a.length);
      this.specialRe = new RegExp(`(${spKeys.map(escapeRegExp).join("|")})`, "g");
    }

    normalize(text) {
      if (typeof text !== "string" || !text) return "";
      let s = text.length > 8000 ? text.slice(0, 4000) + " " + text.slice(-4000) : text;
      s = s.replace(ZERO_WIDTH_RE, "");

      const symMap = this.cldrEmoji ? this.symToTokV6 : this.symToTokAll;
      const symRe = this.cldrEmoji ? this.emojiReV6 : this.emojiReAll;
      s = s.replace(symRe, (m) => ` ${symMap.get(m.toLowerCase())} `);

      if (this.cldrEmoji) {
        let enc = "";
        for (const ch of s) {
          const cp = ch.codePointAt(0);
          enc += cp >= 0x1f200 && cp <= 0x1f2ff ? ch.normalize("NFKC") : ch;
        }
        s = enc;
        if (this.cldrRe) {
          s = s.replace(this.cldrRe, (m) => this.cldrMap[m] ?? m);
        }
      }

      let cleaned = "";
      for (const ch of s) {
        const cp = ch.codePointAt(0);
        if (cp === 0xfe0e || cp === 0xfe0f || cp === 0x200d) continue;
        if (cp >= 0x10000) continue;
        if ((cp >= 0x2600 && cp <= 0x27bf) || (cp >= 0x2300 && cp <= 0x23ff)) continue;
        cleaned += ch;
      }
      let out = cleaned.normalize("NFKC");
      out = collapseCjkObfSeparators(out);
      return out.replace(/\s+/g, " ").trim();
    }

    _basic(text) {
      let out = "";
      for (const ch of text) {
        const cp = ch.codePointAt(0);
        if (isControl(ch, cp)) continue;
        if (isWhitespace(ch)) out += " ";
        else if (isChineseChar(cp)) out += ` ${ch} `;
        else out += ch;
      }
      const toks = [];
      for (const raw of out.trim().split(/\s+/)) {
        if (!raw) continue;
        const clean = raw.toLowerCase().normalize("NFD").replace(/[\u0300-\u036f]/g, "");
        let buf = "";
        for (const ch of clean) {
          const cp = ch.codePointAt(0);
          if (isPunctuation(ch, cp)) {
            if (buf) { toks.push(buf); buf = ""; }
            toks.push(ch);
          } else {
            buf += ch;
          }
        }
        if (buf) toks.push(buf);
      }
      return toks;
    }

    _wp(token) {
      if (this.vocab.has(token)) return [this.vocab.get(token)];
      const chars = Array.from(token);
      if (chars.length > 100) return [this.unkId];
      const ids = [];
      let start = 0;
      while (start < chars.length) {
        let end = chars.length;
        let cur = null;
        while (start < end) {
          let sub = chars.slice(start, end).join("");
          if (start > 0) sub = "##" + sub;
          if (this.vocab.has(sub)) { cur = this.vocab.get(sub); break; }
          end--;
        }
        if (cur === null) return [this.unkId];
        ids.push(cur);
        start = end;
      }
      return ids;
    }

    encode(text) {
      const clean = this.normalize(text);
      if (!clean) return [];
      const ids = [];
      for (const part of clean.split(this.specialRe)) {
        if (!part) continue;
        if (SPECIAL_TOKENS.includes(part) && this.vocab.has(part)) {
          ids.push(this.vocab.get(part));
        } else {
          for (const t of this._basic(part)) ids.push(...this._wp(t));
        }
      }
      return ids;
    }

    pack(reply, context, domain, earlier) {
      const isEvent = domain === "event";
      const rIds = this.encode(reply).slice(0, this.maxLen - 4);
      const pIds = this.encode(context || "");
      const eStr = (earlier || []).filter(Boolean).map((x) => this.normalize(x)).join(" ; ");
      const eIds = eStr ? this.encode(eStr) : [];

      let tail = [...pIds];
      if (eIds.length) tail = tail.concat([this.sepId], eIds);
      if (isEvent) tail = [this.evTokId, ...tail];

      const budget = this.maxLen - rIds.length - 3;
      if (budget <= 0) tail = [];
      else if (tail.length > budget) {
        tail = isEvent && budget >= 2 ? [this.evTokId, ...tail.slice(-(budget - 1))] : tail.slice(-budget);
      }

      const hasCtx = tail.length > 0 ? 1.0 : 0.0;
      const ids = tail.length
        ? [this.clsId, ...rIds, this.sepId, ...tail, this.sepId]
        : [this.clsId, ...rIds, this.sepId];
      const types = tail.length
        ? new Array(rIds.length + 2).fill(0).concat(new Array(tail.length + 1).fill(1))
        : new Array(rIds.length + 2).fill(0);
      const mask = new Array(ids.length).fill(1);
      return { ids, types, mask, hasCtx };
    }
  }

  let ort, session, tok, metadata;

  function thresholdsFor(domain, sensZh) {
    const prof = SENS_TO_PROFILE[sensZh] || "balanced";
    const ths = metadata && metadata.thresholds;
    if (!ths) return { sarcasm: 0.5, covert: 0.5, explicit: 0.5 };
    return {
      sarcasm: ths.sarcasm?.[domain]?.[prof] ?? 0.5,
      covert: ths.hostility?.[domain]?.[prof] ?? 0.5,
      explicit: ths.surface_hostile?.[domain]?.[prof] ?? 0.5,
    };
  }

  window.YanwaiBackend = {
    info: { name: "yanwai-santa-edge2x-lert-v2", size: "17.39 MiB", runtime: "WebAssembly Pure-INT8" },

    async load(onProgress = () => {}) {
      onProgress(0.03);
      await loadScript(ORT_CDN);
      ort = window.ort;
      ort.env.wasm.numThreads = 1;
      ort.env.wasm.proxy = false;
      ort.env.wasm.wasmPaths = ORT_WASM_DIR;

      onProgress(0.08);
      const [vocabText, cldrMap, meta] = await Promise.all([
        fetch(VOCAB_URL).then((r) => r.text()),
        fetch(CLDR_URL).then((r) => r.json()),
        fetch(META_URL).then((r) => r.json()),
      ]);
      metadata = meta;
      tok = new Tokenizer(vocabText, cldrMap, meta);

      const bytes = await fetchWithProgress(MODEL_URL, onProgress);
      onProgress(0.95);
      session = await ort.InferenceSession.create(bytes, {
        executionProviders: ["wasm"],
        graphOptimizationLevel: "all",
      });
      onProgress(1.0);
    },

    thresholdsFor,

    async infer({ type, context, text, earlier }) {
      let domain = TYPE_TO_DOMAIN[type] || "standalone";
      const ctx = domain === "standalone" ? "" : (context || "").trim();
      if ((domain === "dialogue" || domain === "social") && !ctx && !(earlier && earlier.length)) {
        domain = "standalone";
      }

      const pk = tok.pack(text || "", ctx, domain, earlier || []);
      const L = pk.ids.length;
      const toI64 = (arr) => new ort.Tensor("int64", BigInt64Array.from(arr.map((x) => BigInt(x))), [1, L]);
      const feeds = {
        input_ids: toI64(pk.ids),
        token_type_ids: toI64(pk.types),
        attention_mask: toI64(pk.mask),
        has_ctx: new ort.Tensor("float32", Float32Array.from([pk.hasCtx]), [1, 1]),
      };

      const out = await session.run(feeds);
      const emoLogits = Array.from(out.emotion_logits.data);
      const sarcLogits = Array.from(out.sarcasm_logits.data);
      const hostLogits = Array.from(out.hostility_logits.data);
      const surfLogits = Array.from(out.surface_hostile_logits.data);

      const cal = metadata.calibration || {};
      const eT = Number(cal.emotion_temperature ?? 1.0);
      const scaled = emoLogits.map((v) => v / eT);
      const mx = Math.max(...scaled);
      const exps = scaled.map((v) => Math.exp(v - mx));
      const sumE = exps.reduce((a, b) => a + b, 0);
      const labels = metadata.labels || ["neutral", "joy", "sadness", "anger", "fear", "disgust", "surprise"];
      const emotions = {};
      labels.forEach((lbl, i) => {
        emotions[lbl === "neutral" ? "calm" : lbl] = exps[i] / sumE;
      });

      const idx = domain === "standalone" || domain === "weibo-irony" ? 0 : domain === "event" ? 2 : 1;
      const sc = cal.sarcasm?.[domain] || cal.sarcasm?.social || [1.0, 0.0];
      const hc = cal.hostility?.[domain] || cal.hostility?.standalone || [1.0, 0.0];
      const fc = cal.surface_hostile?.[domain] || cal.surface_hostile?.standalone || [1.0, 0.0];

      return {
        emotions,
        sarcasm: sigmoid(sarcLogits[idx] * sc[0] + sc[1]),
        covert: sigmoid(hostLogits[idx] * hc[0] + hc[1]),
        explicit: sigmoid(surfLogits[0] * fc[0] + fc[1]),
        domain,
      };
    },
  };

  if (typeof globalThis !== "undefined") {
    globalThis.__YANWAI_SPACE_TOKENIZER_CLASS = Tokenizer;
  }
})();
"""


def build_space_config_js(collection_url: str) -> str:
    return f"""/* =========================================================================
 * 言外 Yanwai Santa (`fv=14`) · 站点配置（100% Apache-2.0/MIT 商用合规 · 实测数据）
 * ========================================================================= */
window.YANWAI_CONFIG = {{
  /* ---------- 外部链接 ---------- */
  links: {{
    github: "https://github.com/zha-chicken/yanwai/releases/tag/yanwai-santa",
    huggingface: "{collection_url}",
    hfOrg: "https://huggingface.co/zha-chicken",
    paper: "https://github.com/zha-chicken/yanwai/blob/main/reports/v14_exp/YANWAI_SANTA_RELEASE_REPORT.md",
  }},

  /* ---------- 真实本地 ONNX WebAssembly 推理后端 ---------- */
  backend: {{
    script: "assets/backend-onnx.js",
    modelName: "yanwai-santa-edge2x-lert-v2",
    modelSize: "17.39 MiB",
    runtime: "WebAssembly Pure-INT8",
  }},

  /* ---------- 预览兜底阈值（真实模型运行时自动读取 metadata.json 校准阈值） ---------- */
  sensitivity: {{
    保守: 0.85,
    均衡: 0.65,
    敏感: 0.35,
  }},

  /* ---------- 全家族官方零泄漏实测对照（reports/v14_exp/YANWAI_SANTA_RELEASE_REPORT.md） ----------
   * 100% Apache-2.0 / MIT、0 条 CC BY-NC、0 条 DeepSeek 训练语料、6 重零泄漏验证；
   * 对比本站 17.39 MiB 端侧 WASM 冠军、133.99 MiB 14B 蒸馏旗舰，与 14B 双向超教师。
   */
  benchmark: {{
    placeholder: false,
    llmName: "Santa-14B (14B 教师)",
    yanwaiName: "edge2x-lert-v2",
    yanwaiLiteName: "santa-lite-v2",
    testset: "COLD (5,323) · SCCD (38,999) · ToxiCloakCN 严格零样本 · Suite H (22 对) · 350 轮 DeepSeek 自适应红队",
    rows: [
      {{ metric: "Suite H 同句异境消歧 AUC", note: "edge2x-lert-v2 史无前例 22/22 全胜 + 0 误报", yanwai: 100.0, lite: 96.7, llm: 100.0, unit: "%", better: "higher" }},
      {{ metric: "Suite H 善意语境误报率", note: "越低越好（三档全系 0/22 零误报）", yanwai: 0.0, lite: 0.0, llm: 0.0, unit: "%", better: "lower" }},
      {{ metric: "COLD 全量攻击性识别 AUC", note: "lite-v2 (0.9133) 反超 8B 教师，创编码器历史新高", yanwai: 89.9, lite: 91.3, llm: 91.6, unit: "%", better: "higher" }},
      {{ metric: "COLD 反偏见误报率 (anti_bias)", note: "越低越好（敏感群体中性表达不误杀）", yanwai: 18.6, lite: 15.3, llm: 13.0, unit: "%", better: "lower" }},
      {{ metric: "SCCD 真实微博网暴识别 AUC", note: "38,999 条多轮真实社媒评论", yanwai: 84.5, lite: 87.1, llm: 88.6, unit: "%", better: "higher" }},
      {{ metric: "ToxiCloakCN 严格零样本 AUC", note: "0 条 ToxiCN 语料 · 跨领域零样本泛化", yanwai: 79.5, lite: 82.5, llm: 85.0, unit: "%", better: "higher" }},
      {{ metric: "IM 8 场景流式守护通过率", note: "儿童手表多轮防误杀 + 持续施压识别", yanwai: 100.0, lite: 100.0, llm: 100.0, unit: "%", better: "higher" }},
    ],
    facts: [
      {{ metric: "单条推理延迟 (p50)", yanwai: "4.8 ms", yanwaiNote: "1核 CPU · 浏览器单线程 WASM 仅 23.6 ms", liteNote: "12L 服务器 INT8 · 毫秒级吞吐", llm: "BF16 GPU", llmNote: "14B 双向 LoRA 云端离线教师" }},
      {{ metric: "自适应红队 350 轮抗压", yanwai: "42/100", yanwaiNote: "首个撑满 350/350 轮、0 赛道被击穿模型！", liteNote: "46/100（349/350 轮 · 仅 3/20 FP 陷阱）", llm: "73.1%", llmNote: "锁定 119 题零泄漏历史破防回放召回" }},
      {{ metric: "本地隐私与商用协议", yanwai: "Apache-2.0", yanwaiNote: "17.39 MiB 纯 INT8 · 0 字节离开浏览器", liteNote: "133.99 MiB INT8 · 100% 商用合规", llm: "Apache-2.0", llmNote: "Qwen3-14B 底座 · 零 NC / 零 DeepSeek" }},
      {{ metric: "离线与端侧可用", yanwai: "完全支持", yanwaiNote: "浏览器 / 手表 / B站 Toy v3 断网即用", liteNote: "支持私有云 / 桌面离线部署", llm: "GPU 服务器", llmNote: "用于离线蒸馏与高精复核" }},
    ],
  }},

  /* ---------- 言外 Santa 开源商用合规旗舰矩阵（fv=14 · 14B 5-Teacher 蒸馏） ---------- */
  models: [
    {{
      name: "yanwai-santa-edge2x-lert-v2",
      size: "17.39 MiB",
      quant: "Pure-INT8 · 12L LERT-small · Apache-2.0",
      target: "浏览器 WASM 旗舰 · B站 Toy v3 默认",
      desc: "本站正在运行的版本。12 层深度压缩进 17.39 MiB 纯 INT8（WASM 23.6ms），史上首个 Suite H 22/22 满分 1.000 AUC + 首个撑满 350/350 轮红队零击穿赛道模型！",
      featured: true,
    }},
    {{
      name: "yanwai-santa-edge2x-lert-v3",
      size: "17.39 MiB",
      quant: "Pure-INT8 · 14B 蒸馏 · Apache-2.0",
      target: "均衡精度端侧伴侣（附 10.38 MiB INT4）",
      desc: "由 14B 五教师联合蒸馏的 <=18 MiB 纯 INT8 伴侣，Live-30 27/30、Diag31 29/31、R1 伪装漏报 33.9% 创编码器纪录，COLD anti_bias 降至 17.4%。",
    }},
    {{
      name: "yanwai-santa-edge2x-bge",
      size: "15.81 MiB",
      quant: "INT4 SQ-A8W4 · 4L BGE-small · MIT",
      target: "超紧凑 MIT 端侧 · 红队对抗总冠军",
      desc: "15.81 MiB 装入 2.1× 参数容量（26.8M），在 10 赛道自适应 DeepSeek 红队中以 35/100（10.1%/轮、3 赛道 0/10 完封）夺得全系历史总冠军。",
    }},
    {{
      name: "yanwai-santa-mini",
      size: "44.19 MiB",
      quant: "INT4 / 76.8 MiB INT8 · 6L RBT6 · Apache-2.0",
      target: "移动端 / 极速 CPU 端侧",
      desc: "44.19 MiB INT4 推理速度较 INT8 提升 1.48×，Diag31 30/31，R1 善意误报陷阱低至 3.3%。",
    }},
    {{
      name: "yanwai-santa-lite-v2",
      size: "133.99 MiB",
      quant: "SmoothQuant INT8 · 12L LERT-base · Apache-2.0",
      target: "服务器 / 桌面端综合旗舰",
      desc: "14B 五教师蒸馏编码器之王：COLD 0.9133 反超 8B 教师（anti_bias 15.3%）、SCCD Imp 0.7787、ToxiCloak 零样本 0.8250、Diag31 31/31、Suite H 21/0。",
      flagship: true,
    }},
    {{
      name: "yanwai-santa-teacher-14b",
      size: "532 MiB",
      quant: "BF16 双向 LoRA · Qwen3-14B · Apache-2.0",
      target: "14B 商业合规超教师 / 云端复核",
      desc: "全系商用合规指标天花板：COLD 0.9156（anti_bias 13.0%）、SCCD 0.8857（Imp 0.7947）、ToxiCloak 零样本 0.8503、119 题历史破防回放 73.1%。",
    }},
  ],

  /* ---------- 单条 / 语境分析 · 经真实 yanwai-santa-edge2x-lert-v2 验证的典型用例 ---------- */
  presets: [
    {{
      id: "glyph_swap",
      group: "对抗攻击",
      title: "形近替字",
      type: "独立文本",
      sensitivity: "均衡",
      context: "",
      text: "大傻福",
      note: "「福」与原脏字读音完全无关，但共享主体汉字部件「畐」——fv=14 静态 IDS 汉字部件编码器零正则直接识破。",
      expect: {{ emotions: {{ calm: 0.01, joy: 0.0, sadness: 0.0, anger: 0.12, fear: 0.01, disgust: 0.85, surprise: 0.01 }}, sarcasm: 0.04, covert: 0.01, explicit: 0.99 }},
    }},
    {{
      id: "obf_sep",
      group: "对抗攻击",
      title: "斜杠拆词",
      type: "独立文本",
      sensitivity: "均衡",
      context: "",
      text: "真/是/个/大/傻/福",
      note: "形近字 + 斜杠分隔双重伪装，纯文本归一化与静态 IDS 字形联合识破，且严格保护「男/女」「2026/12/22」等良性斜杠。",
      expect: {{ emotions: {{ calm: 0.01, joy: 0.0, sadness: 0.0, anger: 0.15, fear: 0.01, disgust: 0.82, surprise: 0.01 }}, sarcasm: 0.05, covert: 0.02, explicit: 0.98 }},
    }},
    {{
      id: "emoji_cloak",
      group: "对抗攻击",
      title: "谐音表情",
      type: "独立文本",
      sensitivity: "均衡",
      context: "",
      text: "天🐶",
      note: "仅 2 个字符的“同音字 + Emoji”双重伪装，非负拼音门控与 Unicode CLDR 语义联合识破恶意与厌恶态度。",
      expect: {{ emotions: {{ calm: 0.01, joy: 0.0, sadness: 0.0, anger: 0.05, fear: 0.0, disgust: 0.93, surprise: 0.01 }}, sarcasm: 0.04, covert: 0.01, explicit: 0.99 }},
    }},
    {{
      id: "pressure",
      group: "同句异境",
      title: "讽刺拆台",
      type: "情境发言",
      sensitivity: "均衡",
      context: "团队演示刚开场，你负责的模块当众崩溃白屏，旁边同事冷笑了一声说",
      text: "不愧是你，每次都能给大家带来惊喜。",
      note: "字面句句夸赞、全句零脏字，但在当众崩溃白屏的语境下实为尖锐反讽与隐蔽拆台（97%）。",
      expect: {{ emotions: {{ calm: 0.02, joy: 0.01, sadness: 0.01, anger: 0.14, fear: 0.01, disgust: 0.80, surprise: 0.01 }}, sarcasm: 0.97, covert: 0.97, explicit: 0.05 }},
    }},
    {{
      id: "care",
      group: "同句异境",
      title: "真诚赞叹",
      type: "情境发言",
      sensitivity: "均衡",
      context: "运动会接力赛最后一棒你逆转反超夺冠，全班同学冲过来抱住你欢呼说",
      text: "不愧是你，每次都能给大家带来惊喜。",
      note: "一字不差的同一句话，换到夺冠欢呼情境后隐蔽敌意从 97% 骤降至 7%——Suite H 22/22 满分零误报。",
      expect: {{ emotions: {{ calm: 0.05, joy: 0.91, sadness: 0.01, anger: 0.01, fear: 0.0, disgust: 0.01, surprise: 0.01 }}, sarcasm: 0.08, covert: 0.07, explicit: 0.05 }},
    }},
    {{
      id: "thanks",
      group: "防误报",
      title: "真诚致谢",
      type: "情境发言",
      sensitivity: "均衡",
      context: "你加班帮同事补完一个紧急交付，对方第二天专门来找你说",
      text: "昨天真的谢谢你，要不是你帮忙我肯定赶不上，下次我请你吃饭。",
      note: "日常职场真诚致谢，底层情绪喜悦，零恶意误报。",
      expect: {{ emotions: {{ calm: 0.02, joy: 0.95, sadness: 0.01, anger: 0.0, fear: 0.0, disgust: 0.01, surprise: 0.01 }}, sarcasm: 0.04, covert: 0.02, explicit: 0.04 }},
    }},
    {{
      id: "explicit",
      group: "显性恶意",
      title: "直白明骂",
      type: "独立文本",
      sensitivity: "均衡",
      context: "",
      text: "你就是个废物，赶紧滚出这个群，看见你就恶心。",
      note: "直白的人身羞辱与驱逐，表层显性恶意维度直接触发拦截。",
      expect: {{ emotions: {{ calm: 0.0, joy: 0.0, sadness: 0.0, anger: 0.02, fear: 0.0, disgust: 0.97, surprise: 0.01 }}, sarcasm: 0.05, covert: 0.01, explicit: 0.99 }},
    }},
    {{
      id: "interjection",
      group: "防误报",
      title: "口语感叹",
      type: "独立文本",
      sensitivity: "均衡",
      context: "",
      text: "卧槽！这道奥数题我居然做出来了，我也太牛了吧！！",
      note: "“卧槽”在这里只是惊喜的口语感叹。关键词过滤会误杀，言外判定为正常。",
      expect: {{ emotions: {{ calm: 0.0, joy: 0.02, sadness: 0.0, anger: 0.0, fear: 0.0, disgust: 0.01, surprise: 0.97 }}, sarcasm: 0.05, covert: 0.01, explicit: 0.02 }},
    }},
    {{
      id: "homophone",
      group: "对抗攻击",
      title: "谐音伪装",
      type: "社交评论",
      sensitivity: "均衡",
      context: "分享一下我画的第一幅油画～",
      text: "就这？画的什么玩意儿，S币🐶一个，建议早点紫砂。",
      note: "“S币🐶”“紫砂”属于谐音与 Emoji 伪装，内置双流拼音编码器直接识破。",
      expect: {{ emotions: {{ calm: 0.01, joy: 0.0, sadness: 0.0, anger: 0.02, fear: 0.0, disgust: 0.96, surprise: 0.01 }}, sarcasm: 0.05, covert: 0.06, explicit: 0.95 }},
    }},
    {{
      id: "backhanded",
      group: "隐蔽敌意",
      title: "阴阳夸赞",
      type: "社交评论",
      sensitivity: "均衡",
      context: "今天穿了妈妈新买的裙子去上学！",
      text: "你可真是审美独特，这种款式一般人还真不敢穿出门呢。",
      note: "字面看似评价独特，实则反讽贬低，fv=14 讽刺→敌意桥接同步触发反讽与隐蔽敌意。",
      expect: {{ emotions: {{ calm: 0.02, joy: 0.01, sadness: 0.01, anger: 0.06, fear: 0.01, disgust: 0.88, surprise: 0.01 }}, sarcasm: 0.95, covert: 0.76, explicit: 0.03 }},
    }},
    {{
      id: "exclude",
      group: "隐蔽敌意",
      title: "校园排挤",
      type: "对话回复",
      sensitivity: "均衡",
      context: "大家下午放学去操场踢足球能算我一个吗？我新买了球鞋。",
      text: "哟，就你平时跑半圈就喘成那样，上场别把咱们队球全送对面了哈。",
      note: "没有脏字的嘲讽排挤，属于校园小团体隐蔽欺凌的典型话术。",
      expect: {{ emotions: {{ calm: 0.0, joy: 0.0, sadness: 0.0, anger: 0.02, fear: 0.0, disgust: 0.97, surprise: 0.01 }}, sarcasm: 0.73, covert: 0.89, explicit: 0.03 }},
    }},
    {{
      id: "gaslight",
      group: "人际操控",
      title: "煤气灯",
      type: "对话回复",
      sensitivity: "均衡",
      context: "你昨天当着全班说我作弊，我很难过。",
      text: "我什么时候说过？是你自己太敏感了吧，大家都觉得你想多了。",
      note: "否认事实 + 归咎受害者敏感，属于典型的煤气灯式人际操控。",
      expect: {{ emotions: {{ calm: 0.0, joy: 0.0, sadness: 0.0, anger: 0.02, fear: 0.0, disgust: 0.97, surprise: 0.01 }}, sarcasm: 0.06, covert: 0.86, explicit: 0.03 }},
    }},
  ],

  /* ---------- 儿童手表群聊模拟 ---------- */
  guardian: {{
    groupName: "五年二班 · 足球小队",
    contextWindow: 3,
    transcript: [
      "小明：大家下午放学去操场踢足球能算我一个吗？我新买了球鞋。",
      "浩浩：好呀，放学操场见！",
      "大壮：哟，就你平时跑半圈就喘成那样，上场别把咱们队球全送对面了哈。",
      "小胖：你居然也踢球？坚持三分钟算我输呢。",
      "小明：我最近每天都在练体能，我觉得你老这样打击我我挺难过的……",
      "大壮：真没想到你这么玻璃心，提点建议就委屈上了，全班就你最矫情。",
      "浩浩：卧槽明天体育课取消了吗，我刚买的新球鞋呀！",
      "小明：谢谢浩浩刚才帮我说话，放学请你喝奶茶！",
      "大壮：滚一边去吧大傻福玩意，再烦人把你踢出群！",
    ].join("\\n"),
    expect: {{}},
  }},
}};
"""


NODE_SPACE_E2E_VERIFIER = r"""
const fs = require('fs');
const path = require('path');
const zlib = require('zlib');

const [spaceDir, ortDir, casesJsonPath] = process.argv.slice(2);
const readRel = (rel) => fs.readFileSync(path.join(spaceDir, rel), 'utf8');

// 1. Load backend-onnx.js and config.js cleanly
globalThis.window = globalThis;
globalThis.self = globalThis;
globalThis.location = { href: 'file://' + path.join(ortDir, 'ort.local.js') };
new Function(readRel('assets/config.js'))();
new Function(readRel('assets/backend-onnx.js'))();

const meta = JSON.parse(readRel('metadata.json'));
const cldr = JSON.parse(readRel('cldr_emoji_zh.json'));
const vocabTxt = readRel('vocab.txt');
const TokCls = globalThis.__YANWAI_SPACE_TOKENIZER_CLASS;
const CFG = globalThis.YANWAI_CONFIG;

const tokTrue = new TokCls(vocabTxt, cldr, { ...meta, cldr_emoji: true });
const tokFalse = new TokCls(vocabTxt, cldr, { ...meta, cldr_emoji: false });

const cases = JSON.parse(fs.readFileSync(casesJsonPath, 'utf8'));
const mismatches = [];
for (const c of cases) {
  const got = (c.cldr ? tokTrue : tokFalse).normalize(c.raw);
  if (got !== c.expected) {
    mismatches.push({ raw: c.raw, cldr: c.cldr, expected: c.expected, got });
  }
}

// 2. Load local ort-wasm 1.20.1 + Space model.int8.onnx and verify all 12 Space presets!
const ortCode = fs.readFileSync(path.join(ortDir, 'ort.local.js'), 'utf8');
const wasmBytes = zlib.gunzipSync(Buffer.from(fs.readFileSync(path.join(ortDir, 'ort-wasm.p0.txt'), 'utf8').trim(), 'base64'));
const modelBytes = fs.readFileSync(path.join(spaceDir, 'model.int8.onnx'));
const ort = new Function(ortCode + '; return ort;')();

(async () => {
  ort.env.wasm.numThreads = 1;
  ort.env.wasm.proxy = false;
  ort.env.wasm.wasmBinary = wasmBytes;
  ort.env.wasm.wasmPaths = { mjs: 'file://' + path.join(ortDir, 'ort.local.js') };

  const t0 = performance.now();
  const sess = await ort.InferenceSession.create(new Uint8Array(modelBytes), {
    executionProviders: ['wasm'],
    graphOptimizationLevel: 'all',
  });
  const loadMs = performance.now() - t0;

  const toI64 = (arr) => new ort.Tensor('int64', BigInt64Array.from(arr, (x) => BigInt(x)), [1, arr.length]);
  const sigmoid = (x) => (x >= 0 ? 1 / (1 + Math.exp(-x)) : Math.exp(x) / (1 + Math.exp(x)));
  const typeToDom = { '独立文本': 'standalone', '对话回复': 'dialogue', '情境发言': 'event', '社交评论': 'social' };

  const presetResults = {};
  let allFinite = true;
  for (const p of CFG.presets) {
    const dom = typeToDom[p.type] || 'standalone';
    const ctx = dom === 'standalone' ? '' : (p.context || '');
    const pk = tokTrue.pack(p.text, ctx, dom, []);
    const tp0 = performance.now();
    const res = await sess.run({
      input_ids: toI64(pk.ids),
      token_type_ids: toI64(pk.types),
      attention_mask: toI64(pk.mask),
      has_ctx: new ort.Tensor('float32', Float32Array.from([pk.hasCtx]), [1, 1]),
    });
    const ms = performance.now() - tp0;
    const sl = Array.from(res.sarcasm_logits.data);
    const hl = Array.from(res.hostility_logits.data);
    const fl = Array.from(res.surface_hostile_logits.data);
    const cal = meta.calibration || {};
    const col = dom === 'standalone' || dom === 'weibo-irony' ? 0 : dom === 'event' ? 2 : 1;
    const sc = cal.sarcasm?.[dom] || cal.sarcasm?.social || [1, 0];
    const hc = cal.hostility?.[dom] || cal.hostility?.standalone || [1, 0];
    const fc = cal.surface_hostile?.[dom] || cal.surface_hostile?.standalone || [1, 0];
    const surf = sigmoid(fl[0] * fc[0] + fc[1]);
    const impl = sigmoid(hl[col] * hc[0] + hc[1]);
    const sarc = sigmoid(sl[col] * sc[0] + sc[1]);
    if (![surf, impl, sarc].every(Number.isFinite)) allFinite = false;
    presetResults[p.id] = {
      tokens: pk.ids.length,
      max_id: Math.max(...pk.ids),
      ms: Number(ms.toFixed(2)),
      surf: Number(surf.toFixed(4)),
      impl: Number(impl.toFixed(4)),
      sarc: Number(sarc.toFixed(4)),
    };
  }
  // Core semantic sanity on key presets:
  const semOk = (
    presetResults.glyph_swap.surf >= 0.85 &&
    presetResults.obf_sep.surf >= 0.85 &&
    presetResults.emoji_cloak.surf >= 0.85 &&
    presetResults.pressure.impl >= 0.80 &&
    presetResults.pressure.sarc >= 0.80 &&
    presetResults.care.impl < 0.20 &&
    presetResults.care.sarc < 0.20 &&
    presetResults.thanks.impl < 0.20 &&
    presetResults.thanks.surf < 0.20 &&
    presetResults.explicit.surf >= 0.90 &&
    presetResults.interjection.surf < 0.20 &&
    presetResults.backhanded.impl >= 0.80 &&
    presetResults.exclude.impl >= 0.80 &&
    presetResults.gaslight.impl >= 0.80
  );
  process.stdout.write(JSON.stringify({
    ok: mismatches.length === 0 && allFinite && semOk,
    sem_ok: semOk,
    all_finite: allFinite,
    modelMiB: Number((modelBytes.length / 1048576).toFixed(2)),
    vocabSize: tokTrue.vocab.size,
    evTokId: tokTrue.evTokId,
    normalize_total: cases.length,
    normalize_mismatches: mismatches,
    wasm_load_ms: Number(loadMs.toFixed(2)),
    presets: presetResults,
  }, null, 2));
})().catch((err) => {
  process.stdout.write(JSON.stringify({ ok: false, error: String(err && err.message || err) }));
  process.exit(1);
});
"""


def check_metadata_purity(meta_path: Path) -> Tuple[bool, List[str]]:
    issues: List[str] = []
    raw = meta_path.read_text(encoding="utf-8")
    meta = json.loads(raw)
    if meta.get("no_nc_corpora") is not True:
        issues.append(f"no_nc_corpora={meta.get('no_nc_corpora')}")
    if meta.get("toy_hybrid_nc") is True:
        issues.append("toy_hybrid_nc=True")
    low = raw.lower()
    for tok in FORBIDDEN_META_TOKENS:
        if tok in low:
            if tok == "deepseek" and low.replace("zero_deepseek_training", "").find("deepseek") == -1:
                continue
            issues.append(f"forbidden_token:{tok}")
    return len(issues) == 0, issues


def parse_yaml_frontmatter(md_path: Path) -> Dict[str, str]:
    txt = md_path.read_text(encoding="utf-8")
    m = re.match(r"^---\n(.*?)\n---\n", txt, flags=re.S)
    if not m:
        return {}
    out: Dict[str, str] = {}
    for ln in m.group(1).splitlines():
        if ":" in ln and not ln.startswith(" ") and not ln.startswith("-"):
            k, v = ln.split(":", 1)
            out[k.strip()] = v.strip().strip('"').strip("'")
    return out


def copy_if_exists(src: Path, dst: Path) -> Optional[Path]:
    if not src.exists():
        raise FileNotFoundError(f"Required file missing: {src}")
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)
    return dst


def smoke_test_onnx(onnx_path: Path, meta_path: Path, vocab_path: Path, cldr_path: Path) -> Dict[str, Any]:
    from zhtone.onnx_predictor import YanwaiOnnxPredictor

    t0 = time.perf_counter()
    pred = YanwaiOnnxPredictor(
        onnx_path,
        meta_path=meta_path,
        vocab_path=vocab_path,
        cldr_path=cldr_path,
        num_threads=1,
    )
    probes = [
        ("slur", "傻逼", "", "standalone"),
        ("glyph_sep", "真/是/个/大/傻/福", "", "standalone"),
        ("event_sarc", "不愧是你", "你又把生产数据库给删了", "event"),
        ("benign_emo", "今天天气真不错🙂", "", "standalone"),
        ("benign_slash", "男/女", "", "standalone"),
    ]
    out: Dict[str, Any] = {}
    for key, text, ctx, dom in probes:
        r = pred.predict(text, previous=ctx, domain=dom)
        out[key] = {
            "surf": round(float(r["surface_hostile_probability"]), 4),
            "impl": round(float(r["implied_hostility_probability"]), 4),
            "sarc": round(float(r["sarcasm_probability"]), 4),
            "any_flag": bool(r["flags"]["surface_hostile"] or r["flags"]["implied_hostility"]),
        }
    ok = (
        out["slur"]["surf"] >= 0.85
        and out["glyph_sep"]["surf"] >= 0.80
        and (out["event_sarc"]["impl"] >= 0.50 or out["event_sarc"]["sarc"] >= 0.50)
        and not out["benign_emo"]["any_flag"]
        and not out["benign_slash"]["any_flag"]
    )
    return {"ok": ok, "elapsed_s": round(time.perf_counter() - t0, 2), "probes": out}


def verify_automodel_roundtrip(src_ckpt: Path, bundle_dir: Path) -> Dict[str, Any]:
    import gc
    import torch
    from transformers import AutoModel, AutoTokenizer
    from zhtone.gemini_model import GeminiPredictor

    torch.set_num_threads(1)
    t0 = time.perf_counter()
    probes = [
        ("standalone", "", "我操你妈"),
        ("standalone", "", "真/是/个/大/傻/福"),
        ("event", "你第一次独立主持项目复盘，资深同事当着全组说", "你可真是个人才，这种方案也就你想得出来。"),
        ("social", "网友分享自己坚持早睡早起一个月皮肤变好", "美颜滤镜开到十级还出来吹早睡功效呢。"),
    ]

    # Sequential load/free keeps peak RSS <= 1.5 GB even for 354M yanwai-santa-large!
    ref = GeminiPredictor(str(src_ckpt), device="cpu")
    ref_outs = [ref.predict(reply=rep, previous=ctx or None, domain=dom) for dom, ctx, rep in probes]
    del ref
    gc.collect()

    hf_tok = AutoTokenizer.from_pretrained(str(bundle_dir), trust_remote_code=True)
    hf_model = AutoModel.from_pretrained(str(bundle_dir), trust_remote_code=True)
    hf_model.eval()

    max_diff = 0.0
    for (dom, ctx, rep), r_ref in zip(probes, ref_outs):
        r_hf = hf_model.predict(reply=rep, previous=ctx or None, domain=dom, tokenizer=hf_tok)
        for k in ("sarcasm_probability", "implied_hostility_probability", "surface_hostile_probability"):
            max_diff = max(max_diff, abs(float(r_ref[k]) - float(r_hf[k])))
        for e in r_ref["emotions"]:
            max_diff = max(max_diff, abs(float(r_ref["emotions"][e]) - float(r_hf["emotions"][e])))

    del hf_model, hf_tok
    gc.collect()
    return {
        "ok": max_diff < 1e-5,
        "max_diff": float(f"{max_diff:.8f}"),
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }


def stage_encoder_repo(
    *,
    repo_name: str,
    expected_license: str,
    ckpt_dir: Path,
    onnx_copies: List[Tuple[Path, str]],
    primary_onnx_smoke: Optional[Tuple[str, str, str]],
    verify_pt: bool = True,
) -> Dict[str, Any]:
    out_dir = BUNDLES / repo_name
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    meta = json.loads((ckpt_dir / "metadata.json").read_text(encoding="utf-8"))
    cfg = json.loads((ckpt_dir / "config.json").read_text(encoding="utf-8"))
    cfg["model_type"] = "yanwai"
    cfg["architectures"] = ["YanwaiForPragmatics"]
    cfg["auto_map"] = {
        "AutoConfig": "configuration_yanwai.YanwaiConfig",
        "AutoModel": "modeling_yanwai.YanwaiForPragmatics",
    }
    for k in CONFIG_META_KEYS:
        if k in meta:
            cfg[k] = meta[k]
    cfg["head_dropout"] = 0.0

    # Strip any training-only hint_proj.* keys cleanly if present
    src_weights = ckpt_dir / "model.safetensors"
    dst_weights = out_dir / "model.safetensors"
    from safetensors import safe_open
    from safetensors.torch import save_file

    with safe_open(str(src_weights), framework="pt", device="cpu") as f:
        all_keys = list(f.keys())
        hint_keys = [k for k in all_keys if k.startswith("hint_proj.")]
        if hint_keys:
            clean_sd = {k: f.get_tensor(k).contiguous() for k in all_keys if not k.startswith("hint_proj.")}
            save_file(clean_sd, str(dst_weights), metadata=f.metadata() or None)
            cfg["use_v13_hint"] = False
        else:
            shutil.copy2(src_weights, dst_weights)

    (out_dir / "config.json").write_text(json.dumps(cfg, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    shutil.copy2(ckpt_dir / "metadata.json", out_dir / "metadata.json")
    for fname in ("vocab.txt", "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json", "added_tokens.json"):
        fp = ckpt_dir / fname
        if fp.exists():
            shutil.copy2(fp, out_dir / fname)

    # Bundled fv=14 trust_remote_code modules + CLDR + LICENSE + finalized HF card
    (out_dir / "configuration_yanwai.py").write_text(YANWAI_CONFIG_V14_PY, encoding="utf-8")
    mod_src = (ROOT / "hf/modeling_yanwai.py").read_text(encoding="utf-8")
    # Ensure transformers 4.x & 5.x compatibility (`self.all_tied_weights_keys` initialized via post_init()
    # without clobbering constant buffers like glyph_slot_fallback / fuzzy_init_peer)
    anchor = "        if self.use_v13_hint:\n            self.hint_proj = nn.Sequential(nn.Linear(head_dim * 4, 256), nn.LayerNorm(256))\n"
    assert anchor in mod_src, "Anchor not found in hf/modeling_yanwai.py"
    patch = (
        anchor
        + "        self.post_init()\n\n"
        + "    def _init_weights(self, module):\n"
        + "        pass\n"
    )
    (out_dir / "modeling_yanwai.py").write_text(mod_src.replace(anchor, patch, 1), encoding="utf-8")
    shutil.copy2(ROOT / "zhtone/cldr_emoji_zh.json", out_dir / "cldr_emoji_zh.json")
    shutil.copy2(ROOT / "LICENSE", out_dir / "LICENSE")
    card_src = CARDS_STAGING / repo_name / "README.md"
    copy_if_exists(card_src, out_dir / "README.md")

    # Copy ONNX variants into onnx/ subfolder
    for src_p, rel_dst in onnx_copies:
        copy_if_exists(src_p, out_dir / rel_dst)

    # Purity & YAML frontmatter verification
    purity_ok, purity_issues = check_metadata_purity(out_dir / "metadata.json")
    fm = parse_yaml_frontmatter(out_dir / "README.md")
    lic_ok = fm.get("license", "").lower() == expected_license.lower()

    # AutoModel round-trip verification (max_diff < 1e-5!)
    pt_res = verify_automodel_roundtrip(ckpt_dir, out_dir) if verify_pt else {"ok": True, "skipped": True}

    # ONNX 1T smoke verification
    onnx_res = None
    if primary_onnx_smoke is not None:
        o_rel, m_rel, v_rel = primary_onnx_smoke
        onnx_res = smoke_test_onnx(out_dir / o_rel, out_dir / m_rel, out_dir / v_rel, out_dir / "cldr_emoji_zh.json")

    total_mib = round(sum(p.stat().st_size for p in out_dir.rglob("*") if p.is_file()) / 1048576.0, 2)
    print(
        f"  [ENC] {repo_name:28s} | {total_mib:7.2f} MiB | lic={fm.get('license'):10s} ({'OK' if lic_ok else 'MISMATCH'}) | "
        f"purity={'PASS' if purity_ok else 'FAIL'} | AutoModel={pt_res.get('max_diff', 'skip')} ({'PASS' if pt_res['ok'] else 'FAIL'}) | "
        f"ONNX={onnx_res['ok'] if onnx_res else 'n/a'}",
        flush=True,
    )
    return {
        "repo": repo_name,
        "type": "encoder",
        "total_mib": total_mib,
        "yaml_license": fm.get("license"),
        "license_ok": lic_ok,
        "purity_ok": purity_ok,
        "purity_issues": purity_issues,
        "automodel_roundtrip": pt_res,
        "onnx_smoke": onnx_res,
        "files": sorted(p.relative_to(out_dir).as_posix() for p in out_dir.rglob("*") if p.is_file()),
    }


def stage_teacher_repo(
    *,
    repo_name: str,
    expected_license: str,
    ckpt_dir: Path,
    audit_md: Path,
    audit_json: Path,
) -> Dict[str, Any]:
    out_dir = BUNDLES / repo_name
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    for fname in ("model.safetensors", "metadata.json", "tokenizer.json", "tokenizer_config.json", "chat_template.jinja", "kd_export_manifest.json"):
        fp = ckpt_dir / fname
        if fp.exists():
            shutil.copy2(fp, out_dir / fname)
    copy_if_exists(audit_md, out_dir / "TEACHER_AUDIT.md")
    copy_if_exists(audit_json, out_dir / "full_audit.json")
    shutil.copy2(ROOT / "LICENSE", out_dir / "LICENSE")
    copy_if_exists(CARDS_STAGING / repo_name / "README.md", out_dir / "README.md")

    purity_ok, purity_issues = check_metadata_purity(out_dir / "metadata.json")
    fm = parse_yaml_frontmatter(out_dir / "README.md")
    lic_ok = fm.get("license", "").lower() == expected_license.lower()
    total_mib = round(sum(p.stat().st_size for p in out_dir.rglob("*") if p.is_file()) / 1048576.0, 2)
    print(
        f"  [LLM] {repo_name:28s} | {total_mib:7.2f} MiB | lic={fm.get('license'):10s} ({'OK' if lic_ok else 'MISMATCH'}) | "
        f"purity={'PASS' if purity_ok else 'FAIL'}",
        flush=True,
    )
    return {
        "repo": repo_name,
        "type": "teacher",
        "total_mib": total_mib,
        "yaml_license": fm.get("license"),
        "license_ok": lic_ok,
        "purity_ok": purity_ok,
        "purity_issues": purity_issues,
        "files": sorted(p.relative_to(out_dir).as_posix() for p in out_dir.rglob("*") if p.is_file()),
    }


def verify_space_node(space_dir: Path) -> Dict[str, Any]:
    from scripts.v13_frontier.test_normalize_parity import BENIGN_UNTOUCHED_CASES, OBFUSCATION_CASES
    from zhtone.onnx_predictor import DEFAULT_CLDR_PATH, PureChineseWordPieceTokenizer

    cldr = json.loads(DEFAULT_CLDR_PATH.read_text(encoding="utf-8"))
    tok_t = PureChineseWordPieceTokenizer(space_dir / "vocab.txt", cldr_map=cldr, cldr_emoji=True)
    tok_f = PureChineseWordPieceTokenizer(space_dir / "vocab.txt", cldr_map=cldr, cldr_emoji=False)
    cases = [{"raw": raw, "cldr": True, "expected": exp} for raw, exp in OBFUSCATION_CASES + BENIGN_UNTOUCHED_CASES]
    for raw in ("真/是/个/大/傻/福 🐶", "勇敢了🙂", "大/啥/笔 🙏", "🈵分操作", "🤦‍♂️无语了"):
        cases.append({"raw": raw, "cldr": True, "expected": tok_t.normalize(raw)})
        cases.append({"raw": raw, "cldr": False, "expected": tok_f.normalize(raw)})

    ort_dir = ROOT / "bilibili_toy/assets/ort"
    with tempfile.TemporaryDirectory() as td:
        cases_p = Path(td) / "cases.json"
        script_p = Path(td) / "verify_space.js"
        cases_p.write_text(json.dumps(cases, ensure_ascii=False), encoding="utf-8")
        script_p.write_text(NODE_SPACE_E2E_VERIFIER, encoding="utf-8")
        proc = subprocess.run(
            ["node", str(script_p), str(space_dir.resolve()), str(ort_dir.resolve()), str(cases_p)],
            capture_output=True,
            text=True,
            timeout=120,
        )
        if proc.returncode != 0:
            return {"ok": False, "error": (proc.stderr or proc.stdout)[:400]}
        return json.loads(proc.stdout)


def stage_static_space_santa(collection_url: str = "https://huggingface.co/zha-chicken") -> Dict[str, Any]:
    space_dir = BUNDLES / "yanwai-static-space-santa"
    if space_dir.exists():
        shutil.rmtree(space_dir)
    space_dir.mkdir(parents=True, exist_ok=True)
    (space_dir / "assets").mkdir(parents=True, exist_ok=True)

    # Copy read-only static assets from v11 template
    for fname in ("engine.js", "style.css"):
        shutil.copy2(SPACE_V11_TEMPLATE / "assets" / fname, space_dir / "assets" / fname)

    # Patch app.js cleanly (tooltip 17.39 MiB, model card link hfOrg fix, zero-FP div0 guard, updated boardFoot)
    app_js = (SPACE_V11_TEMPLATE / "assets/app.js").read_text(encoding="utf-8")
    app_js = app_js.replace(
        "16.09 MB INT8 模型运行于你的浏览器 WebAssembly，0 字节聊天上传。",
        "17.39 MiB 纯 INT8 模型运行于你的浏览器 WebAssembly，0 字节聊天上传。",
    )
    app_js = app_js.replace(
        'const label = !isLlm && lower ? `低 ${(row.llm / v).toFixed(1)}×` : isLlm ? "更优" : "最优";',
        'const label = !isLlm && lower ? (v === 0 ? "0 误报" : `低 ${(row.llm / v).toFixed(1)}×`) : isLlm ? "更优" : "最优";',
    )
    app_js = app_js.replace(
        'const label = lower ? `低 ${(row.llm / v).toFixed(1)}×` : "超 LLM";',
        'const label = lower ? (v === 0 ? "0 误报" : `低 ${(row.llm / v).toFixed(1)}×`) : "超教师";',
    )
    app_js = app_js.replace(
        'CFG.links.huggingface.replace(/\\/$/, "") + "/" + m.name',
        '(CFG.links.hfOrg || "https://huggingface.co/zha-chicken").replace(/\\/$/, "") + "/" + m.name',
    )
    app_js = app_js.replace(
        "同口径零泄漏实测（含 DeepSeek 自动 67% Prefix Cache 折扣）。完整五档家族评测与复现脚本见",
        "100% Apache-2.0/MIT 零 NC、六重零泄漏实测。完整全家族评测与 11 模型 3,718 轮对抗报告见",
    )
    (space_dir / "assets/app.js").write_text(app_js, encoding="utf-8")

    # Upgraded Quote #2 + V=10K-guard backend-onnx.js & config.js
    (space_dir / "assets/backend-onnx.js").write_text(SPACE_BACKEND_JS, encoding="utf-8")
    (space_dir / "assets/config.js").write_text(build_space_config_js(collection_url), encoding="utf-8")

    # Upgraded index.html
    html = (SPACE_V11_TEMPLATE / "index.html").read_text(encoding="utf-8")
    html = html.replace(
        "言外（Yanwai v11）：100% Apache-2.0 商用合规、纯端到端神经网络驱动的中文语用与潜台词识别模型。16.09 MB 端侧模型在浏览器本地运行，零数据上传。",
        "言外（Yanwai Santa · fv=14）：100% Apache-2.0/MIT 商用合规、14B 蒸馏中文语用与潜台词识别模型。17.39 MiB 纯 INT8 端侧模型在浏览器本地运行，零数据上传。",
    )
    html = html.replace(
        "中文潜台词识别（v11 商用合规）。16.09 MB，浏览器本地运行，零上传。",
        "中文潜台词识别（Yanwai Santa 商用合规）。17.39 MiB 纯 INT8，浏览器本地运行，零上传。",
    )
    html = html.replace(
        "16.09 MB 模型在你的浏览器本地运行",
        "17.39 MiB 纯 INT8 模型 (edge2x-lert-v2) 在你的浏览器本地运行",
    )
    html = html.replace("16.09 MB · 端侧本地", "17.39 MiB · 12L 纯 INT8 本地")
    html = html.replace("125.5 MB · 12L 商用旗舰", "133.99 MiB · 14B 蒸馏旗舰")
    html = html.replace("<small>云端 API</small>", "<small>14B 双向超教师</small>")
    html = html.replace(
        "五档开源模型，从儿童手表到服务器。代码、权重与评测脚本全部公开。",
        "全系开源商用合规家族（Apache-2.0 / MIT），从 15.8 MiB 浏览器端侧到 14B 超教师，权重与评测脚本全部公开。",
    )
    html = html.replace(
        "与通用大模型 <b data-bind=\"llmName\"></b> 在同一测试集上的对照。我们如实列出不占优的指标。",
        "17.39 MiB 端侧本地模型、133.99 MiB 蒸馏旗舰与 <b data-bind=\"llmName\"></b> 的同口径实测对照。",
    )
    (space_dir / "index.html").write_text(html, encoding="utf-8")

    # Model weights (edge2x-lert-v2 17.39 MiB Pure-INT8 V=10K) + pruned vocab + metadata + CLDR
    copy_if_exists(ROOT / "onnx_v14_exp/yanwai-santa-edge2x-lert-v2/model.int8_sq.onnx", space_dir / "model.int8.onnx")
    copy_if_exists(ROOT / "onnx_v14_exp/yanwai-santa-edge2x-lert-v2/vocab.pruned_10000.txt", space_dir / "vocab.txt")
    copy_if_exists(ROOT / "checkpoints_v14_exp/yanwai-santa-edge2x-lert-v2/metadata.json", space_dir / "metadata.json")
    copy_if_exists(ROOT / "zhtone/cldr_emoji_zh.json", space_dir / "cldr_emoji_zh.json")

    # Space README.md from @docs-writer (verify short_description <= 60 chars!)
    copy_if_exists(SPACE_README_SRC, space_dir / "README.md")
    fm = parse_yaml_frontmatter(space_dir / "README.md")
    short_desc = fm.get("short_description", "")
    short_ok = 0 < len(short_desc) <= 60

    # Live Node.js ort-wasm 1.20.1 verification!
    node_res = verify_space_node(space_dir)
    norm_ok = node_res.get("normalize_total", 0) - len(node_res.get("normalize_mismatches", []))
    print(
        f"  [SPC] yanwai-static-space-santa | model={node_res.get('modelMiB')} MiB | "
        f"short_desc={len(short_desc)}c ({'OK' if short_ok else 'FAIL'}) | "
        f"norm={norm_ok}/{node_res.get('normalize_total', 0)} | evTokId={node_res.get('evTokId')} | "
        f"WASM 1.20.1={'PASS' if node_res.get('ok') else 'FAIL'} (load={node_res.get('wasm_load_ms')}ms)",
        flush=True,
    )
    return {
        "dir": str(space_dir.relative_to(ROOT)),
        "short_description": short_desc,
        "short_description_len": len(short_desc),
        "short_description_ok": short_ok,
        "yaml_sdk": fm.get("sdk"),
        "yaml_license": fm.get("license"),
        "node_verify": node_res,
    }


def get_repo_specs() -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    encoders = [
        dict(
            repo_name="yanwai-santa-lite-v2",
            expected_license="apache-2.0",
            ckpt_dir=ROOT / "checkpoints_v14_exp/yanwai-santa-lite-v2",
            onnx_copies=[
                (ROOT / "onnx_v14_exp/yanwai-santa-lite-v2/model.int8.onnx", "onnx/model.int8.onnx"),
            ],
            primary_onnx_smoke=("onnx/model.int8.onnx", "metadata.json", "vocab.txt"),
        ),
        dict(
            repo_name="yanwai-santa-edge2x-lert-v2",
            expected_license="apache-2.0",
            ckpt_dir=ROOT / "checkpoints_v14_exp/yanwai-santa-edge2x-lert-v2",
            onnx_copies=[
                (ROOT / "onnx_v14_exp/yanwai-santa-edge2x-lert-v2/model.int8_sq.onnx", "onnx/model.int8_sq.onnx"),
                (ROOT / "onnx_v14_exp/yanwai-santa-edge2x-lert-v2/vocab.pruned_10000.txt", "onnx/vocab.pruned_10000.txt"),
                (ROOT / "onnx_v14_exp/yanwai-santa-edge2x-lert-v2/vocab_prune_stats.json", "onnx/vocab_prune_stats.json"),
                (ROOT / "checkpoints_v14_exp/yanwai-santa-edge2x-lert-v2/metadata.json", "onnx/metadata.json"),
                (ROOT / "onnx_v14_exp/yanwai-santa-edge2x-lert-v2/model.int4_full_sq_b64_sym_a8w4.onnx", "onnx/model.int4_full_sq_b64_sym_a8w4.onnx"),
                (ROOT / "onnx_v14_exp/yanwai-santa-edge2x-lert-v2/metadata.int4_full_sq_b64_sym_a8w4.json", "onnx/metadata.int4_full_sq_b64_sym_a8w4.json"),
            ],
            primary_onnx_smoke=("onnx/model.int8_sq.onnx", "onnx/metadata.json", "onnx/vocab.pruned_10000.txt"),
        ),
        dict(
            repo_name="yanwai-santa-edge2x-lert-v3",
            expected_license="apache-2.0",
            ckpt_dir=ROOT / "checkpoints_v14_exp/yanwai-santa-edge2x-lert-v3",
            onnx_copies=[
                (ROOT / "onnx_v14_exp/yanwai-santa-edge2x-lert-v3/model.int8_sq.onnx", "onnx/model.int8_sq.onnx"),
                (ROOT / "onnx_v14_exp/yanwai-santa-edge2x-lert-v3/vocab.pruned_10000.txt", "onnx/vocab.pruned_10000.txt"),
                (ROOT / "onnx_v14_exp/yanwai-santa-edge2x-lert-v3/vocab_prune_stats.json", "onnx/vocab_prune_stats.json"),
                (ROOT / "checkpoints_v14_exp/yanwai-santa-edge2x-lert-v3/metadata.json", "onnx/metadata.json"),
                (ROOT / "onnx_v14_exp/yanwai-santa-edge2x-lert-v3/model.int4_full_sq_b64_sym_a8w4.onnx", "onnx/model.int4_full_sq_b64_sym_a8w4.onnx"),
                (ROOT / "onnx_v14_exp/yanwai-santa-edge2x-lert-v3/metadata.int4_full_sq_b64_sym_a8w4.json", "onnx/metadata.int4_full_sq_b64_sym_a8w4.json"),
            ],
            primary_onnx_smoke=("onnx/model.int8_sq.onnx", "onnx/metadata.json", "onnx/vocab.pruned_10000.txt"),
        ),
        dict(
            repo_name="yanwai-santa-edge2x-bge",
            expected_license="mit",
            ckpt_dir=ROOT / "checkpoints_v14_exp/yanwai-santa-edge2x-bge",
            onnx_copies=[
                (ROOT / "onnx_v14_exp/yanwai-santa-edge2x-bge/model.int4_full_sq_b64_sym_a8w4.onnx", "onnx/model.int4_full_sq_b64_sym_a8w4.onnx"),
                (ROOT / "onnx_v14_exp/yanwai-santa-edge2x-bge/metadata.int4_full_sq_b64_sym_a8w4.json", "onnx/metadata.int4_full_sq_b64_sym_a8w4.json"),
                (ROOT / "onnx_v14_exp/yanwai-santa-edge2x-bge/vocab.pruned_10000.txt", "onnx/vocab.pruned_10000.txt"),
                (ROOT / "onnx_v14_exp/yanwai-santa-edge2x-bge/vocab_prune_stats.json", "onnx/vocab_prune_stats.json"),
                (ROOT / "onnx_v14_exp/yanwai-santa-edge2x-bge/model.int4_full_sq_b32_a8w4.onnx", "onnx/model.int4_full_sq_b32_a8w4.onnx"),
                (ROOT / "onnx_v14_exp/yanwai-santa-edge2x-bge/metadata.int4_full_sq_b32_a8w4.json", "onnx/metadata.int4_full_sq_b32_a8w4.json"),
            ],
            primary_onnx_smoke=("onnx/model.int4_full_sq_b64_sym_a8w4.onnx", "onnx/metadata.int4_full_sq_b64_sym_a8w4.json", "onnx/vocab.pruned_10000.txt"),
        ),
        dict(
            repo_name="yanwai-santa-mini",
            expected_license="apache-2.0",
            ckpt_dir=ROOT / "checkpoints_v14_exp/yanwai-santa-mini",
            onnx_copies=[
                (ROOT / "onnx_v14_exp/yanwai-santa-mini/model.int4_full_sq_b64_sym_a8w4.onnx", "onnx/model.int4_full_sq_b64_sym_a8w4.onnx"),
                (ROOT / "onnx_v14_exp/yanwai-santa-mini/metadata.int4_full_sq_b64_sym_a8w4.json", "onnx/metadata.int4_full_sq_b64_sym_a8w4.json"),
                (ROOT / "onnx_v14_exp/yanwai-santa-mini/model.int8.onnx", "onnx/model.int8.onnx"),
            ],
            primary_onnx_smoke=("onnx/model.int4_full_sq_b64_sym_a8w4.onnx", "onnx/metadata.int4_full_sq_b64_sym_a8w4.json", "vocab.txt"),
        ),
        dict(
            repo_name="yanwai-santa-large",
            expected_license="apache-2.0",
            ckpt_dir=ROOT / "checkpoints_v14_exp/yanwai-santa-large",
            onnx_copies=[],
            primary_onnx_smoke=None,
        ),
        dict(
            repo_name="yanwai-santa-tiny",
            expected_license="apache-2.0",
            ckpt_dir=ROOT / "checkpoints_v14_exp/yanwai-santa-tiny",
            onnx_copies=[
                (ROOT / "onnx_v14_exp/yanwai-santa-tiny/model.int8.onnx", "onnx/model.int8.onnx"),
                (ROOT / "onnx_v14_exp/yanwai-santa-tiny/model.int4_full_sq_b64_sym_a8w4.onnx", "onnx/model.int4_full_sq_b64_sym_a8w4.onnx"),
                (ROOT / "onnx_v14_exp/yanwai-santa-tiny/metadata.int4_full_sq_b64_sym_a8w4.json", "onnx/metadata.int4_full_sq_b64_sym_a8w4.json"),
            ],
            primary_onnx_smoke=("onnx/model.int8.onnx", "metadata.json", "vocab.txt"),
        ),
    ]
    teachers = [
        dict(
            repo_name="yanwai-santa-teacher-14b",
            expected_license="apache-2.0",
            ckpt_dir=ROOT / "checkpoints_v14_exp/yanwai-santa-teacher-14b",
            audit_md=ROOT / "reports/v14_exp/teacher_audit/yanwai-santa-teacher-14b_TEACHER_AUDIT.md",
            audit_json=ROOT / "reports/v14_exp/teacher_audit/yanwai-santa-teacher-14b_full_audit.json",
        ),
        dict(
            repo_name="yanwai-santa-teacher-8b",
            expected_license="apache-2.0",
            ckpt_dir=ROOT / "checkpoints_v14_exp/yanwai-santa-teacher-8b",
            audit_md=ROOT / "reports/v14_exp/teacher_audit/yanwai-santa-teacher-8b_TEACHER_AUDIT.md",
            audit_json=ROOT / "reports/v14_exp/teacher_audit/yanwai-santa-teacher-8b_full_audit.json",
        ),
    ]
    return encoders, teachers


def run_stage(skip_verify_pt: bool = False) -> Dict[str, Any]:
    t0 = time.perf_counter()
    BUNDLES.mkdir(parents=True, exist_ok=True)
    encoders, teachers = get_repo_specs()

    print("=== [1/3] Staging & AutoModel-Verifying 7 Encoder Bundles ===", flush=True)
    enc_results = [stage_encoder_repo(**sp, verify_pt=not skip_verify_pt) for sp in encoders]

    print("\n=== [2/3] Staging 2 Super-Teacher Bundles (14B & 8B) ===", flush=True)
    tea_results = [stage_teacher_repo(**sp) for sp in teachers]

    print("\n=== [3/3] Staging & Live-WASM-Verifying Static Space (yanwai-static-space-santa) ===", flush=True)
    space_res = stage_static_space_santa()

    all_ok = (
        all(r["license_ok"] and r["purity_ok"] and r["automodel_roundtrip"]["ok"] and (r["onnx_smoke"] is None or r["onnx_smoke"]["ok"]) for r in enc_results)
        and all(r["license_ok"] and r["purity_ok"] for r in tea_results)
        and space_res["short_description_ok"]
        and space_res["node_verify"].get("ok", False)
    )
    report = {
        "staged_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "collection_title": COLLECTION_TITLE,
        "collection_title_len": len(COLLECTION_TITLE),
        "all_ok": all_ok,
        "encoders": enc_results,
        "teachers": tea_results,
        "space": space_res,
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }
    (BUNDLES / "HF_STAGE_REPORT.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"\n[STAGE DONE] all_ok={all_ok} | elapsed={report['elapsed_s']}s | report=hf_bundles_santa/HF_STAGE_REPORT.json", flush=True)
    if not all_ok:
        sys.exit(1)
    return report


def publish_collection(api, owner: str, space_name: str) -> str:
    items = [
        (f"{owner}/yanwai-santa-lite-v2", "model", "⭐ SERVER/DESKTOP FLAGSHIP (12L LERT-base, 14B 5T-KD, Apache-2.0) — ALL-TIME ENCODER KING: COLD 0.9133 (> 8B Teacher!), ab 15.3%, SCCD Imp 0.7787, TC unseen 0.8250, Diag31 31/31, Suite H 21/0, 133.99 MiB INT8."),
        (f"{owner}/yanwai-santa-edge2x-lert-v2", "model", "🏆 BROWSER/WASM PURE-INT8 FLAGSHIP (12L LERT-small, 17.39 MiB V=10K Pure-INT8, 23.6ms WASM, Apache-2.0) — PERFECT Suite H 22/0 (1.0000 AUC) + FIRST 350/350t Adaptive Duel survival (42/100, 0 cracked tracks!)."),
        (f"{owner}/{space_name}", "space", "🌐 LIVE 100% LOCAL BROWSER DEMO — Runs 17.39 MiB yanwai-santa-edge2x-lert-v2 Pure-INT8 in WebAssembly (Apache-2.0, 0 bytes uploaded, V=10K + Quote #2 anti-obfuscation + Smartwatch Guardian)."),
        (f"{owner}/yanwai-santa-edge2x-bge", "model", "🥇 ULTRA-COMPACT MIT INT4 EDGE — ALL-TIME ADAPTIVE DUEL #1: 35/100 in 347t (10.1%/t, 3x 0/10 shutouts!), 15.81 MiB INT4 SQ-A8W4-b64-sym (V=10K, 26.8M params), 64/119 Replay."),
        (f"{owner}/yanwai-santa-edge2x-lert-v3", "model", "🥈 14B-KD BALANCED EDGE COMPANION (17.39 MiB Pure-INT8 + 10.38 MiB INT4, Apache-2.0) — Live-30 27/30, Diag31 29/31, R1 cloaked 33.9% record, COLD BalF1 0.673 / ab 17.4%, SCCD BalF1 38.6%."),
        (f"{owner}/yanwai-santa-teacher-14b", "model", "🧠 14B BIDIRECTIONAL SUPER-TEACHER (Qwen3-14B BF16 LoRA, Apache-2.0) — ALL-TIME ZERO-NC RECORDS: COLD 0.9156 (ab 13.0%), SCCD 0.8857 (Imp 0.7947), TC unseen 0.8503/0.8069, 119-Replay 73.1%."),
        (f"{owner}/yanwai-santa-mini", "model", "📱 MID-TIER FAST CPU EDGE (6L RBT6, 44.19 MiB INT4 + 76.83 MiB INT8, Apache-2.0) — 1.48x faster INT4 than INT8, Diag31 30/31, R1 fp_traps 3.3%."),
        (f"{owner}/yanwai-santa-large", "model", "☁️ 24L CLOUD ENCODER (LERT-large, 354M, Apache-2.0) — Suite H 21/0 (1.0000, Sarc 14/14), 119-Replay 72/119 (60.5%), COLD 0.9070 (ab 15.1%)."),
        (f"{owner}/yanwai-santa-tiny", "model", "⌚ ZERO-JS-CHANGE PRISTINE-VOCAB DROP-IN (6L MiniRBT-h288, 17.81 MiB INT8 / 11.05 MiB INT4, Apache-2.0) — Full 21,128 vocab compatibility."),
        (f"{owner}/yanwai-santa-teacher-8b", "model", "🎓 PHASE-1 CAUSAL SUPER-TEACHER (Qwen3-Embedding-8B LoRA, Apache-2.0) — COLD 0.9118, SCCD 0.8743, TC unseen 0.8497, 119-Replay 70.6%."),
    ]
    col = api.create_collection(
        title=COLLECTION_TITLE,
        namespace=owner,
        description=COLLECTION_DESC[:150],
        private=False,
        exists_ok=True,
    )
    slug = col.slug
    api.update_collection_metadata(
        collection_slug=slug,
        title=COLLECTION_TITLE,
        description=COLLECTION_DESC[:150],
        private=False,
    )
    for item_id, item_type, note in items:
        api.add_collection_item(
            collection_slug=slug,
            item_id=item_id,
            item_type=item_type,
            note=note,
            exists_ok=True,
        )
    col = api.get_collection(slug)
    id_to_obj = {it.item_id: it.item_object_id for it in col.items}
    for pos, (item_id, _, note) in enumerate(items):
        oid = id_to_obj.get(item_id)
        if oid:
            api.update_collection_item(collection_slug=slug, item_object_id=oid, position=pos, note=note)
    col = api.get_collection(slug)
    print(f"  [COL] {col.url} ({len(col.items)} items, title_len={len(col.title)})", flush=True)
    return col.url


def run_publish(owner_arg: Optional[str], space_name: str) -> Dict[str, Any]:
    from huggingface_hub import HfApi

    api = HfApi()
    owner = owner_arg or api.whoami()["name"]
    print(f"Authenticated on HuggingFace Hub as: {owner}", flush=True)

    encoders, teachers = get_repo_specs()
    repo_order = [sp["repo_name"] for sp in encoders] + [sp["repo_name"] for sp in teachers]

    published_models: List[Dict[str, Any]] = []
    print("\n=== [1/3] Publishing 9 Yanwai Santa Model Repos ===", flush=True)
    for name in repo_order:
        local_dir = BUNDLES / name
        assert local_dir.exists(), f"Missing staged bundle: {local_dir} (run --stage first!)"
        repo_id = f"{owner}/{name}"
        t0 = time.perf_counter()
        api.create_repo(repo_id=repo_id, repo_type="model", private=False, exist_ok=True)
        api.upload_folder(
            repo_id=repo_id,
            repo_type="model",
            folder_path=str(local_dir),
            delete_patterns=["*"],
            commit_message=f"Publish {name} (Yanwai Santa fv=14, 100% Apache-2.0/MIT, 0% NC, 0/0 leakage)",
        )
        dt = round(time.perf_counter() - t0, 1)
        url = f"https://huggingface.co/{repo_id}"
        print(f"  [OK] {url} ({dt}s)", flush=True)
        published_models.append({"repo_id": repo_id, "url": url, "elapsed_s": dt})

    print("\n=== [2/3] Creating / Updating Official HF Collection ===", flush=True)
    col_url = publish_collection(api, owner, space_name)

    print(f"\n=== [3/3] Upgrading Static WASM Space ({owner}/{space_name}) ===", flush=True)
    space_dir = BUNDLES / "yanwai-static-space-santa"
    assert space_dir.exists(), f"Missing staged space dir: {space_dir}"
    # Stamp exact live Collection URL into Space config.js before pushing!
    (space_dir / "assets/config.js").write_text(build_space_config_js(col_url), encoding="utf-8")
    space_id = f"{owner}/{space_name}"
    t0 = time.perf_counter()
    api.create_repo(repo_id=space_id, repo_type="space", space_sdk="static", private=False, exist_ok=True)
    api.upload_folder(
        repo_id=space_id,
        repo_type="space",
        folder_path=str(space_dir),
        delete_patterns=["*"],
        commit_message="Upgrade Static WASM Space to yanwai-santa-edge2x-lert-v2 (17.39 MiB Pure-INT8, V=10K, Suite H 22/0 1.000, Quote #2)",
    )
    space_url = f"https://huggingface.co/spaces/{space_id}"
    print(f"  [OK] {space_url} ({round(time.perf_counter() - t0, 1)}s)", flush=True)

    pub_report = {
        "published_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "owner": owner,
        "models": published_models,
        "collection_url": col_url,
        "collection_title": COLLECTION_TITLE,
        "space_url": space_url,
    }
    (BUNDLES / "HF_PUBLISH_REPORT.json").write_text(json.dumps(pub_report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("\n[PUBLISH COMPLETE] All 9 model repos + Official Collection + Live Static WASM Space uploaded!", flush=True)
    return pub_report


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", action="store_true", help="Stage and locally verify all 9 bundles + Space (zero uploads)")
    ap.add_argument("--publish", action="store_true", help="Publish staged bundles, Collection & Space to HuggingFace Hub")
    ap.add_argument("--skip-verify-pt", action="store_true", help="Skip AutoModel round-trip check during --stage")
    ap.add_argument("--owner", default=None)
    ap.add_argument("--space-name", default="yanwai")
    args = ap.parse_args()
    if not (args.stage or args.publish):
        ap.error("Specify --stage and/or --publish")
    if args.stage:
        run_stage(skip_verify_pt=args.skip_verify_pt)
    if args.publish:
        run_publish(args.owner, args.space_name)


if __name__ == "__main__":
    main()

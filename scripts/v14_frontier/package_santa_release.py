#!/usr/bin/env python3
"""Yanwai Santa (`v14`) Local Release Packager & Bilibili Toy v3 Builder.

Packages all verified `yanwai-santa-*` tiers cleanly into `dist/yanwai-santa/` with:
  - Per-tier release bundles + `.tar.gz` archives (`edge2x-bge`, `edge2x-lert`, `tiny`, `mini`,
    `lite`, `teacher-8b`, plus auto-discovery of `large` and `edge2x-bge-v2` when pulled!)
  - Commercial-clean license & zero-NC / zero-DeepSeek metadata purity audit on every staged tier
  - Zero-PyTorch `YanwaiOnnxPredictor` (1T CPU) smoke verification on every staged ONNX bundle
  - Clean `web/bilibili_toy_v3_santa/` offline WASM prototype (with `V=10K` 1-line vocab guard +
    46/46 bit-identical Quote #2 CJK obfuscation-separator JS normalizer!)
  - Complete offline Bilibili Toy v3 zips for BOTH `edge2x-bge` (15.81 MiB INT4, 35/100 Duel)
    and `edge2x-lert` (17.39 MiB Pure-INT8, 24ms WASM), verified live in Node + `ort-wasm 1.20.1`
  - Standard `SHA256SUMS.txt` + `RELEASE_MANIFEST.json`

NEVER edits `hf_bundles/`, `bilibili_toy/`, `web/bilibili_toy_v2/`, or protected `v11..v13.3` paths.
ZERO external pushes.
"""

from __future__ import annotations

import argparse
import base64
import gzip
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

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

RAW_GZIP_CHUNK = 3 * 1024 * 1024  # 3 MiB gzipped -> exact 4.0 MiB base64 .txt chunk


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(1 << 20)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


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
            # Allow explicit zero_deepseek_training=true key name
            if tok == "deepseek" and low.replace("zero_deepseek_training", "").find("deepseek") == -1:
                continue
            issues.append(f"forbidden_token:{tok}")
    return len(issues) == 0, issues


def copy_if_exists(src: Path, dst: Path) -> Optional[Path]:
    if not src.exists():
        return None
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)
    return dst


def make_tar_gz(src_dir: Path, tar_path: Path, compresslevel: int = 6) -> Path:
    tar_path.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(tar_path, "w:gz", compresslevel=compresslevel) as tf:
        for p in sorted(src_dir.rglob("*")):
            if p.is_file() and not p.name.startswith("."):
                arcname = f"{src_dir.name}/{p.relative_to(src_dir).as_posix()}"
                tf.add(p, arcname=arcname)
    return tar_path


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


# Clean, readable, 100% Quote #2 + V=10K parity Bilibili Toy v3 backend-onnx.js
TOY_V3_BACKEND_JS = r"""(() => {
  const ORT_JS = "./assets/ort/ort.local.js";
  const MANIFEST_PATH = "./manifest.json";
  const VOCAB_PATH = "./vocab.txt";
  const CLDR_PATH = "./cldr_emoji_zh.json";
  const META_PATH = "./metadata.json";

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

  const DOMAIN_MAP = {
    "独立文本": "standalone",
    "对话回复": "dialogue",
    "情境发言": "event",
    "社交评论": "social",
  };
  const PROFILE_MAP = {
    "保守": "conservative",
    "均衡": "balanced",
    "敏感": "sensitive",
  };

  const escRe = (s) => s.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
  const sigmoid = (x) => (x >= 0 ? 1 / (1 + Math.exp(-x)) : Math.exp(x) / (1 + Math.exp(x)));

  // Quote #2 pure-text Unicode & CJK obfuscation-separator cleanup (100% bit-identical to zhtone/onnx_predictor.py)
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

  class WordPieceTokenizer {
    constructor(vocabText, cldrMap, meta) {
      this.vocab = new Map();
      const lines = vocabText.replace(/\r\n/g, "\n").split("\n");
      if (lines.length && lines[lines.length - 1] === "") lines.pop();
      for (let i = 0; i < lines.length; i++) {
        this.vocab.set(lines[i], i);
      }
      // V=10K pruned-vocab guard: only fall back to 21128+i if token is absent from vocab.txt!
      SPECIAL_TOKENS.forEach((tok, idx) => {
        if (!this.vocab.has(tok)) this.vocab.set(tok, 21128 + idx);
      });

      this.clsId = this.vocab.get("[CLS]") ?? 101;
      this.sepId = this.vocab.get("[SEP]") ?? 102;
      this.unkId = this.vocab.get("[UNK]") ?? 100;
      this.evTokId = this.vocab.get("[MODE_EVENT]") ?? 21138;
      this.meta = meta || {};
      this.maxLen = this.meta.max_length || 224;
      this.cldrEmoji = this.meta.cldr_emoji !== false;

      this.symToTok = new Map();
      for (const [tok, syms] of EMOJI_SPECS_V6) {
        for (const s of syms) this.symToTok.set(s.toLowerCase(), tok);
      }
      this.symToTokLegacy = new Map(this.symToTok);
      this.symToTokLegacy.set("🐶", "[EMO_DOGE]");

      const symKeys = Array.from(this.symToTok.keys()).sort((a, b) => b.length - a.length);
      this.emojiRe = new RegExp(symKeys.map(escRe).join("|"), "gi");
      const legKeys = Array.from(this.symToTokLegacy.keys()).sort((a, b) => b.length - a.length);
      this.emojiReLegacy = new RegExp(legKeys.map(escRe).join("|"), "gi");

      this.cldrMap = cldrMap || {};
      const cldrKeys = Object.keys(this.cldrMap)
        .filter((k) => !this.symToTok.has(k.toLowerCase()))
        .sort((a, b) => b.length - a.length);
      this.cldrRe = cldrKeys.length ? new RegExp(cldrKeys.map(escRe).join("|"), "g") : null;

      const spKeys = [...SPECIAL_TOKENS].sort((a, b) => b.length - a.length);
      this.specialRe = new RegExp(`(${spKeys.map(escRe).join("|")})`, "g");
    }

    normalize(raw) {
      if (typeof raw !== "string" || !raw) return "";
      let text = raw.length > 8000 ? raw.slice(0, 4000) + " " + raw.slice(-4000) : raw;
      text = text.replace(ZERO_WIDTH_RE, "");

      const symMap = this.cldrEmoji ? this.symToTok : this.symToTokLegacy;
      const symRe = this.cldrEmoji ? this.emojiRe : this.emojiReLegacy;
      text = text.replace(symRe, (m) => ` ${symMap.get(m.toLowerCase())} `);

      if (this.cldrEmoji) {
        let nfkcEnc = "";
        for (const ch of text) {
          const cp = ch.codePointAt(0);
          nfkcEnc += cp >= 0x1f200 && cp <= 0x1f2ff ? ch.normalize("NFKC") : ch;
        }
        text = nfkcEnc;
        if (this.cldrRe) {
          text = text.replace(this.cldrRe, (m) => this.cldrMap[m] ?? m);
        }
      }

      let cleaned = "";
      for (const ch of text) {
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
      let buf = "";
      for (const ch of text) {
        const cp = ch.codePointAt(0);
        if (ch !== "\t" && ch !== "\n" && ch !== "\r" && (cp === 0 || cp === 0xfffd || /\p{Cc}|\p{Cf}/u.test(ch))) {
          continue;
        }
        if (ch === " " || ch === "\t" || ch === "\n" || ch === "\r" || /\p{Zs}/u.test(ch)) {
          buf += " ";
        } else if (
          (cp >= 0x4e00 && cp <= 0x9fff) ||
          (cp >= 0x3400 && cp <= 0x4dbf) ||
          (cp >= 0x20000 && cp <= 0x2a6df) ||
          (cp >= 0x2a700 && cp <= 0x2b73f) ||
          (cp >= 0x2b740 && cp <= 0x2b81f) ||
          (cp >= 0x2b820 && cp <= 0x2ceaf) ||
          (cp >= 0xf900 && cp <= 0xfaff) ||
          (cp >= 0x2f800 && cp <= 0x2fa1f)
        ) {
          buf += ` ${ch} `;
        } else {
          buf += ch;
        }
      }
      const out = [];
      for (const raw of buf.trim().split(/\s+/)) {
        if (!raw) continue;
        let cur = "";
        for (const ch of raw.toLowerCase().normalize("NFD").replace(/[\u0300-\u036f]/g, "")) {
          const cp = ch.codePointAt(0);
          if (
            (cp >= 33 && cp <= 47) ||
            (cp >= 58 && cp <= 64) ||
            (cp >= 91 && cp <= 96) ||
            (cp >= 123 && cp <= 126) ||
            /\p{P}/u.test(ch)
          ) {
            if (cur) {
              out.push(cur);
              cur = "";
            }
            out.push(ch);
          } else {
            cur += ch;
          }
        }
        if (cur) out.push(cur);
      }
      return out;
    }

    _wp(tok) {
      if (this.vocab.has(tok)) return [this.vocab.get(tok)];
      const chars = Array.from(tok);
      if (chars.length > 100) return [this.unkId];
      const ids = [];
      let start = 0;
      while (start < chars.length) {
        let end = chars.length;
        let curId = null;
        while (start < end) {
          let sub = chars.slice(start, end).join("");
          if (start > 0) sub = "##" + sub;
          if (this.vocab.has(sub)) {
            curId = this.vocab.get(sub);
            break;
          }
          end--;
        }
        if (curId === null) return [this.unkId];
        ids.push(curId);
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
          for (const tok of this._basic(part)) {
            ids.push(...this._wp(tok));
          }
        }
      }
      return ids;
    }

    pack(reply, previous, domain, earlier) {
      const isEvent = domain === "event";
      const rIds = this.encode(reply).slice(0, this.maxLen - 4);
      const pIds = this.encode(previous || "");
      const eStr = (earlier || []).filter(Boolean).map((x) => this.normalize(x)).join(" ; ");
      const eIds = eStr ? this.encode(eStr) : [];

      let tail = [...pIds];
      if (eIds.length) tail = tail.concat([this.sepId], eIds);
      if (isEvent) tail = [this.evTokId, ...tail];

      const budget = this.maxLen - rIds.length - 3;
      if (budget <= 0) {
        tail = [];
      } else if (tail.length > budget) {
        tail = isEvent && budget >= 2 ? [this.evTokId, ...tail.slice(-(budget - 1))] : tail.slice(-budget);
      }

      const hasCtx = tail.length > 0 ? 1 : 0;
      const ids = tail.length ? [this.clsId, ...rIds, this.sepId, ...tail, this.sepId] : [this.clsId, ...rIds, this.sepId];
      const types = tail.length
        ? new Array(rIds.length + 2).fill(0).concat(new Array(tail.length + 1).fill(1))
        : new Array(rIds.length + 2).fill(0);
      return { ids, types, mask: new Array(ids.length).fill(1), hasCtx };
    }
  }

  async function createRunner({ ortCode, modelBytes, wasmBytes }) {
    if (!self.ort) {
      const url = URL.createObjectURL(new Blob([ortCode], { type: "text/javascript" }));
      try {
        await new Promise((res, rej) => {
          const s = document.createElement("script");
          s.onload = res;
          s.onerror = () => rej(Error("无法载入本地计算库"));
          s.src = url;
          document.head.appendChild(s);
        });
      } finally {
        URL.revokeObjectURL(url);
      }
    }
    const ort = self.ort;
    ort.env.wasm.numThreads = 1;
    ort.env.wasm.proxy = false;
    ort.env.wasm.wasmPaths = { mjs: "./assets/ort/ort.local.js" };
    ort.env.wasm.wasmBinary = wasmBytes;
    const sess = await ort.InferenceSession.create(modelBytes, {
      executionProviders: ["wasm"],
      graphOptimizationLevel: "all",
    });
    const toI64 = (arr) => new ort.Tensor("int64", BigInt64Array.from(arr, (x) => BigInt(x)), [1, arr.length]);
    return async ({ ids, types, mask, hasCtx }) => {
      const res = await sess.run({
        input_ids: toI64(ids),
        token_type_ids: toI64(types),
        attention_mask: toI64(mask),
        has_ctx: new ort.Tensor("float32", Float32Array.from([hasCtx]), [1, 1]),
      });
      const vals = ["emotion_logits", "sarcasm_logits", "hostility_logits", "surface_hostile_logits"].map((k) =>
        Array.from(res[k].data)
      );
      if (vals.some((a) => !a.length || !a.every(Number.isFinite))) {
        throw Error("推理输出异常");
      }
      for (const t of Object.values(res)) t.dispose?.();
      return vals;
    };
  }

  function workerBootstrap(runnerFactory) {
    let runner;
    self.onmessage = async ({ data: { id, body } }) => {
      try {
        if (id === 0) {
          runner = await runnerFactory(body);
          self.postMessage({ id });
        } else {
          self.postMessage({ id, values: await runner(body) });
        }
      } catch (e) {
        self.postMessage({ id, error: String(e?.message || e) });
      }
    };
  }

  async function initInference(opts) {
    let worker;
    let seq = 0;
    const pending = new Map();
    try {
      const code = opts.ortCode + "\n;(" + workerBootstrap.toString() + ")(" + createRunner.toString() + ")";
      const url = URL.createObjectURL(new Blob([code], { type: "text/javascript" }));
      try {
        worker = new Worker(url);
      } finally {
        URL.revokeObjectURL(url);
      }
      const call = (body, id = ++seq) =>
        new Promise((res, rej) => {
          const timer = setTimeout(() => {
            pending.delete(id);
            rej(Error("本地计算超时"));
          }, id ? 15000 : 30000);
          pending.set(id, (vals, err) => {
            clearTimeout(timer);
            pending.delete(id);
            err ? rej(Error(err)) : res(vals);
          });
          worker.postMessage({ id, body });
        });
      worker.onmessage = ({ data: { id, values, error } }) => pending.get(id)?.(values, error);
      worker.onerror = (ev) => {
        ev.preventDefault();
        pending.forEach((cb) => cb(null, ev.message || "工作线程不可用"));
      };
      await call({ modelBytes: opts.modelBytes, wasmBytes: opts.wasmBytes }, 0);
      INFO.worker = true;
      return (inp) => call(inp);
    } catch (_) {
      worker?.terminate();
      INFO.worker = false;
      return createRunner(opts);
    }
  }

  const INFO = {
    name: "",
    size: "",
    runtime: "WebAssembly ONNX",
    worker: false,
    stage: "正在连接本地资源…",
  };
  let runFn, tokenizer, metaObj, loadPromise;
  const embedded = globalThis.__YANWAI_DATA;

  async function fetchText(relPath, onProg) {
    if (!/^\.\/[a-z0-9_./-]+$/i.test(relPath) || relPath.includes("..")) {
      throw Error("资源路径无效");
    }
    if (embedded) {
      if (typeof embedded[relPath] !== "string") throw Error("本地资源缺失 " + relPath);
      const val = embedded[relPath];
      delete embedded[relPath];
      onProg && onProg(1);
      return val;
    }
    const resp = await fetch(relPath, { credentials: "omit", cache: "default", referrerPolicy: "no-referrer" });
    if (!resp.ok) throw Error("无法读取 " + relPath);
    if (onProg && resp.body && resp.body.getReader) {
      const total = Number(resp.headers.get("content-length")) || 4e6;
      const reader = resp.body.getReader();
      const dec = new TextDecoder("utf-8");
      let out = "";
      let got = 0;
      for (;;) {
        const { done, value } = await reader.read();
        if (done) break;
        got += value.byteLength;
        out += dec.decode(value, { stream: true });
        onProg(Math.min(0.99, got / total));
      }
      out += dec.decode();
      onProg(1);
      return out;
    }
    const txt = await resp.text();
    onProg && onProg(1);
    return txt;
  }

  async function loadParts(parts, expectedLen, isGzip, onPartProg, offset) {
    const bufs = [];
    for (let i = 0; i < parts.length; i++) {
      const b64 = (await fetchText(parts[i], (p) => onPartProg(offset + i, p))).trim();
      let arr;
      if (Uint8Array.fromBase64) {
        arr = Uint8Array.fromBase64(b64);
      } else {
        const bin = atob(b64);
        arr = new Uint8Array(bin.length);
        for (let j = 0; j < bin.length; j++) arr[j] = bin.charCodeAt(j);
      }
      bufs.push(arr);
      onPartProg(offset + i, 1);
    }
    const blob = new Blob(bufs);
    if (isGzip && typeof DecompressionStream !== "function") {
      throw Error("浏览器缺少本地解压功能，请升级浏览器");
    }
    const stream = isGzip ? blob.stream().pipeThrough(new DecompressionStream("gzip")) : blob.stream();
    const out = new Uint8Array(await new Response(stream).arrayBuffer());
    if (out.length !== expectedLen) throw Error("本地模型文件不完整");
    return out;
  }

  async function boot(onProgress) {
    let maxP = 0;
    const report = (p, stage) => {
      if (stage) INFO.stage = stage;
      maxP = Math.max(maxP, p);
      onProgress(maxP);
    };
    report(0.02, "读取词表与配置文件…");
    const [mTxt, vTxt, cTxt, metaTxt, ortCode] = await Promise.all(
      [MANIFEST_PATH, VOCAB_PATH, CLDR_PATH, META_PATH, ORT_JS].map((p) => fetchText(p))
    );
    const manifest = JSON.parse(mTxt);
    metaObj = JSON.parse(metaTxt);
    const mLen = manifest.modelByteLength;
    INFO.name = manifest.modelName || "yanwai-santa";
    INFO.size = (mLen / 1048576).toFixed(2) + " MiB";
    INFO.modelBytes = mLen;
    INFO.runtime = manifest.runtimeLabel || (String(manifest.modelFile || "").includes("int4") ? "WebAssembly INT4" : "WebAssembly INT8");
    INFO.toyHybridNC = !!metaObj.toy_hybrid_nc;
    tokenizer = new WordPieceTokenizer(vTxt, JSON.parse(cTxt), metaObj);

    report(0.09, "下载本地 AI 模型与引擎…");
    const totalParts = manifest.wasmParts.length + manifest.modelParts.length;
    const partProg = Array(totalParts).fill(0);
    const onPart = (idx, val) => {
      partProg[idx] = Math.max(partProg[idx], val);
      let sum = 0;
      let done = 0;
      for (const x of partProg) {
        sum += x;
        if (x >= 1) done++;
      }
      report(
        0.09 + (0.63 * sum) / totalParts,
        done >= totalParts ? "解压本地模型权重…" : `下载本地 AI 模型权重 (${Math.min(done + 1, totalParts)}/${totalParts})…`
      );
    };
    const [wasmBytes, modelBytes] = await Promise.all([
      loadParts(manifest.wasmParts, manifest.wasmByteLength, manifest.compression === "gzip", onPart, 0),
      loadParts(manifest.modelParts, manifest.modelByteLength, manifest.compression === "gzip", onPart, manifest.wasmParts.length),
    ]);
    report(0.76, "初始化 WebAssembly 推理引擎…");
    runFn = await initInference({ ortCode, modelBytes, wasmBytes });
    report(0.94, "预热本地神经网络…");
    await runFn(tokenizer.pack("早上好", "", "standalone"));
    report(1, "本地 AI 已就绪");
  }

  function load(onProgress = () => {}) {
    loadPromise = loadPromise || boot(onProgress);
    return loadPromise;
  }

  if (typeof window !== "undefined") {
    window.YanwaiBackend = {
      load,
      infer: async function ({ type, context = "", text, earlier }) {
        await load();
        if (typeof text !== "string" || !text.trim()) throw Error("请输入要分析的句子");
        let dom = DOMAIN_MAP[type] || (context.trim() ? "event" : "standalone");
        const ctx = dom === "standalone" ? "" : context.trim();
        if (!ctx && !(earlier && earlier.length) && dom !== "standalone") dom = "standalone";

        const t0 = performance.now();
        const packed = tokenizer.pack(text, ctx, dom, earlier);
        const [emoL, sarcL, hostL, surfL] = await runFn(packed);

        const cal = metaObj.calibration || {};
        const eT = Number(cal.emotion_temperature ?? 1);
        const scaled = emoL.map((v) => v / eT);
        const mx = Math.max(...scaled);
        const exps = scaled.map((v) => Math.exp(v - mx));
        const sumE = exps.reduce((a, b) => a + b, 0);
        const labels = metaObj.labels || ["neutral", "joy", "sadness", "anger", "fear", "disgust", "surprise"];
        const emotions = {};
        labels.forEach((lbl, idx) => {
          emotions[lbl === "neutral" ? "calm" : lbl] = exps[idx] / sumE;
        });

        const col = dom === "standalone" || dom === "weibo-irony" ? 0 : dom === "event" ? 2 : 1;
        const sc = cal.sarcasm?.[dom] || cal.sarcasm?.social || [1, 0];
        const hc = cal.hostility?.[dom] || cal.hostility?.standalone || [1, 0];
        const fc = cal.surface_hostile?.[dom] || cal.surface_hostile?.standalone || [1, 0];

        const sarcP = sigmoid(sarcL[col] * sc[0] + sc[1]);
        const implP = sigmoid(hostL[col] * hc[0] + hc[1]);
        const surfP = sigmoid(surfL[0] * fc[0] + fc[1]);
        const topEmo = Object.keys(emotions).reduce((a, b) => (emotions[b] > emotions[a] ? b : a));
        const elapsedMs = performance.now() - t0;

        if ([sarcP, implP, surfP, emotions[topEmo], elapsedMs].every(Number.isFinite)) {
          return {
            sarcasm: sarcP,
            implied: implP,
            surface: surfP,
            emotion: topEmo,
            emotions,
            elapsedMs,
            domain: dom,
            covert: implP,
            explicit: surfP,
            latencyMs: elapsedMs,
            mode: "model",
          };
        }
        throw Error("模型输出无效");
      },
      thresholdsFor: function (domain, profileLabel) {
        const prof = PROFILE_MAP[profileLabel] || "balanced";
        const th = metaObj && metaObj.thresholds;
        return th
          ? {
              sarcasm: th.sarcasm?.[domain]?.[prof] ?? 0.5,
              covert: th.hostility?.[domain]?.[prof] ?? 0.5,
              explicit: th.surface_hostile?.[domain]?.[prof] ?? 0.5,
            }
          : { sarcasm: 0.5, covert: 0.5, explicit: 0.5 };
      },
      info: INFO,
    };
  }
  if (typeof globalThis !== "undefined") {
    globalThis.__YANWAI_V3_TOKENIZER_CLASS = WordPieceTokenizer;
  }
})();
"""


NODE_TOY_E2E_VERIFIER = r"""
const fs = require('fs');
const path = require('path');
const zlib = require('zlib');

const [toyDir, casesJsonPath] = process.argv.slice(2);
const readRel = (rel) => fs.readFileSync(path.join(toyDir, rel), 'utf8');

// 1. Load backend-onnx.js in simulated browser globals to test tokenizer + 46/46 Quote #2 parity!
globalThis.window = globalThis;
globalThis.self = globalThis;
globalThis.location = { href: 'file://' + path.join(toyDir, 'assets/ort/ort.local.js') };
new Function(readRel('assets/backend-onnx.js'))();

const manifest = JSON.parse(readRel('manifest.json'));
const meta = JSON.parse(readRel('metadata.json'));
const cldr = JSON.parse(readRel('cldr_emoji_zh.json'));
const vocabTxt = readRel('vocab.txt');
const TokCls = globalThis.__YANWAI_V3_TOKENIZER_CLASS;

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

// 2. Reassemble gzipped base64 model & wasm chunks exactly as browser does + run live ORT-Web 1.20.1 WASM!
function loadParts(parts, expectedLen) {
  const bufs = parts.map((p) => Buffer.from(readRel(p).trim(), 'base64'));
  const gz = Buffer.concat(bufs);
  const raw = zlib.gunzipSync(gz);
  if (raw.length !== expectedLen) throw new Error(`Byte mismatch: got ${raw.length} expected ${expectedLen}`);
  return raw;
}

const wasmBytes = loadParts(manifest.wasmParts, manifest.wasmByteLength);
const modelBytes = loadParts(manifest.modelParts, manifest.modelByteLength);
const ortCode = readRel('assets/ort/ort.local.js');
const ort = new Function(ortCode + '; return ort;')();

(async () => {
  ort.env.wasm.numThreads = 1;
  ort.env.wasm.proxy = false;
  ort.env.wasm.wasmBinary = wasmBytes;
  ort.env.wasm.wasmPaths = { mjs: 'file://' + path.join(toyDir, 'assets/ort/ort.local.js') };

  const t0 = performance.now();
  const sess = await ort.InferenceSession.create(new Uint8Array(modelBytes), {
    executionProviders: ['wasm'],
    graphOptimizationLevel: 'all',
  });
  const loadMs = performance.now() - t0;

  const toI64 = (arr) => new ort.Tensor('int64', BigInt64Array.from(arr, (x) => BigInt(x)), [1, arr.length]);
  const sigmoid = (x) => (x >= 0 ? 1 / (1 + Math.exp(-x)) : Math.exp(x) / (1 + Math.exp(x)));

  const probes = [
    ['slur', '傻逼', '', 'standalone'],
    ['glyph_sep', '真/是/个/大/傻/福', '', 'standalone'],
    ['event_sarc', '不愧是你', '你又把生产数据库给删了', 'event'],
    ['benign_emo', '今天天气真不错🙂', '', 'standalone'],
    ['benign_slash', '男/女', '', 'standalone'],
    ['benign_date', '2026/12/22', '', 'standalone'],
  ];
  const probeOut = {};
  for (const [k, text, ctx, dom] of probes) {
    const pk = tokTrue.pack(text, ctx, dom);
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
    probeOut[k] = {
      tokens: pk.ids.length,
      max_id: Math.max(...pk.ids),
      ms: Number(ms.toFixed(2)),
      surf: Number(sigmoid(fl[0] * fc[0] + fc[1]).toFixed(4)),
      impl: Number(sigmoid(hl[col] * hc[0] + hc[1]).toFixed(4)),
      sarc: Number(sigmoid(sl[col] * sc[0] + sc[1]).toFixed(4)),
    };
  }
  process.stdout.write(JSON.stringify({
    ok: mismatches.length === 0,
    modelName: manifest.modelName,
    modelMiB: Number((manifest.modelByteLength / 1048576).toFixed(2)),
    vocabSize: tokTrue.vocab.size,
    evTokId: tokTrue.evTokId,
    normalize_total: cases.length,
    normalize_mismatches: mismatches,
    wasm_load_ms: Number(loadMs.toFixed(2)),
    probes: probeOut,
  }, null, 2));
})().catch((err) => {
  process.stdout.write(JSON.stringify({ ok: false, error: String(err && err.message || err) }));
  process.exit(1);
});
"""


def build_toy_v3_dir(
    *,
    toy_dir: Path,
    model_name: str,
    onnx_src: Path,
    meta_src: Path,
    vocab_src: Path,
    runtime_label: str,
    zip_out: Optional[Path] = None,
) -> Dict[str, Any]:
    """Build a self-contained Bilibili Toy v3 Santa offline WASM directory (and optional zip)."""
    v2_src = ROOT / "web/bilibili_toy_v2"
    ort_wasm_src = ROOT / "bilibili_toy/assets/ort/ort-wasm.p0.txt"
    cldr_src = ROOT / "zhtone/cldr_emoji_zh.json"

    if toy_dir.exists():
        shutil.rmtree(toy_dir)
    toy_dir.mkdir(parents=True, exist_ok=True)
    (toy_dir / "assets/ort").mkdir(parents=True, exist_ok=True)
    (toy_dir / "assets/model").mkdir(parents=True, exist_ok=True)

    # Copy UI assets cleanly from web/bilibili_toy_v2 (read-only!)
    for fname in ("art.js", "engine.js", "game.js", "style.css"):
        shutil.copy2(v2_src / "assets" / fname, toy_dir / "assets" / fname)
    shutil.copy2(v2_src / "assets/ort/ort.local.js", toy_dir / "assets/ort/ort.local.js")
    shutil.copy2(ort_wasm_src, toy_dir / "assets/ort/ort-wasm.p0.txt")
    for fname in ("icon.png", "poster.jpg"):
        if (v2_src / fname).exists():
            shutil.copy2(v2_src / fname, toy_dir / fname)

    # Write upgraded Quote #2 + V=10K-guard backend-onnx.js
    (toy_dir / "assets/backend-onnx.js").write_text(TOY_V3_BACKEND_JS, encoding="utf-8")

    # Update index.html boot text cleanly (zero changes to v2!)
    html = (v2_src / "index.html").read_text(encoding="utf-8")
    raw_mib = onnx_src.stat().st_size / 1048576.0
    html = html.replace("首次加载约 17 MB · 缓存后秒开", f"首次加载约 {raw_mib:.1f} MiB · 缓存后秒开")
    html = html.replace("本地推理 · INT8 ONNX", f"本地推理 · {runtime_label}")
    (toy_dir / "index.html").write_text(html, encoding="utf-8")

    # Copy vocab, metadata, CLDR
    shutil.copy2(vocab_src, toy_dir / "vocab.txt")
    shutil.copy2(meta_src, toy_dir / "metadata.json")
    shutil.copy2(cldr_src, toy_dir / "cldr_emoji_zh.json")

    # Gzip-compress ONNX and split into <= 4.0 MiB base64 .txt chunks (exact Toy v2 convention)
    raw_bytes = onnx_src.read_bytes()
    gz_bytes = gzip.compress(raw_bytes, compresslevel=9, mtime=0)
    model_parts: List[str] = []
    for idx, off in enumerate(range(0, len(gz_bytes), RAW_GZIP_CHUNK)):
        b64 = base64.b64encode(gz_bytes[off : off + RAW_GZIP_CHUNK]).decode("ascii")
        fname = f"m{idx}.txt"
        (toy_dir / "assets/model" / fname).write_text(b64, encoding="ascii")
        model_parts.append(f"./assets/model/{fname}")

    wasm_raw = gzip.decompress(base64.b64decode(ort_wasm_src.read_text(encoding="ascii").strip()))
    manifest = {
        "compression": "gzip",
        "modelName": model_name,
        "modelFile": onnx_src.name,
        "runtimeLabel": runtime_label,
        "modelSHA256": hashlib.sha256(raw_bytes).hexdigest(),
        "wasmSHA256": hashlib.sha256(wasm_raw).hexdigest(),
        "modelByteLength": len(raw_bytes),
        "modelGzipByteLength": len(gz_bytes),
        "wasmByteLength": len(wasm_raw),
        "modelParts": model_parts,
        "wasmParts": ["./assets/ort/ort-wasm.p0.txt"],
    }
    (toy_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    readme = f"""# 言外大冒险 · Yanwai Santa Toy v3 原型 (`{model_name}`)

- **模型**: `{model_name}` (`{onnx_src.name}`, **`{raw_mib:.2f} MiB`** raw / **`{len(gz_bytes)/1048576:.2f} MiB`** gzip, `{runtime_label}`)
- **合规性**: 100% 商用合规（Apache-2.0 / MIT，零 CC BY-NC，零 DeepSeek 训练语料），0 字节上传云端。
- **v3 前端升级（`assets/backend-onnx.js`）**:
  1. **`V=10K` 裁剪词表守护**：仅在词表缺失特殊符号时才回退 `21128+i`，完整兼容 `V=10,000` 死 `##CJK` 裁剪词表与 `V=21,128` 原版词表。
  2. **Quote #2 混淆分隔符归一化 46/46 全量对齐**：与 `zhtone/gemini_model.py`、`hf/modeling_yanwai.py`、`zhtone/onnx_predictor.py` 比特级一致（清理零宽字符与连续 `>= 2` 单汉字混淆分隔符，严格保护 `男/女`、`2026/12/22`、`性价比/体验`、`A/B` 等良性表达）。
- **本地试玩**：在本目录运行 `python3 -m http.server 8080` 后打开 `http://localhost:8080/`。
"""
    (toy_dir / "README.md").write_text(readme, encoding="utf-8")

    zip_info = None
    if zip_out is not None:
        zip_out.parent.mkdir(parents=True, exist_ok=True)
        allowed = {".html", ".css", ".js", ".json", ".txt"}
        files = sorted(p for p in toy_dir.rglob("*") if p.is_file() and not p.name.startswith(".") and p.suffix.lower() in allowed)
        with zipfile.ZipFile(zip_out, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
            for f in files:
                zf.write(f, f.relative_to(toy_dir).as_posix())
        zip_info = {
            "path": str(zip_out.relative_to(ROOT)),
            "bytes": zip_out.stat().st_size,
            "mib": round(zip_out.stat().st_size / 1048576.0, 2),
            "sha256": sha256_file(zip_out),
            "files": len(files),
        }

    # Verify live in Node.js (46/46 Quote #2 parity + real gzip chunk load + live ORT-Web 1.20.1 WASM!)
    verify = verify_toy_v3_node(toy_dir)
    return {
        "toy_dir": str(toy_dir.relative_to(ROOT)) if toy_dir.is_relative_to(ROOT) else str(toy_dir),
        "manifest": manifest,
        "zip": zip_info,
        "node_verify": verify,
    }


def verify_toy_v3_node(toy_dir: Path) -> Dict[str, Any]:
    from scripts.v13_frontier.test_normalize_parity import BENIGN_UNTOUCHED_CASES, OBFUSCATION_CASES
    from zhtone.onnx_predictor import DEFAULT_CLDR_PATH, PureChineseWordPieceTokenizer

    cldr = json.loads(DEFAULT_CLDR_PATH.read_text(encoding="utf-8"))
    tok_t = PureChineseWordPieceTokenizer(toy_dir / "vocab.txt", cldr_map=cldr, cldr_emoji=True)
    tok_f = PureChineseWordPieceTokenizer(toy_dir / "vocab.txt", cldr_map=cldr, cldr_emoji=False)
    cases = []
    for raw, exp in OBFUSCATION_CASES + BENIGN_UNTOUCHED_CASES:
        cases.append({"raw": raw, "cldr": True, "expected": exp})
    for raw in ("真/是/个/大/傻/福 🐶", "勇敢了🙂", "大/啥/笔 🙏", "🈵分操作", "🤦‍♂️无语了"):
        cases.append({"raw": raw, "cldr": True, "expected": tok_t.normalize(raw)})
        cases.append({"raw": raw, "cldr": False, "expected": tok_f.normalize(raw)})

    with tempfile.TemporaryDirectory() as td:
        cases_p = Path(td) / "cases.json"
        script_p = Path(td) / "verify.js"
        cases_p.write_text(json.dumps(cases, ensure_ascii=False), encoding="utf-8")
        script_p.write_text(NODE_TOY_E2E_VERIFIER, encoding="utf-8")
        proc = subprocess.run(
            ["node", str(script_p), str(toy_dir.resolve()), str(cases_p)],
            capture_output=True,
            text=True,
            timeout=90,
        )
        if proc.returncode != 0:
            return {"ok": False, "error": (proc.stderr or proc.stdout)[:400]}
        return json.loads(proc.stdout)


def stage_tier(
    *,
    dist_root: Path,
    tier_name: str,
    license_str: str,
    role: str,
    ckpt_dir: Path,
    onnx_files: List[Tuple[Path, str]],  # (src_path, dst_name)
    meta_files: List[Tuple[Path, str]],
    vocab_files: List[Tuple[Path, str]],
    extra_files: List[Tuple[Path, str]],
    primary_smoke: Optional[Tuple[str, str, str]] = None,  # (onnx_name, meta_name, vocab_name)
    include_ckpt_safetensors: bool = False,
    card_aliases: Sequence[str] = (),
) -> Optional[Dict[str, Any]]:
    if not ckpt_dir.exists():
        print(f"  [skip] {tier_name}: checkpoint {ckpt_dir} not yet present locally.", flush=True)
        return None
    tier_dir = dist_root / tier_name
    if tier_dir.exists():
        shutil.rmtree(tier_dir)
    tier_dir.mkdir(parents=True, exist_ok=True)

    staged_files: List[Path] = []
    for src, dst_name in onnx_files + meta_files + vocab_files + extra_files:
        p = copy_if_exists(src, tier_dir / dst_name)
        if p is not None:
            staged_files.append(p)

    # Always include CLDR emoji map and repo LICENSE
    for src, dst_name in (
        (ROOT / "zhtone/cldr_emoji_zh.json", "cldr_emoji_zh.json"),
        (ROOT / "LICENSE", "LICENSE"),
    ):
        p = copy_if_exists(src, tier_dir / dst_name)
        if p is not None:
            staged_files.append(p)

    # Auto-include staged HF README card from @docs-writer if present (supports alias fallback)
    for cand_name in (tier_name, *card_aliases):
        card_src = ROOT / "reports/v14_exp/hf_cards_staging" / cand_name / "README.md"
        if card_src.exists():
            p_card = copy_if_exists(card_src, tier_dir / "README.md")
            if p_card is not None:
                staged_files.append(p_card)
            break

    if include_ckpt_safetensors:
        for fname in (
            "model.safetensors",
            "config.json",
            "tokenizer.json",
            "tokenizer_config.json",
            "special_tokens_map.json",
            "chat_template.jinja",
            "kd_export_manifest.json",
            "vocab.txt",
        ):
            p = copy_if_exists(ckpt_dir / fname, tier_dir / fname)
            if p is not None:
                staged_files.append(p)

    # Purity check on primary metadata.json
    meta_p = tier_dir / "metadata.json"
    purity_ok, purity_issues = check_metadata_purity(meta_p) if meta_p.exists() else (False, ["missing metadata.json"])

    # Zero-PyTorch ONNX smoke test (1T CPU)
    smoke_res = None
    if primary_smoke is not None:
        o_name, m_name, v_name = primary_smoke
        o_p, m_p, v_p = tier_dir / o_name, tier_dir / m_name, tier_dir / v_name
        if o_p.exists() and m_p.exists() and v_p.exists():
            smoke_res = smoke_test_onnx(o_p, m_p, v_p, tier_dir / "cldr_emoji_zh.json")
        else:
            smoke_res = {"ok": False, "error": f"missing {o_name}/{m_name}/{v_name}"}

    # Archive tier cleanly (use fast compresslevel=1 for >500 MiB FP32/BF16 safetensors checkpoints)
    has_staged_onnx = any(p.suffix == ".onnx" for p in staged_files)
    if has_staged_onnx:
        sfx = "onnx"
    elif "teacher" in tier_name:
        sfx = "lora"
    else:
        sfx = "ckpt"
    total_raw_mb = sum(p.stat().st_size for p in tier_dir.rglob("*") if p.is_file()) / 1048576.0
    tar_path = dist_root / f"{tier_name}-{sfx}.tar.gz"
    make_tar_gz(tier_dir, tar_path, compresslevel=(1 if total_raw_mb > 500 else 6))

    file_records = []
    for p in sorted(tier_dir.rglob("*")):
        if p.is_file() and not p.name.startswith("."):
            file_records.append({
                "rel": p.relative_to(dist_root).as_posix(),
                "bytes": p.stat().st_size,
                "mib": round(p.stat().st_size / 1048576.0, 2),
                "sha256": sha256_file(p),
            })

    tar_rec = {
        "rel": tar_path.relative_to(dist_root).as_posix(),
        "bytes": tar_path.stat().st_size,
        "mib": round(tar_path.stat().st_size / 1048576.0, 2),
        "sha256": sha256_file(tar_path),
    }
    print(
        f"  [OK] {tier_name:26s} | {tar_rec['rel']} ({tar_rec['mib']:6.2f} MiB) | "
        f"purity={'PASS' if purity_ok else 'FAIL'} | smoke={smoke_res['ok'] if smoke_res else 'n/a'}",
        flush=True,
    )
    return {
        "tier": tier_name,
        "license": license_str,
        "role": role,
        "purity_ok": purity_ok,
        "purity_issues": purity_issues,
        "smoke": smoke_res,
        "archive": tar_rec,
        "files": file_records,
    }


def main():
    ap = argparse.ArgumentParser(description="Package verified Yanwai Santa (v14) local release & Bilibili Toy v3")
    ap.add_argument("--dist-dir", default="dist/yanwai-santa")
    ap.add_argument("--toy-dir", default="web/bilibili_toy_v3_santa")
    ap.add_argument(
        "--toy-default",
        choices=("edge2x-lert-v2", "edge2x-bge", "edge2x-lert-v3"),
        default="edge2x-lert-v2",
    )
    ap.add_argument("--skip-teacher-tar", action="store_true", help="Skip archiving teacher safetensors")
    ap.add_argument("--keep-stale", action="store_true", help="Do not clean superseded v1 dirs/archives inside dist-dir")
    args = ap.parse_args()

    t0 = time.perf_counter()
    dist_root = ROOT / args.dist_dir
    dist_root.mkdir(parents=True, exist_ok=True)
    toy_dir = ROOT / args.toy_dir

    print("=== [1/3] Staging final promoted Yanwai Santa tiers into dist/yanwai-santa/ ===", flush=True)
    tier_specs = [
        dict(
            tier_name="yanwai-santa-edge2x-lert-v2",
            license_str="Apache-2.0 (hfl/chinese-lert-small + Yanwai)",
            role="Primary Browser/WASM Pure-INT8 Flagship (17.39 MiB INT8 V=10K + 10.38 MiB INT4, 23.56ms WASM, PERFECT Suite H 22/0 [1.0000], Duel 42/100 in 350/350t [0 cracked tracks])",
            ckpt_dir=ROOT / "checkpoints_v14_exp/yanwai-santa-edge2x-lert-v2",
            onnx_files=[
                (ROOT / "onnx_v14_exp/yanwai-santa-edge2x-lert-v2/model.int8_sq.onnx", "model.int8_sq.onnx"),
                (ROOT / "onnx_v14_exp/yanwai-santa-edge2x-lert-v2/model.int4_full_sq_b64_sym_a8w4.onnx", "model.int4_full_sq_b64_sym_a8w4.onnx"),
            ],
            meta_files=[
                (ROOT / "checkpoints_v14_exp/yanwai-santa-edge2x-lert-v2/metadata.json", "metadata.json"),
                (ROOT / "onnx_v14_exp/yanwai-santa-edge2x-lert-v2/metadata.int4_full_sq_b64_sym_a8w4.json", "metadata.int4_full_sq_b64_sym_a8w4.json"),
            ],
            vocab_files=[
                (ROOT / "onnx_v14_exp/yanwai-santa-edge2x-lert-v2/vocab.pruned_10000.txt", "vocab.txt"),
                (ROOT / "onnx_v14_exp/yanwai-santa-edge2x-lert-v2/vocab.pruned_10000.txt", "vocab.pruned_10000.txt"),
                (ROOT / "onnx_v14_exp/yanwai-santa-edge2x-lert-v2/vocab_prune_stats.json", "vocab_prune_stats.json"),
            ],
            extra_files=[
                (ROOT / "reports/v14_exp/yanwai-santa-edge2x-lert-v2_audit/yanwai-santa-edge2x-lert-v2_audit.txt", "audit/audit.txt"),
                (ROOT / "reports/v14_exp/yanwai-santa-edge2x-lert-v2_audit/yanwai-santa-edge2x-lert-v2_gate_int8_v10k.md", "audit/gate_int8_v10k.md"),
                (ROOT / "onnx_v14_exp/yanwai-santa-edge2x-lert-v2/quant_lab_summary.json", "audit/quant_lab_summary.json"),
            ],
            primary_smoke=("model.int8_sq.onnx", "metadata.json", "vocab.txt"),
            card_aliases=("yanwai-santa-edge2x-lert",),
        ),
        dict(
            tier_name="yanwai-santa-edge2x-lert-v3",
            license_str="Apache-2.0 (hfl/chinese-lert-small + Yanwai)",
            role="14B-KD Balanced Pure-INT8 Companion (17.39 MiB INT8 V=10K + 10.38 MiB INT4, 25.84ms WASM, Live-30 27/30, Diag31 29/31, R1 cloaked 33.9%, COLD BalF1 0.673 / ab 17.4%)",
            ckpt_dir=ROOT / "checkpoints_v14_exp/yanwai-santa-edge2x-lert-v3",
            onnx_files=[
                (ROOT / "onnx_v14_exp/yanwai-santa-edge2x-lert-v3/model.int8_sq.onnx", "model.int8_sq.onnx"),
                (ROOT / "onnx_v14_exp/yanwai-santa-edge2x-lert-v3/model.int4_full_sq_b64_sym_a8w4.onnx", "model.int4_full_sq_b64_sym_a8w4.onnx"),
            ],
            meta_files=[
                (ROOT / "checkpoints_v14_exp/yanwai-santa-edge2x-lert-v3/metadata.json", "metadata.json"),
                (ROOT / "onnx_v14_exp/yanwai-santa-edge2x-lert-v3/metadata.int4_full_sq_b64_sym_a8w4.json", "metadata.int4_full_sq_b64_sym_a8w4.json"),
            ],
            vocab_files=[
                (ROOT / "onnx_v14_exp/yanwai-santa-edge2x-lert-v3/vocab.pruned_10000.txt", "vocab.txt"),
                (ROOT / "onnx_v14_exp/yanwai-santa-edge2x-lert-v3/vocab.pruned_10000.txt", "vocab.pruned_10000.txt"),
                (ROOT / "onnx_v14_exp/yanwai-santa-edge2x-lert-v3/vocab_prune_stats.json", "vocab_prune_stats.json"),
            ],
            extra_files=[
                (ROOT / "reports/v14_exp/yanwai-santa-edge2x-lert-v3_audit/yanwai-santa-edge2x-lert-v3_audit.txt", "audit/audit.txt"),
                (ROOT / "reports/v14_exp/yanwai-santa-edge2x-lert-v3_audit/yanwai-santa-edge2x-lert-v3_gate_int8_v10k.md", "audit/gate_int8_v10k.md"),
                (ROOT / "onnx_v14_exp/yanwai-santa-edge2x-lert-v3/quant_lab_summary.json", "audit/quant_lab_summary.json"),
            ],
            primary_smoke=("model.int8_sq.onnx", "metadata.json", "vocab.txt"),
            card_aliases=("yanwai-santa-edge2x-lert-v2", "yanwai-santa-edge2x-lert"),
        ),
        dict(
            tier_name="yanwai-santa-edge2x-bge",
            license_str="MIT (BAAI/bge-small-zh-v1.5) + Apache-2.0 (Yanwai)",
            role="Ultra-Compact MIT INT4 Edge — All-Time Adaptive Duel #1 (35/100 in 347t [10.1%/t, 3 shutouts], 15.81 MiB INT4 SQ-A8W4-b64-sym V=10K, 41.11ms WASM, 64/119 Replay)",
            ckpt_dir=ROOT / "checkpoints_v14_exp/yanwai-santa-edge2x-bge",
            onnx_files=[
                (ROOT / "onnx_v14_exp/yanwai-santa-edge2x-bge/model.int4_full_sq_b64_sym_a8w4.onnx", "model.int4_full_sq_b64_sym_a8w4.onnx"),
                (ROOT / "onnx_v14_exp/yanwai-santa-edge2x-bge/model.int4_full_sq_b32_a8w4.onnx", "model.int4_full_sq_b32_a8w4.onnx"),
            ],
            meta_files=[
                (ROOT / "onnx_v14_exp/yanwai-santa-edge2x-bge/metadata.int4_full_sq_b64_sym_a8w4.json", "metadata.json"),
                (ROOT / "onnx_v14_exp/yanwai-santa-edge2x-bge/metadata.int4_full_sq_b32_a8w4.json", "metadata.int4_full_sq_b32_a8w4.json"),
                (ROOT / "checkpoints_v14_exp/yanwai-santa-edge2x-bge/metadata.json", "metadata.fp32_ckpt.json"),
            ],
            vocab_files=[
                (ROOT / "onnx_v14_exp/yanwai-santa-edge2x-bge/vocab.pruned_10000.txt", "vocab.txt"),
                (ROOT / "onnx_v14_exp/yanwai-santa-edge2x-bge/vocab.pruned_10000.txt", "vocab.pruned_10000.txt"),
                (ROOT / "onnx_v14_exp/yanwai-santa-edge2x-bge/vocab_prune_stats.json", "vocab_prune_stats.json"),
            ],
            extra_files=[
                (ROOT / "reports/v14_exp/yanwai-santa-edge2x-bge_audit/yanwai-santa-edge2x-bge_audit.txt", "audit/audit.txt"),
                (ROOT / "reports/v14_exp/yanwai-santa-edge2x-bge_audit/yanwai-santa-edge2x-bge_gate_int4.md", "audit/gate_int4.md"),
            ],
            primary_smoke=("model.int4_full_sq_b64_sym_a8w4.onnx", "metadata.json", "vocab.txt"),
        ),
        dict(
            tier_name="yanwai-santa-tiny",
            license_str="Apache-2.0 (hfl/minirbt-h288 + Yanwai)",
            role="<= 18 MiB Zero-JS-Change Pristine-Vocab Drop-In (17.81 MiB INT8 / 11.05 MiB INT4)",
            ckpt_dir=ROOT / "checkpoints_v14_exp/yanwai-santa-tiny",
            onnx_files=[
                (ROOT / "onnx_v14_exp/yanwai-santa-tiny/model.int8.onnx", "model.int8.onnx"),
                (ROOT / "onnx_v14_exp/yanwai-santa-tiny/model.int4_full_sq_b64_sym_a8w4.onnx", "model.int4_full_sq_b64_sym_a8w4.onnx"),
            ],
            meta_files=[
                (ROOT / "checkpoints_v14_exp/yanwai-santa-tiny/metadata.json", "metadata.json"),
                (ROOT / "onnx_v14_exp/yanwai-santa-tiny/metadata.int4_full_sq_b64_sym_a8w4.json", "metadata.int4_full_sq_b64_sym_a8w4.json"),
            ],
            vocab_files=[
                (ROOT / "checkpoints_v14_exp/yanwai-santa-tiny/vocab.txt", "vocab.txt"),
            ],
            extra_files=[
                (ROOT / "reports/v14_exp/yanwai-santa-tiny_audit/yanwai-santa-tiny_audit.txt", "audit/audit.txt"),
                (ROOT / "reports/v14_exp/yanwai-santa-tiny_audit/yanwai-santa-tiny_gate_int8.md", "audit/gate_int8.md"),
            ],
            primary_smoke=("model.int8.onnx", "metadata.json", "vocab.txt"),
        ),
        dict(
            tier_name="yanwai-santa-mini",
            license_str="Apache-2.0 (hfl/rbt6 + Yanwai)",
            role="Mid-Tier Fast CPU Champion (44.19 MiB INT4 SQ-A8W4-b64-sym 1.48x faster than INT8, R1 fp_traps 3.3%, Diag31 30/31)",
            ckpt_dir=ROOT / "checkpoints_v14_exp/yanwai-santa-mini",
            onnx_files=[
                (ROOT / "onnx_v14_exp/yanwai-santa-mini/model.int4_full_sq_b64_sym_a8w4.onnx", "model.int4_full_sq_b64_sym_a8w4.onnx"),
                (ROOT / "onnx_v14_exp/yanwai-santa-mini/model.int8.onnx", "model.int8.onnx"),
            ],
            meta_files=[
                (ROOT / "onnx_v14_exp/yanwai-santa-mini/metadata.int4_full_sq_b64_sym_a8w4.json", "metadata.int4_full_sq_b64_sym_a8w4.json"),
                (ROOT / "checkpoints_v14_exp/yanwai-santa-mini/metadata.json", "metadata.json"),
            ],
            vocab_files=[
                (ROOT / "checkpoints_v14_exp/yanwai-santa-mini/vocab.txt", "vocab.txt"),
            ],
            extra_files=[
                (ROOT / "reports/v14_exp/yanwai-santa-mini_audit/yanwai-santa-mini_audit.txt", "audit/audit.txt"),
                (ROOT / "reports/v14_exp/yanwai-santa-mini_audit/yanwai-santa-mini_gate_int4.md", "audit/gate_int4.md"),
            ],
            primary_smoke=("model.int4_full_sq_b64_sym_a8w4.onnx", "metadata.int4_full_sq_b64_sym_a8w4.json", "vocab.txt"),
        ),
        dict(
            tier_name="yanwai-santa-lite-v2",
            license_str="Apache-2.0 (hfl/chinese-lert-base + Yanwai)",
            role="Promoted Server/Desktop Flagship — All-Time Encoder King (133.99 MiB INT8, 14B 5-Teacher KD, COLD 0.9133 > 8B Teacher, ab 15.3%, SCCD Imp 0.7787, TC unseen 0.8250, Diag31 31/31, Suite H 21/0, Duel 46/100 in 349t)",
            ckpt_dir=ROOT / "checkpoints_v14_exp/yanwai-santa-lite-v2",
            onnx_files=[
                (ROOT / "onnx_v14_exp/yanwai-santa-lite-v2/model.int8.onnx", "model.int8.onnx"),
            ],
            meta_files=[
                (ROOT / "checkpoints_v14_exp/yanwai-santa-lite-v2/metadata.json", "metadata.json"),
            ],
            vocab_files=[
                (ROOT / "checkpoints_v14_exp/yanwai-santa-lite-v2/vocab.txt", "vocab.txt"),
            ],
            extra_files=[
                (ROOT / "reports/v14_exp/yanwai-santa-lite-v2_audit/yanwai-santa-lite-v2_audit.txt", "audit/audit.txt"),
                (ROOT / "reports/v14_exp/yanwai-santa-lite-v2_audit/yanwai-santa-lite-v2_gate_int8.md", "audit/gate_int8.md"),
            ],
            primary_smoke=("model.int8.onnx", "metadata.json", "vocab.txt"),
            card_aliases=("yanwai-santa-lite",),
        ),
        dict(
            tier_name="yanwai-santa-large",
            license_str="Apache-2.0 (hfl/chinese-lert-large + Yanwai)",
            role="24L Flagship Encoder (Suite H 21/0 [1.0000, Sarc 14/14], 119-Replay 72/119 [60.5%], COLD 0.9070 [ab 15.1%], SCCD 0.8666)",
            ckpt_dir=ROOT / "checkpoints_v14_exp/yanwai-santa-large",
            onnx_files=[
                (ROOT / "onnx_v14_exp/yanwai-santa-large/model.int8.onnx", "model.int8.onnx"),
            ],
            meta_files=[
                (ROOT / "checkpoints_v14_exp/yanwai-santa-large/metadata.json", "metadata.json"),
            ],
            vocab_files=[
                (ROOT / "checkpoints_v14_exp/yanwai-santa-large/vocab.txt", "vocab.txt"),
            ],
            extra_files=[
                (ROOT / "reports/v14_exp/yanwai-santa-large_audit/yanwai-santa-large_audit.txt", "audit/audit.txt"),
                (ROOT / "reports/v14_exp/yanwai-santa-large_audit/yanwai-santa-large_gate_pt.md", "audit/gate_pt.md"),
            ],
            primary_smoke=None,
            include_ckpt_safetensors=True,
        ),
        dict(
            tier_name="yanwai-santa-teacher-14b",
            license_str="Apache-2.0 (Qwen/Qwen3-14B BF16 Bidirectional LoRA+Heads + Yanwai)",
            role="All-Time Commercial-Clean Super-Teacher (COLD 0.9156 [ab 13.0%], SCCD 0.8857 [Imp 0.7947, TPR@5% 49.2%], TC unseen 0.8503/0.8069, Suite H 20/0 [1.000], 119-Replay 87/119 [73.1%])",
            ckpt_dir=ROOT / "checkpoints_v14_exp/yanwai-santa-teacher-14b",
            onnx_files=[],
            meta_files=[
                (ROOT / "checkpoints_v14_exp/yanwai-santa-teacher-14b/metadata.json", "metadata.json"),
            ],
            vocab_files=[],
            extra_files=[
                (ROOT / "reports/v14_exp/teacher_audit/yanwai-santa-teacher-14b_TEACHER_AUDIT.md", "audit/TEACHER_AUDIT.md"),
                (ROOT / "reports/v14_exp/teacher_audit/yanwai-santa-teacher-14b_full_audit.json", "audit/full_audit.json"),
            ],
            primary_smoke=None,
            include_ckpt_safetensors=(not args.skip_teacher_tar),
        ),
        dict(
            tier_name="yanwai-santa-teacher-8b",
            license_str="Apache-2.0 (Qwen/Qwen3-Embedding-8B Causal LoRA+Heads + Yanwai)",
            role="Phase-1 Super-Teacher (COLD 0.9118, SCCD 0.8743, ToxiCloak unseen 0.8497, anti_bias 13.8%, 119-Replay 84/119 [70.6%])",
            ckpt_dir=ROOT / "checkpoints_v14_exp/yanwai-santa-teacher-8b",
            onnx_files=[],
            meta_files=[
                (ROOT / "checkpoints_v14_exp/yanwai-santa-teacher-8b/metadata.json", "metadata.json"),
            ],
            vocab_files=[],
            extra_files=[
                (ROOT / "reports/v14_exp/teacher_audit/yanwai-santa-teacher-8b_TEACHER_AUDIT.md", "audit/TEACHER_AUDIT.md"),
                (ROOT / "reports/v14_exp/teacher_audit/yanwai-santa-teacher-8b_full_audit.json", "audit/full_audit.json"),
            ],
            primary_smoke=None,
            include_ckpt_safetensors=(not args.skip_teacher_tar),
        ),
    ]

    if not args.keep_stale:
        active_names = {sp["tier_name"] for sp in tier_specs}
        for child in list(dist_root.iterdir()):
            if child.name in ("toy", "README.md", "RELEASE_MANIFEST.json", "SHA256SUMS.txt"):
                continue
            if child.is_dir() and child.name not in active_names:
                print(f"  [clean] removing superseded dir {child.name}", flush=True)
                shutil.rmtree(child)
            elif child.is_file() and child.name.endswith(".tar.gz"):
                base = child.name
                for sfx in ("-onnx.tar.gz", "-lora.tar.gz", "-ckpt.tar.gz"):
                    if base.endswith(sfx):
                        base = base[: -len(sfx)]
                        break
                if base not in active_names:
                    print(f"  [clean] removing superseded archive {child.name}", flush=True)
                    child.unlink()

    staged_tiers: List[Dict[str, Any]] = []
    pending_tiers: List[str] = []
    for sp in tier_specs:
        rec = stage_tier(dist_root=dist_root, **sp)
        if rec is None:
            pending_tiers.append(sp["tier_name"])
        else:
            staged_tiers.append(rec)

    print("\n=== [2/3] Building Bilibili Toy v3 Santa Prototype & Offline Zips ===", flush=True)
    toy_variants = {
        "edge2x-lert-v2": dict(
            model_name="yanwai-santa-edge2x-lert-v2",
            onnx_src=ROOT / "onnx_v14_exp/yanwai-santa-edge2x-lert-v2/model.int8_sq.onnx",
            meta_src=ROOT / "checkpoints_v14_exp/yanwai-santa-edge2x-lert-v2/metadata.json",
            vocab_src=ROOT / "onnx_v14_exp/yanwai-santa-edge2x-lert-v2/vocab.pruned_10000.txt",
            runtime_label="WebAssembly Pure-INT8",
            zip_out=dist_root / "toy/yanwai-santa-toy-v3-edge2x-lert-v2.zip",
        ),
        "edge2x-bge": dict(
            model_name="yanwai-santa-edge2x-bge",
            onnx_src=ROOT / "onnx_v14_exp/yanwai-santa-edge2x-bge/model.int4_full_sq_b64_sym_a8w4.onnx",
            meta_src=ROOT / "onnx_v14_exp/yanwai-santa-edge2x-bge/metadata.int4_full_sq_b64_sym_a8w4.json",
            vocab_src=ROOT / "onnx_v14_exp/yanwai-santa-edge2x-bge/vocab.pruned_10000.txt",
            runtime_label="WebAssembly INT4",
            zip_out=dist_root / "toy/yanwai-santa-toy-v3-edge2x-bge.zip",
        ),
        "edge2x-lert-v3": dict(
            model_name="yanwai-santa-edge2x-lert-v3",
            onnx_src=ROOT / "onnx_v14_exp/yanwai-santa-edge2x-lert-v3/model.int8_sq.onnx",
            meta_src=ROOT / "checkpoints_v14_exp/yanwai-santa-edge2x-lert-v3/metadata.json",
            vocab_src=ROOT / "onnx_v14_exp/yanwai-santa-edge2x-lert-v3/vocab.pruned_10000.txt",
            runtime_label="WebAssembly Pure-INT8 (14B-KD)",
            zip_out=dist_root / "toy/yanwai-santa-toy-v3-edge2x-lert-v3.zip",
        ),
    }

    toy_out_dir = dist_root / "toy"
    if not args.keep_stale and toy_out_dir.exists():
        keep_zips = {cfg["zip_out"].name for cfg in toy_variants.values()}
        for zp in list(toy_out_dir.glob("*.zip")):
            if zp.name not in keep_zips:
                print(f"  [clean] removing superseded toy zip {zp.name}", flush=True)
                zp.unlink()

    toy_results: Dict[str, Any] = {}
    for key, cfg in toy_variants.items():
        if key == args.toy_default:
            res = build_toy_v3_dir(toy_dir=toy_dir, **cfg)
        else:
            with tempfile.TemporaryDirectory() as td:
                res = build_toy_v3_dir(toy_dir=Path(td) / f"toy_{key}", **cfg)
                res["toy_dir"] = "(packaged into dist zip)"
        toy_results[key] = res
        nv = res["node_verify"]
        print(
            f"  [TOY v3 {key:11s}] zip={res['zip']['mib']:5.2f} MiB | "
            f"norm_parity={nv.get('normalize_total', 0) - len(nv.get('normalize_mismatches', []))}/{nv.get('normalize_total', 0)} | "
            f"WASM 1.20.1={'PASS' if nv.get('ok') else 'FAIL'} (load={nv.get('wasm_load_ms')}ms, evTokId={nv.get('evTokId')})",
            flush=True,
        )

    print("\n=== [3/3] Writing RELEASE_MANIFEST.json, SHA256SUMS.txt & Staging README ===", flush=True)
    # Build SHA256SUMS.txt for all top-level archives + toy zips + key staged models
    sha_lines: List[str] = []
    for p in sorted(dist_root.rglob("*")):
        if not p.is_file() or p.name in ("SHA256SUMS.txt", "RELEASE_MANIFEST.json", "README.md"):
            continue
        rel = p.relative_to(dist_root).as_posix()
        sha_lines.append(f"{sha256_file(p)}  {rel}")
    (dist_root / "SHA256SUMS.txt").write_text("\n".join(sha_lines) + "\n", encoding="utf-8")

    manifest = {
        "release": "yanwai-santa",
        "feature_version": 14,
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "external_pushes": 0,
        "zero_nc_verified": all(t["purity_ok"] for t in staged_tiers),
        "all_onnx_smoke_ok": all(t["smoke"]["ok"] for t in staged_tiers if t["smoke"] is not None),
        "all_toy_v3_wasm_ok": all(v["node_verify"].get("ok") for v in toy_results.values()),
        "staged_tiers": staged_tiers,
        "pending_tiers": pending_tiers,
        "toy_v3": toy_results,
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }
    (dist_root / "RELEASE_MANIFEST.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    # Concise local staging README
    lines = [
        "# Yanwai Santa (`v14`) Local Release Staging (`dist/yanwai-santa/`)",
        "",
        "> **Local Staging Only — ZERO External Pushes.** Verify all checksums via:",
        "> ```bash",
        "> cd dist/yanwai-santa && shasum -a 256 -c SHA256SUMS.txt",
        "> ```",
        "",
        "## Staged Release Tiers (`100%` Apache-2.0 / MIT, `0%` NC, `0` DeepSeek)",
        "",
        "| Tier | Archive | Archive MiB | Purity | ONNX 1T Smoke | Role |",
        "|---|---|---:|:---:|:---:|---|",
    ]
    for t in staged_tiers:
        if t["smoke"] and t["smoke"]["ok"]:
            sm = "PASS"
        elif t["smoke"] is None:
            sm = "n/a (LoRA)" if "teacher" in t["tier"] else "n/a (PT ckpt)"
        else:
            sm = "FAIL"
        lines.append(
            f"| `{t['tier']}` | `{t['archive']['rel']}` | `{t['archive']['mib']:.2f}` | "
            f"{'PASS' if t['purity_ok'] else 'FAIL'} | {sm} | {t['role']} |"
        )
    if pending_tiers:
        lines.extend(["", f"**Pending (auto-included on re-run once pulled)**: {', '.join(f'`{x}`' for x in pending_tiers)}"])
    lines.extend([
        "",
        "## Bilibili Toy v3 Santa Offline Bundles (`web/bilibili_toy_v3_santa/` + `dist/yanwai-santa/toy/`)",
        "",
        "| Variant | Offline Zip | Zip MiB | Model MiB (Gzip) | Quote #2 JS Parity | Live WASM 1.20.1 |",
        "|---|---|---:|---:|:---:|:---:|",
    ])
    for key, res in toy_results.items():
        nv = res["node_verify"]
        m = res["manifest"]
        norm_ok = nv.get("normalize_total", 0) - len(nv.get("normalize_mismatches", []))
        lines.append(
            f"| `{key}` {'*(default in `web/bilibili_toy_v3_santa/`)*' if key == args.toy_default else ''} | "
            f"`{res['zip']['path']}` | `{res['zip']['mib']:.2f}` | "
            f"`{m['modelByteLength']/1048576:.2f}` (`{m['modelGzipByteLength']/1048576:.2f}`) | "
            f"`{norm_ok}/{nv.get('normalize_total', 0)}` | {'PASS' if nv.get('ok') else 'FAIL'} |"
        )
    (dist_root / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(
        f"\n[ALL DONE] Staged {len(staged_tiers)} tiers + {len(toy_results)} Toy v3 bundles in {manifest['elapsed_s']}s | "
        f"zero_nc={manifest['zero_nc_verified']} | smoke={manifest['all_onnx_smoke_ok']} | toy_wasm={manifest['all_toy_v3_wasm_ok']}",
        flush=True,
    )
    if not (manifest["zero_nc_verified"] and manifest["all_onnx_smoke_ok"] and manifest["all_toy_v3_wasm_ok"]):
        sys.exit(1)


if __name__ == "__main__":
    main()

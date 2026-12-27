(() => {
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

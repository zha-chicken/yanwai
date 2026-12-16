/* =========================================================================
 * 言外 Yanwai · 真实 ONNX Runtime Web (WASM INT8) 本地推理后端
 *
 * 运行 16.09 MB 的 yanwai-v11-tiny 逐通道 INT8 ONNX 模型（feature_version=12，Apache-2.0 商用合规，静态 IDS 字形 + 双流拼音 + FiLM + 3T-TAKD），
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
    const total = Number(resp.headers.get("content-length") || 16875000);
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
      let idx = 0;
      for (const line of lines) {
        if (line.length > 0 || idx === 0) {
          this.vocab.set(line, idx);
          idx++;
        }
      }
      SPECIAL_TOKENS.forEach((tok, i) => this.vocab.set(tok, 21128 + i));
      this.clsId = this.vocab.get("[CLS]") ?? 101;
      this.sepId = this.vocab.get("[SEP]") ?? 102;
      this.unkId = this.vocab.get("[UNK]") ?? 100;
      this.evTokId = this.vocab.get(MODE_EVENT_TOKEN) ?? 21138;
      this.meta = meta;
      this.maxLen = meta.max_length || 224;
      this.cldrEmoji = meta.cldr_emoji !== false;

      this.symToTok = new Map();
      for (const [tok, syms] of EMOJI_SPECS_V6) {
        for (const s of syms) this.symToTok.set(s.toLowerCase(), tok);
      }
      const symKeys = Array.from(this.symToTok.keys()).sort((a, b) => b.length - a.length);
      this.emojiRe = new RegExp(symKeys.map(escapeRegExp).join("|"), "gi");

      this.cldrMap = cldrMap || {};
      const cldrKeys = Object.keys(this.cldrMap).sort((a, b) => b.length - a.length);
      this.cldrRe = cldrKeys.length ? new RegExp(cldrKeys.map(escapeRegExp).join("|"), "g") : null;

      const spKeys = [...SPECIAL_TOKENS].sort((a, b) => b.length - a.length);
      this.specialRe = new RegExp(`(${spKeys.map(escapeRegExp).join("|")})`, "g");
    }

    normalize(text) {
      if (!text) return "";
      let s = String(text).normalize("NFKC").trim();
      s = s.replace(this.emojiRe, (m) => ` ${this.symToTok.get(m.toLowerCase())} `);
      if (this.cldrEmoji && this.cldrRe) {
        s = s.replace(this.cldrRe, (m) => this.cldrMap[m] ?? m);
      }
      return s.trim().split(/\s+/).filter(Boolean).join(" ");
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
    info: { name: "yanwai-v11-tiny", size: "16.09 MB", runtime: "WebAssembly INT8" },

    async load(onProgress = () => {}) {
      onProgress(0.03);
      await loadScript(ORT_CDN);
      ort = window.ort;
      // Single-threaded WASM works reliably in HF Space iframes without SharedArrayBuffer / COOP headers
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
})();

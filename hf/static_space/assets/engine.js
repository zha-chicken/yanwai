/* =========================================================================
 * 言外 Yanwai · 推理引擎适配层
 *
 * 优先加载真实本地 ONNX WebAssembly 后端（window.YanwaiBackend）。
 * 若用户在模型下载期间点击分析，会自动等待加载完成后执行真实推理。
 * ========================================================================= */
(function () {
  const CFG = window.YANWAI_CONFIG;
  const EMO_KEYS = ["calm", "joy", "sadness", "anger", "fear", "disgust", "surprise"];

  const norm = (s) => (s || "").replace(/\s+/g, "").trim();
  const keyOf = (ctx, text) => norm(ctx) + "‖" + norm(text);

  const exampleIndex = new Map();
  CFG.presets.forEach((p) => exampleIndex.set(keyOf(p.type === "独立文本" ? "" : p.context, p.text), p.expect));
  Object.entries(CFG.guardian.expect || {}).forEach(([t, v]) => exampleIndex.set("@g‖" + norm(t), v));

  const loadScript = (src) =>
    new Promise((res, rej) => {
      const s = document.createElement("script");
      s.src = src;
      s.onload = res;
      s.onerror = () => rej(new Error("无法加载 " + src));
      document.head.appendChild(s);
    });

  let resolveReady;
  const readyPromise = new Promise((r) => { resolveReady = r; });

  const Engine = {
    mode: "loading", // "loading" | "model" | "preview"
    backend: null,
    readyPromise,
    info: { name: CFG.backend.modelName, size: CFG.backend.modelSize, runtime: CFG.backend.runtime },

    async init(onStatus = () => {}) {
      const script = CFG.backend.script;
      if (!script) {
        this.mode = "preview";
        onStatus({ state: "preview" });
        resolveReady();
        return;
      }
      try {
        onStatus({ state: "loading", progress: 0 });
        await loadScript(script);
        if (!window.YanwaiBackend) throw new Error("脚本未定义 window.YanwaiBackend");
        await window.YanwaiBackend.load((p) => onStatus({ state: "loading", progress: p }));
        this.backend = window.YanwaiBackend;
        this.mode = "model";
        if (this.backend.info) Object.assign(this.info, this.backend.info);
        onStatus({ state: "ready" });
      } catch (err) {
        console.warn("[Yanwai] 后端加载失败，回退至预览模式：", err);
        this.mode = "preview";
        onStatus({ state: "preview", error: err.message });
      } finally {
        resolveReady();
      }
    },

    thresholdsFor(domain, sensZh) {
      if (this.mode === "model" && this.backend && this.backend.thresholdsFor) {
        return this.backend.thresholdsFor(domain || "standalone", sensZh);
      }
      const v = CFG.sensitivity[sensZh] ?? 0.5;
      return { sarcasm: v, covert: v, explicit: v };
    },

    async analyze(input) {
      if (this.mode === "loading") {
        await this.readyPromise;
      }
      const t0 = performance.now();
      let out;
      let mode;
      if (this.mode === "model") {
        out = await this.backend.infer(input);
        mode = "model";
      } else {
        const k = input.key || keyOf(input.type === "独立文本" ? "" : input.context, input.text);
        const hit = exampleIndex.get(k);
        if (hit) {
          out = JSON.parse(JSON.stringify(hit));
          mode = "example";
        } else {
          out = {
            emotions: { calm: 0.7, joy: 0.05, sadness: 0.05, anger: 0.05, fear: 0.05, disgust: 0.05, surprise: 0.05 },
            sarcasm: 0.05,
            covert: 0.05,
            explicit: 0.05,
            domain: "standalone",
          };
          mode = "preview";
        }
      }
      const latencyMs = performance.now() - t0;
      return { ...out, latencyMs, mode };
    },

    exampleKeyForGuardian(text) {
      return "@g‖" + norm(text);
    },

    EMO_KEYS,
  };

  window.YanwaiEngine = Engine;
})();

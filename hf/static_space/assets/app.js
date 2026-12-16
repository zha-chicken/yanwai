/* =========================================================================
 * Yanwai · 言外 — interactions (wired to real calibrated ONNX WASM backend)
 * ========================================================================= */
(function () {
  const CFG = window.YANWAI_CONFIG;
  const Engine = window.YanwaiEngine;
  const $ = (s, r = document) => r.querySelector(s);
  const $$ = (s, r = document) => Array.from(r.querySelectorAll(s));
  const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
  const esc = (s) => String(s).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));

  const EMO = { calm: "平静", joy: "喜悦", sadness: "悲伤", anger: "愤怒", fear: "恐惧", disgust: "厌恶", surprise: "惊讶" };
  const EMO_C = { calm: "#b8b8b0", joy: "#f2b53a", sadness: "#5b8def", anger: "#e0434a", fear: "#8e6cef", disgust: "#3fa37a", surprise: "#f07eb0" };
  const LEVEL = { normal: "正常", sarcasm: "反讽观察", covert: "隐蔽预警", explicit: "显性拦截" };
  const ACTION = { explicit: "建议在本地直接拦截。", covert: "建议提示家长或老师关注。", sarcasm: "暂不拦截，持续观察上下文。", normal: "正常放行。" };
  const MODE_TAG = { model: "本地模型实时推理", example: "示例输出 · 预览模式", preview: "模型加载失败 · 回退" };

  const getThs = (r, sensZh) => Engine.thresholdsFor(r.domain || "standalone", sensZh);
  const levelOf = (r, ths) =>
    r.explicit >= ths.explicit ? "explicit" : r.covert >= ths.covert ? "covert" : r.sarcasm >= ths.sarcasm ? "sarcasm" : "normal";
  const topEmo = (e) => Object.entries(e).sort((a, b) => b[1] - a[1])[0];
  const fmtMs = (ms) => (ms < 10 ? ms.toFixed(1) : Math.round(ms)) + " ms";
  const findPreset = (type, ctx, text) =>
    CFG.presets.find((p) => p.text === text && (p.type === "独立文本" ? "" : p.context) === (type === "独立文本" ? "" : ctx)) || null;

  /* ---------- links ---------- */
  $$("[data-link]").forEach((a) => (a.href = CFG.links[a.dataset.link] || "#"));

  /* ---------- top bar ---------- */
  const top = $("#top");
  const onScroll = () => top.classList.toggle("solid", window.scrollY > 10);
  window.addEventListener("scroll", onScroll, { passive: true });
  onScroll();

  /* ---------- status ---------- */
  function setStatus({ state, progress, error }) {
    const el = $("#status");
    el.dataset.state = state;
    const t = el.querySelector("span");
    if (state === "loading") t.textContent = `加载本地模型 ${Math.round((progress || 0) * 100)}%`;
    else if (state === "ready") t.textContent = `${Engine.info.name} · 本地就绪`;
    else t.textContent = "预览回退";
    el.title = state === "preview" ? "本地 ONNX 模型加载失败，请检查网络后刷新重试。" + (error ? "（" + error + "）" : "") : "16.09 MB INT8 模型运行于你的浏览器 WebAssembly，0 字节聊天上传。";
  }

  /* ---------- autosize textareas ---------- */
  const autosize = (ta) => { ta.style.height = "auto"; if (ta.scrollHeight > 0) ta.style.height = ta.scrollHeight + "px"; };
  $$(".ibox textarea").forEach((ta) => ta.addEventListener("input", () => autosize(ta)));

  /* ---------- segmented ---------- */
  function seg(el, onChange) {
    $$("button", el).forEach((b) => b.addEventListener("click", () => {
      $$("button", el).forEach((x) => x.classList.toggle("on", x === b));
      onChange(b.dataset.v);
    }));
  }
  const setSeg = (el, v) => $$("button", el).forEach((x) => x.classList.toggle("on", x.dataset.v === v));

  /* =====================================================================
   * Result card (shared)
   * ===================================================================== */
  function resultHTML(r, sensZh, note) {
    const ths = getThs(r, sensZh);
    const lv = levelOf(r, ths);
    const [ek, ev] = topEmo(r.emotions);
    const body = note
      ? `${note} ${ACTION[lv]}`
      : {
          explicit: `检测到表层显性恶意，${ACTION.explicit}`,
          covert: `没有明显脏字，但存在隐蔽敌意或人际操控倾向，${ACTION.covert}`,
          sarcasm: `存在反讽或阴阳怪气，${ACTION.sarcasm}`,
          normal: `未发现讽刺、隐蔽敌意或显性恶意，${ACTION.normal}`,
        }[lv];
    const cell = (k, label, c) => {
      const v = r[k], th = ths[k], hit = v >= th;
      return `<div class="cell ${hit ? "hit" : ""}" style="--c:${c}">
        <small>${label}</small>
        <b data-count="${(v * 100).toFixed(0)}">0<em>%</em></b>
        <div class="ln"><i data-w="${v * 100}"></i><s style="left:${th * 100}%"></s></div>
        <span class="flag">${hit ? "已触发" : "未触发"} · 阈值 ${th.toFixed(2)}</span>
      </div>`;
    };
    const keys = Engine.EMO_KEYS;
    return `
      <div class="res" data-level="${lv}">
        <div class="res-head">
          <span class="res-dot"></span><span class="res-level">${LEVEL[lv]}</span>
          <span class="res-mode" data-mode="${r.mode}">${MODE_TAG[r.mode]}</span>
        </div>
        <p class="res-text">${esc(body)} 说话人的真实情绪是「${EMO[ek]}」。</p>
        <div class="res-grid">
          <div class="cell emo"><small>真实底层情绪</small><b>${EMO[ek]}</b><span class="sub">${Math.round(ev * 100)}%</span></div>
          ${cell("sarcasm", "讽刺 / 阴阳怪气", "var(--sar)")}
          ${cell("covert", "隐蔽敌意 / 操控", "var(--cov)")}
          ${cell("explicit", "表层显性恶意", "var(--exp)")}
        </div>
        <div class="spec">
          <div class="spec-bar">${keys.map((k) => `<i style="background:${EMO_C[k]}" data-w="${r.emotions[k] * 100}" title="${EMO[k]}"></i>`).join("")}</div>
          <div class="spec-legend">${keys.map((k) => `<span class="${k === ek ? "is-top" : ""}"><i style="background:${EMO_C[k]}"></i>${EMO[k]}<em>${Math.round(r.emotions[k] * 100)}%</em></span>`).join("")}</div>
        </div>
        <div class="res-foot">
          <span>本地推理 <b>${r.mode === "model" ? fmtMs(r.latencyMs) : "—"}</b></span>
          <span>${esc(Engine.info.name)} · ${esc(Engine.info.size)}</span>
          <span>上传 <b>0</b> 字节</span>
        </div>
      </div>`;
  }

  function animateResult(root) {
    requestAnimationFrame(() => requestAnimationFrame(() => {
      $$("[data-w]", root).forEach((i) => (i.style.width = i.dataset.w + "%"));
      $$("[data-count]", root).forEach((b) => {
        const to = +b.dataset.count, t0 = performance.now();
        const step = (t) => {
          const k = Math.min(1, (t - t0) / 900), e = 1 - Math.pow(1 - k, 3);
          b.innerHTML = Math.round(to * e) + "<em>%</em>";
          if (k < 1) requestAnimationFrame(step);
        };
        requestAnimationFrame(step);
      });
    }));
  }

  /* =====================================================================
   * HERO — typed title + Context / Event
   * ===================================================================== */
  const hero = $("#hero");
  (async function typeTitle() {
    const word = "Yanwai";
    const el = $("#typed");
    await sleep(350);
    for (const ch of word) {
      const s = document.createElement("span");
      s.textContent = ch;
      el.appendChild(s);
      await sleep(115 + Math.random() * 60);
    }
    await sleep(420);
    $("#caret").classList.add("done");

    const tg = $("#tagline");
    tg.innerHTML = '<span class="line"><span class="head"></span><span class="tail"></span><span class="tcaret"></span></span>';
    const line = $(".line", tg), head = $(".head", tg), tail = $(".tail", tg), caret = $(".tcaret", tg);
    const put = (parent, ch) => { const s = document.createElement("span"); s.className = "ch"; s.textContent = ch; parent.appendChild(s); };
    await sleep(250);
    for (const ch of "言外") { put(head, ch); await sleep(240); }
    for (const ch of "之意") { put(tail, ch); await sleep(240); }
    hero.classList.add("ready");
    await sleep(1400);

    caret.classList.add("done");
    tail.classList.add("fading");
    const shift = (line.getBoundingClientRect().width - head.getBoundingClientRect().width) / 2;
    await sleep(700);
    line.style.transition = "transform 3.2s cubic-bezier(0.45, 0, 0.15, 1)";
    line.style.transform = `translateX(${shift}px)`;
    await sleep(3400);
    line.style.transition = "none";
    tail.remove(); caret.remove();
    line.style.transform = "none";
  })();

  const ev = {
    sens: "均衡", ctx: $("#evCtx"), text: $("#evText"), go: $("#evGo"), form: $("#evForm"), out: $("#evResult"),
    textK: $("#evTextK"), textD: $("#evTextD"), addCtx: $("#evAddCtx"), standaloneDemo: null,
  };
  seg($("#evSens"), (v) => (ev.sens = v));

  function setCtxVisible(show) {
    ev.form.classList.toggle("no-ctx", !show);
    if (show) ev.standaloneDemo = null;
    if (ev.textK) ev.textK.textContent = show ? "Event" : "Text";
    if (ev.textD) ev.textD.textContent = show ? "此刻说出的这句话" : "独立文本 · 无需上文";
    if (ev.addCtx) ev.addCtx.hidden = show;
    if (show) autosize(ev.ctx);
  }
  if (ev.addCtx) {
    ev.addCtx.addEventListener("click", (e) => {
      e.preventDefault();
      e.stopPropagation();
      setCtxVisible(true);
      ev.ctx.focus();
    });
  }

  const syncGo = () => (ev.go.disabled = !ev.text.value.trim());
  ev.ctx.addEventListener("input", () => { syncGo(); syncTries(); });
  ev.text.addEventListener("input", (e) => {
    if (ev.standaloneDemo !== null && ((e.inputType && e.inputType.startsWith("delete")) || !ev.text.value.includes(ev.standaloneDemo))) {
      setCtxVisible(true);
    }
    syncGo();
    syncTries();
  });
  ev.go.addEventListener("click", runEvent);
  [ev.ctx, ev.text].forEach((t) => t.addEventListener("keydown", (e) => {
    if (e.key === "Enter" && (e.metaKey || e.ctrlKey)) { e.preventDefault(); runEvent(); }
  }));

  const HERO_TRIES = ["glyph_swap", "glyph_homo", "emoji_cloak", "pressure", "care", "interjection", "exclude", "backhanded"];
  const triesEl = $("#evTries");
  HERO_TRIES.map((id) => CFG.presets.find((p) => p.id === id)).filter(Boolean).forEach((p) => {
    const b = document.createElement("button");
    b.type = "button";
    b.dataset.id = p.id;
    b.textContent = p.group === "同句异境" ? `同一句话 · ${p.title}` : p.title;
    b.addEventListener("click", () => {
      const needsCtx = p.type !== "独立文本";
      ev.standaloneDemo = needsCtx ? null : p.text;
      setCtxVisible(needsCtx);
      ev.ctx.value = needsCtx ? p.context : "";
      ev.text.value = p.text;
      autosize(ev.ctx); autosize(ev.text);
      ev.sens = p.sensitivity; setSeg($("#evSens"), p.sensitivity);
      syncGo(); syncTries();
      ev.text.focus();
    });
    triesEl.appendChild(b);
  });
  function syncTries() {
    const p = findPreset(ev.ctx.value.trim() ? "情境发言" : "独立文本", ev.ctx.value.trim(), ev.text.value.trim());
    $$("button", triesEl).forEach((b) => b.classList.toggle("on", !!p && b.dataset.id === p.id));
  }

  async function runEvent() {
    const text = ev.text.value.trim();
    if (!text) { ev.text.focus(); return; }
    const ctx = ev.ctx.value.trim();
    const p = findPreset(ctx ? "情境发言" : "独立文本", ctx, text);
    // Preserve exact domain for social/dialogue presets clicked from Hero, default to 情境发言 when context is present
    const type = p ? p.type : (ctx ? "情境发言" : "独立文本");
    ev.form.classList.add("out");
    $("#fineprint").style.opacity = 0;
    const [r] = await Promise.all([Engine.analyze({ type, context: ctx, text }), sleep(420)]);
    const note = p ? p.note : "";
    ev.form.hidden = true;
    ev.out.innerHTML = `
      <div class="recap">
        ${ctx ? `<span class="rc-ctx">${esc(type)} — ${esc(ctx)}</span>` : `<span class="rc-ctx">无上文 · 独立文本</span>`}
        <span class="rc-ev">“${esc(text)}”</span>
      </div>
      ${resultHTML(r, ev.sens, note)}
      <div class="res-actions">
        <button class="ghost" id="evBack" type="button">← 再试一句</button>
        <button class="go go-sm" id="evMore" type="button">Explore more</button>
      </div>`;
    ev.out.hidden = false;
    hero.classList.add("has-result");
    requestAnimationFrame(() => ev.out.classList.add("in"));
    animateResult(ev.out);
    $("#evBack").addEventListener("click", backToForm);
    $("#evMore").addEventListener("click", openExplore);
  }

  async function backToForm() {
    ev.out.classList.remove("in");
    await sleep(350);
    ev.out.hidden = true;
    hero.classList.remove("has-result");
    ev.form.hidden = false;
    $("#fineprint").style.opacity = "";
    void ev.form.offsetWidth;
    ev.form.classList.remove("out");
    autosize(ev.ctx); autosize(ev.text);
    ev.text.focus();
  }

  /* =====================================================================
   * EXPLORE
   * ===================================================================== */
  const explore = $("#explore");
  let explored = false;
  function openExplore() {
    if (!explored) {
      explored = true;
      explore.hidden = false;
      initExplore();
    }
    requestAnimationFrame(() => $("#modes").scrollIntoView({ behavior: "smooth", block: "start" }));
  }
  $("#exploreBtn").addEventListener("click", openExplore);
  if (location.hash && ["#leaderboard", "#modes", "#family", "#dims"].includes(location.hash)) {
    explored = true; explore.hidden = false;
    setTimeout(() => { initExplore(); $(location.hash).scrollIntoView(); }, 50);
  }

  let exploreInit = false;
  function initExplore() {
    if (exploreInit) return;
    exploreInit = true;
    renderBoard();
    renderFamily();
    initModes();
  }

  /* ---------- leaderboard ---------- */
  function renderBoard() {
    const B = CFG.benchmark;
    $$('[data-bind="llmName"]').forEach((e) => (e.textContent = B.llmName));
    $$('[data-bind="yanwaiName"]').forEach((e) => (e.textContent = B.yanwaiName));
    $$('[data-bind="yanwaiLiteName"]').forEach((e) => (e.textContent = B.yanwaiLiteName));
    $("#phBadge").hidden = !B.placeholder;

    $("#boardRows").innerHTML = B.rows.map((row) => {
      const lower = row.better === "lower";
      const vals = [row.yanwai, row.lite, row.llm];
      const max = lower ? Math.max(...vals) * 1.2 : 100;
      const best = lower ? Math.min(...vals) : Math.max(...vals);
      const cell = (v, isLlm) => {
        const isBest = v === best;
        const beatsLlm = !isLlm && (lower ? v < row.llm : v > row.llm);
        const cls = isBest ? "win" : beatsLlm ? "beat" : "";
        let tag = "";
        if (isBest) {
          const label = !isLlm && lower ? `低 ${(row.llm / v).toFixed(1)}×` : isLlm ? "更优" : "最优";
          tag = `<span class="bv-tag">${label}</span>`;
        } else if (beatsLlm) {
          const label = lower ? `低 ${(row.llm / v).toFixed(1)}×` : "超 LLM";
          tag = `<span class="bv-tag sub">${label}</span>`;
        }
        return `
        <div class="bv ${cls}">
          <div class="bv-top"><span class="bv-num">${v}<em>${row.unit}</em></span>${tag}</div>
          <div class="bv-ln"><i data-w="${(v / max) * 100}"></i></div>
        </div>`;
      };
      return `
        <div class="board-row">
          <div class="bm"><b>${esc(row.metric)}</b>${row.note ? `<small>${esc(row.note)}</small>` : ""}</div>
          ${cell(row.yanwai, false)}
          ${cell(row.lite, false)}
          ${cell(row.llm, true)}
        </div>`;
    }).join("");

    $("#facts").innerHTML = B.facts.map((f) => `
      <div class="fact">
        <h4>${esc(f.metric)}</h4>
        <div class="y">${esc(f.yanwai)}</div>
        <div class="y-n">${esc(B.yanwaiName)} · ${esc(f.yanwaiNote)}</div>
        ${f.liteNote ? `<div class="y-sub">${esc(B.yanwaiLiteName)} · ${esc(f.liteNote)}</div>` : ""}
        <div class="l"><b>${esc(B.llmName)}</b>　${esc(f.llm)} · ${esc(f.llmNote)}</div>
      </div>`).join("");

    $("#boardFoot").innerHTML =
      `测试集：${esc(B.testset)}。同口径零泄漏实测（含 DeepSeek 自动 67% Prefix Cache 折扣）。完整五档家族评测与复现脚本见 <a href="${esc(CFG.links.paper)}" target="_blank" rel="noopener" style="color:inherit;text-decoration:underline;">GitHub 评测白皮书 ↗</a>。`;

    new IntersectionObserver((ents, obs) => {
      if (!ents.some((e) => e.isIntersecting)) return;
      $$("#boardRows [data-w]").forEach((i, k) => setTimeout(() => (i.style.width = i.dataset.w + "%"), k * 50));
      obs.disconnect();
    }, { threshold: 0.2 }).observe($("#boardRows"));
  }

  /* ---------- family ---------- */
  function renderFamily() {
    $("#famList").innerHTML = CFG.models.map((m, i) => {
      const size = m.size
        ? (() => { const [n, u] = m.size.split(" "); return `<div class="size">${esc(n)}<small>${esc(u || "")}</small></div>`; })()
        : `<div class="size na">体积见模型卡</div>`;
      return `
        <div class="fm">
          <div class="tier">${[0, 1, 2, 3, 4].map((k) => `<i class="${k <= i ? "on" : ""}"></i>`).join("")}</div>
          <h4>${esc(m.name)}</h4>
          ${size}
          <span class="tgt">${esc(m.target)} · ${esc(m.quant)}</span>
          ${m.flagship ? '<span class="flagship">★ 综合旗舰主力</span>' : ""}
          ${m.featured ? '<span class="run">● 本站正在运行</span>' : ""}
          <p>${esc(m.desc)}</p>
          <a href="${esc(CFG.links.huggingface.replace(/\/$/, "") + "/" + m.name)}" target="_blank" rel="noopener">模型卡 →</a>
        </div>`;
    }).join("");
  }

  /* ---------- modes ---------- */
  const MODE_META = {
    独立文本: { ctx: null, k: "Text", d: "一句独立的话 · Tab 填入示例", ph: "例如：卧槽！这道奥数题我居然做出来了" },
    对话回复: { ctx: ["Previous", "对方的上一句 · Tab 填入", "例如：大家下午放学去操场踢足球能算我一个吗？"], k: "Reply", d: "你要分析的回复 · Tab 填入", ph: "例如：哟，就你平时跑半圈就喘成那样……" },
    社交评论: { ctx: ["Post", "原帖 / 话题 · Tab 填入", "例如：今天穿了妈妈新买的裙子去上学！"], k: "Comment", d: "评论内容 · Tab 填入", ph: "例如：你可真是审美独特，这种款式一般人还真不敢穿出门呢。" },
  };
  const md = { type: "独立文本", sens: "均衡" };

  function initModes() {
    $$("#tabs button").forEach((b) => b.addEventListener("click", () => {
      $$("#tabs button").forEach((x) => x.classList.toggle("on", x === b));
      const t = b.dataset.tab;
      const guard = t === "guardian";
      $("#modeText").hidden = guard;
      $("#modeGuard").hidden = !guard;
      if (guard) { if (!gd.started) { gd.started = true; play(); } }
      else setModeType(t);
    }));
    seg($("#mSens"), (v) => { md.sens = v; if (md.last) showModeResult(md.last); });
    $("#mGo").addEventListener("click", runMode);
    [$("#mCtx"), $("#mText")].forEach((t) => {
      t.addEventListener("keydown", (e) => {
        if (e.key === "Enter" && (e.metaKey || e.ctrlKey)) { e.preventDefault(); runMode(); return; }
        if (e.key === "Tab" && !e.shiftKey && !e.ctrlKey && !e.metaKey && !e.altKey && !e.isComposing && !t.value.trim()) {
          const m = t.placeholder.match(/^例如[：:]\s*(.+)$/);
          if (m) {
            e.preventDefault();
            t.value = m[1];
            t.setSelectionRange(m[1].length, m[1].length);
            autosize(t);
            $$("button", $("#mTries")).forEach((x) => x.classList.remove("on"));
          }
        }
      });
      t.addEventListener("input", () => {
        $$("button", $("#mTries")).forEach((x) => x.classList.remove("on"));
      });
    });
    setModeType("独立文本");
    initGuardian();
  }

  function setModeType(t) {
    md.type = t;
    md.last = null;
    const m = MODE_META[t];
    $("#mCtxBox").hidden = !m.ctx;
    if (m.ctx) { $("#mCtxK").textContent = m.ctx[0]; $("#mCtxD").textContent = m.ctx[1]; $("#mCtx").placeholder = m.ctx[2]; }
    $("#mTextK").textContent = m.k; $("#mTextD").textContent = m.d; $("#mText").placeholder = m.ph;
    $("#mCtx").value = ""; $("#mText").value = "";
    autosize($("#mCtx")); autosize($("#mText"));
    $("#mOut").innerHTML = '<div class="empty">选择一个用例，或输入文本后点击分析。</div>';
    const tries = $("#mTries");
    tries.innerHTML = "<span>用例</span>";
    CFG.presets.filter((p) => p.type === t).forEach((p) => {
      const b = document.createElement("button");
      b.type = "button";
      b.textContent = p.title;
      b.addEventListener("click", () => {
        $("#mCtx").value = p.context || ""; $("#mText").value = p.text;
        autosize($("#mCtx")); autosize($("#mText"));
        md.sens = p.sensitivity; setSeg($("#mSens"), p.sensitivity);
        $$("button", tries).forEach((x) => x.classList.toggle("on", x === b));
        runMode();
      });
      tries.appendChild(b);
    });
  }

  async function runMode() {
    const text = $("#mText").value.trim();
    if (!text) { $("#mText").focus(); return; }
    const ctx = md.type === "独立文本" ? "" : $("#mCtx").value.trim();
    $("#mOut").innerHTML = '<div class="empty">本地 WASM 推理中...</div>';
    const r = await Engine.analyze({ type: md.type, context: ctx, text });
    const p = findPreset(md.type, ctx, text);
    md.last = { r, note: p ? p.note : "" };
    showModeResult(md.last);
  }
  function showModeResult({ r, note }) {
    $("#mOut").innerHTML = resultHTML(r, md.sens, note);
    animateResult($("#mOut"));
  }

  /* ---------- guardian ---------- */
  const gd = { sens: "均衡", items: [], token: 0, started: false, win: CFG.guardian.contextWindow };
  let clock = 16 * 60 + 42;
  const tick = () => { clock++; $("#wsTime").textContent = `${Math.floor(clock / 60) % 24}:${String(clock % 60).padStart(2, "0")}`; };

  function initGuardian() {
    $("#wsGroup").textContent = CFG.guardian.groupName;
    $("#gWin").textContent = gd.win;
    $("#gText").value = CFG.guardian.transcript;
    $("#gPlay").addEventListener("click", play);
    $("#gAll").addEventListener("click", runAll);
    seg($("#gSens"), (v) => { gd.sens = v; relevel(); });
    $("#gApply").addEventListener("click", () => { $(".gedit").open = false; play(); });
    $("#gReset").addEventListener("click", () => ($("#gText").value = CFG.guardian.transcript));
  }

  const parse = (raw) => raw.split("\n").map((l) => l.trim()).filter(Boolean).map((l) => {
    const m = l.match(/^([^：:]{1,12})[：:](.*)$/);
    return m ? { who: m[1].trim(), text: m[2].trim() } : { who: "匿名", text: l };
  });

  function bubble(item) {
    const el = document.createElement("div");
    el.className = "wm";
    el.innerHTML = `<span class="who">${esc(item.who)}</span><div class="bub"><span class="typing"><i></i><i></i><i></i></span></div>`;
    el.addEventListener("click", () => el.classList.toggle("peek"));
    $("#wsMsgs").appendChild(el);
    $("#wsMsgs").scrollTop = $("#wsMsgs").scrollHeight;
    return el;
  }
  function paintBubble(el, item) {
    el.dataset.level = item.level;
    const badge = item.level === "covert" ? '<span class="badge">⚠ 预警</span>' : item.level === "sarcasm" ? '<span class="badge">观察</span>' : "";
    $(".who", el).innerHTML = esc(item.who) + " " + badge;
    $(".bub", el).textContent = item.text;
    $("#wsMsgs").scrollTop = $("#wsMsgs").scrollHeight;
  }
  function rowHTML(item, i) {
    const r = item.r, ths = getThs(r, gd.sens);
    const [ek, evv] = topEmo(r.emotions);
    const alert = (ek === "sadness" || ek === "fear") && evv >= 0.35;
    const mb = (k, c) => `<div class="mb ${r[k] >= ths[k] ? "hit" : ""}" style="--c:${c}"><div><i style="width:${r[k] * 100}%"></i></div><span>${Math.round(r[k] * 100)}</span></div>`;
    return `
      <span class="gi-idx">${String(i + 1).padStart(2, "0")}</span>
      <div class="gi-msg">
        <span class="who">${esc(item.who)}<em class="${alert ? "alert" : ""}">${EMO[ek]} ${Math.round(evv * 100)}%${alert ? " · 情绪低落，建议关注" : ""}</em></span>
        <p>${esc(item.text)}</p>
      </div>
      <div class="mbs" title="讽刺 · 隐蔽敌意 · 显性恶意">${mb("sarcasm", "var(--sar)")}${mb("covert", "var(--cov)")}${mb("explicit", "var(--exp)")}</div>
      <span class="lv" data-level="${item.level}"><i></i>${LEVEL[item.level]}</span>`;
  }
  function addRow(item, i) {
    const li = document.createElement("li");
    li.className = "gi";
    li.innerHTML = rowHTML(item, i);
    const list = $("#gList");
    list.appendChild(li);
    list.scrollTo({ top: list.scrollHeight, behavior: "smooth" });
    return li;
  }
  function counts() {
    const c = { normal: 0, sarcasm: 0, covert: 0, explicit: 0 };
    gd.items.forEach((x) => x.r && c[x.level]++);
    Object.entries(c).forEach(([k, v]) => ($(`.legend [data-level="${k}"] b`).textContent = v));
  }
  async function score(i) {
    const it = gd.items[i];
    const prev = i > 0 ? gd.items[i - 1].text : "";
    const earlier = gd.items.slice(Math.max(0, i - gd.win), Math.max(0, i - 1)).map((x) => x.text);
    const domType = prev ? "对话回复" : "独立文本";
    it.r = await Engine.analyze({ type: domType, context: prev, earlier, text: it.text, key: Engine.exampleKeyForGuardian(it.text) });
    it.level = levelOf(it.r, getThs(it.r, gd.sens));
  }
  function reset() {
    gd.token++;
    gd.items = parse($("#gText").value);
    $("#wsMsgs").innerHTML = ""; $("#gList").innerHTML = "";
    counts();
    return gd.token;
  }
  async function play() {
    const my = reset();
    for (let i = 0; i < gd.items.length; i++) {
      if (my !== gd.token) return;
      const b = bubble(gd.items[i]);
      await sleep(420);
      if (my !== gd.token) return;
      await score(i);
      paintBubble(b, gd.items[i]);
      $$("#gList .gi.cur").forEach((x) => x.classList.remove("cur"));
      addRow(gd.items[i], i).classList.add("cur");
      counts();
      if (i % 2) tick();
      await sleep(gd.items[i].level === "normal" ? 450 : 850);
    }
    $$("#gList .gi.cur").forEach((x) => x.classList.remove("cur"));
  }
  async function runAll() {
    const my = reset();
    for (let i = 0; i < gd.items.length; i++) {
      if (my !== gd.token) return;
      const b = bubble(gd.items[i]);
      await score(i);
      paintBubble(b, gd.items[i]);
      addRow(gd.items[i], i);
    }
    counts();
  }
  function relevel() {
    const rows = $$("#gList .gi"), bubs = $$("#wsMsgs .wm");
    gd.items.forEach((it, i) => {
      if (!it.r) return;
      it.level = levelOf(it.r, getThs(it.r, gd.sens));
      if (rows[i]) rows[i].innerHTML = rowHTML(it, i);
      if (bubs[i]) paintBubble(bubs[i], it);
    });
    counts();
  }

  /* ---------- boot ---------- */
  Engine.init(setStatus);
})();

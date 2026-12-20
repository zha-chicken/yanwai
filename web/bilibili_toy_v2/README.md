# 言外大冒险 · 话外音 15 关挑战（Bilibili Toy v2 源码）

- **在线试玩（B 站 Toy 正式版 `v128015`）**：https://www.bilibili.com/toy/yanwai/index.html
- **完整离线可部署压缩包（含 17.59 MiB INT8 ONNX 与 WASM 分片）**：请从本仓库 **GitHub Release [`yanwai-v13.1`](https://github.com/zha-chicken/yanwai/releases/tag/yanwai-v13.1)** 下载 `yanwai-adventure-bilibili-toy-v2.zip`（`17.17 MiB`，解压后本地启静态 HTTP 服务或直接上传 B 站 Toy 即可运行）。

## 特性一览
1. **100% 浏览器本地离线推理（0 字节上传云端）**：内置 `yanwai-v13-toy-tiny`（`17.59 MiB` SmoothQuant INT8 ONNX + ONNX Runtime WebAssembly，加载完断网照常畅玩）。
2. **三大关共 15 小关 + 自由测谎仪**：
   - `01–12` 潜台词侦探（10 秒限时分辨真诚友善 / 阴阳暗讽 / 直接攻击）；
   - `13–14` 零脏字破防战（显性攻击 `< 25%` 且反讽/隐性敌意 `>= 75%` 破盾）；
   - `15` 谐音拆字突围（字形 × 拼音雷达对抗 + 战报图片导出与评论文案复制）；
   - 独立「自由测谎仪」Tab：自由输入上文与句子实时体验同句异境。
3. **三段式 WebAudio 实时合成配乐《话赶话》**：零外部音频文件，支持 `?` 菜单音量滑块、静音切换，并已针对 Safari / iOS / B 站 App WKWebView 完成首击音频解锁与静音 buffer 预热修复。
4. **首屏毛玻璃虚化遮罩 + 流式逐字节加载进度条**：基于 `ReadableStream` 实时追踪分片下载、解压、WASM 初始化与神经网络预热进度，就绪后平滑淡出。

> **注**：为保持 Git 仓库轻量，本目录仅保存 HTML / CSS / JS / 词表 / 元数据与封面图标源码，省略了 `assets/model/m0..m4.txt`（~19.6 MB）与 `assets/ort/ort-wasm.p0.txt`（~3.9 MB）二进制分片；完整即用包请直接下载 Release 中的 `yanwai-adventure-bilibili-toy-v2.zip`。

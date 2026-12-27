# 言外大冒险 · Yanwai Santa Toy v3 原型 (`yanwai-santa-edge2x-lert-v2`)

- **模型**: `yanwai-santa-edge2x-lert-v2` (`model.int8_sq.onnx`, **`17.39 MiB`** raw / **`15.22 MiB`** gzip, `WebAssembly Pure-INT8`)
- **合规性**: 100% 商用合规（Apache-2.0 / MIT，零 CC BY-NC，零 DeepSeek 训练语料），0 字节上传云端。
- **v3 前端升级（`assets/backend-onnx.js`）**:
  1. **`V=10K` 裁剪词表守护**：仅在词表缺失特殊符号时才回退 `21128+i`，完整兼容 `V=10,000` 死 `##CJK` 裁剪词表与 `V=21,128` 原版词表。
  2. **Quote #2 混淆分隔符归一化 46/46 全量对齐**：与 `zhtone/gemini_model.py`、`hf/modeling_yanwai.py`、`zhtone/onnx_predictor.py` 比特级一致（清理零宽字符与连续 `>= 2` 单汉字混淆分隔符，严格保护 `男/女`、`2026/12/22`、`性价比/体验`、`A/B` 等良性表达）。
- **本地试玩**：在本目录运行 `python3 -m http.server 8080` 后打开 `http://localhost:8080/`。

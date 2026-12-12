# yanwai-v9-tiny

言外 v9 Tiny (6L MiniRBT-h256, 14.3M, Dual-Teacher KD + fv=10, Smartwatch On-Device Edge)

## Quick Start

```bash
python3 checkpoints/yanwai-v9-tiny/predict.py "我操你妈"
python3 checkpoints/yanwai-v9-tiny/predict.py --domain event --context "项目复盘刚讲完，资深同事当着全组说" "你可真是个人才，这种方案也就你想得出来。"
```

Pure end-to-end neural inference (`feature_version=10`, 4-head reply pooling & reply-guided context cross-attention, dual-stream phonetic syllable encoder with Southern Mandarin `f/h` invariance, zero regex hostility rules).
Compatible with both `transformers 4.x` and `transformers 5.x`.

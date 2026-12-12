# yanwai-v8-lite

言外 v8 Lite (12L MacBERT-base, 117.6M, Dual-Teacher KD + fv=9, Website & Low-Cost Cloud Default)

## Quick Start

```bash
python3 checkpoints/yanwai-v8-lite/predict.py "我操你妈"
python3 checkpoints/yanwai-v8-lite/predict.py --domain event --context "项目复盘刚讲完，资深同事当着全组说" "你可真是个人才，这种方案也就你想得出来。"
```

Pure end-to-end neural inference (`feature_version=9`, dual-stream phonetic syllable encoder, zero regex hostility rules).
Compatible with both `transformers 4.x` and `transformers 5.x`.

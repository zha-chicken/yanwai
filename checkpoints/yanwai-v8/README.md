# yanwai-v8

言外 v8 Flagship (24L RoBERTa-large, Born-Again Dual-Teacher KD + fv=9 Dual-Stream Phonetic)

## Quick Start

```bash
python3 checkpoints/yanwai-v8/predict.py "我操你妈"
python3 checkpoints/yanwai-v8/predict.py --domain event --context "项目复盘刚讲完，资深同事当着全组说" "你可真是个人才，这种方案也就你想得出来。"
```

Pure end-to-end neural inference (`feature_version=9`, dual-stream phonetic syllable encoder, zero regex hostility rules).
Compatible with both `transformers 4.x` and `transformers 5.x`.

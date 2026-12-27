# TPU v5e-1 (`torch_tpu==0.2.0`) Static-Shape BF16 Zero-NC 100K Metaphor-Sarcasm Mining Report

- **Device**: `tpu` (`3.43 CU/hr` vs A100 `13.10 CU/hr`) | Total wall time: **`1140.1s` (`19.0m`)**
- **Leakage Audit**: Triple `0/0` PASS (`100,000/100,000` kept, `bench_dropped=10,519`, `redteam_dropped=6`, 100% MIT)
- **Selected Pool (`100,000` rows)**: `{"bucket_b_demo_hardneg": 16250, "bucket_m_metaphor_sarc": 6437, "bucket_b_uncert": 8750, "bucket_c_benign": 43301, "bucket_a_hot": 25262}` (`reply_len_p50=10.0`, `frac_p_sarc>=0.5=0.0644`)

## Static-Shape BF16 Throughput & CU Efficiency (Honest Benchmark vs A100-80GB)

| Stage / Model | Shape `[B, L]` | 1st Compile | Steady `rows/s` | TPU `CU / 100K` | A100 Ref `CU / 100K` | Cost Advantage |
|---|---|---:|---:|---:|---:|---:|
| `yanwai-v12-lite-c2` (12L Scan, `589,838`) | `[256, 128]` | `2.29s` | **`1944.7`** | `0.0490` | `0.0383` | `0.78x` |
| `v13_qwen3_emb_4b_causal` (4B LLM, `100,000`) | `[32, 160]` | `3.73s` | **`97.9`** | **`0.9732`** | `0.8177` | **`0.84x`** |

## Super-Teacher Fusion (`0.55 Qwen3-Emb-4B + 0.45 v12-lite-c2`)
```json
{
  "n_rows": 100000,
  "mode": "logit_zscore",
  "teachers": [
    {
      "name": "yanwai-v12-lite-c2",
      "weight": 0.45
    },
    {
      "name": "v13_qwen3_emb_4b_causal",
      "weight": 0.55
    }
  ],
  "mean_p_comb": 0.2364,
  "mean_p_sarc": 0.4163,
  "mean_agree_w": 0.7214,
  "frac_high_disagree_ge_0.25": 0.0926,
  "corr_teacher0_vs_last": 0.6176,
  "rows_sha1": "04ef7d46b37a5e1514a7dcbebf114c8d6bff10e5"
}
```

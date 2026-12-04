# 当前基线结果

## Judge 独立验收（100 题）

| 指标 | Judge A 人机一致率 | Judge B 人机一致率 | 两轮一致率 | 有效样本量 |
|---|---:|---:|---:|---:|
| Answer | 99.00% | 99.00% | 100.00% | 100 |
| Groundedness | 91.84% | 91.84% | 95.92% | 49 |
| Citation Correctness | 90.70% | 90.70% | 90.70% | 43 |

两轮均通过当前 90% 可靠性门槛；完整混淆矩阵、Kappa 和置信区间
见本地 `outputs/generator_comparison/qwen38flash_acceptance100_20261203_reliability.json`。

## 最新 Dev 180 Top-K 消融

| Top-K | 严格综合通过 | Answer PASS | Gold Evidence Recall@K | 生成延迟 p50 |
|---:|---:|---:|---:|---:|
| 4 | 33/180 | 76/180 | 43.97% | 821 ms |
| 6 | 38/180 | 88/180 | 48.69% | 748 ms |
| 10 | 39/180 | 104/180 | 57.60% | 1308 ms |

三组使用相同 Dev 题目、Qwen Prompt、DeepSeek Judge，且 Judge 缓存关闭。
完整逐题 JSONL、manifest 和 summary 保存在本地 `outputs/generator_comparison/`。
精简数值和运行哈希见 `reports/dev_topk_ablation_latest.json`。
Test 600 尚未运行；Dev 结果不能代替最终 Test 性能。

# Dataset and split policy

## Local raw data

使用官方 MultiHop-RAG 数据，不对问题进行静默过滤。每位组员在本地放置：

```text
data/raw/MultiHopRAG.json
data/raw/corpus.json
```

`data/raw/` 已由根目录 `.gitignore` 排除。不要把原始数据复制到其他可跟踪目录，
不要提交经过截断、改名或重新排序的数据副本。代码通过内容哈希检查数据是否与冻结
划分和索引一致。

## Frozen splits

- `splits_test300_v1.json`：原始 Smoke 20 / Dev 180 / Test 300 的归档；
- `splits.json`：当前唯一正式 Smoke 20 / Dev 180 / Test 600 清单。

当前 Test 600 保留原 Test 300 的 ID 和顺序，再使用种子 `20261204` 分层选择
300 道未使用题目。扩展过程排除了 Smoke、Dev、原 Test、Judge acceptance 100 和
保留的历史 review/debug ID。抽样 provenance、排除 ID、类别数和父哈希都写在
`splits.json`。

所有组员必须读取同一份 `data/splits.json`，不得在个人分支重新抽样。可使用以下
命令验证当前冻结清单：

```bash
python scripts/verify_experiment_freeze.py
python scripts/extend_test_split.py
```

第二条命令在当前状态下只做确定性重建和比较，不会改写一致的冻结清单。

## Split usage

| Split | 规模 | 允许用途 |
|---|---:|---|
| Smoke | 20 | 流程、接口、格式和错误处理检查 |
| Dev | 180 | 消融、参数选择和模块开发 |
| Test | 600 | 系统冻结后的一次最终报告 |

Smoke 不能作为性能选择依据；Test 不能反馈到参数、Prompt、模块或 evaluator。

Gold title 指标当前衡量文档级 Evidence Recall@K，不代表检索 chunk 中已经覆盖所有
Gold fact。正式解释该指标时必须保留这一限制。

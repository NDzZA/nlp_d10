# D10 project handoff

## Current state

正式基线为 Qwen3.8-Flash Generator + DeepSeek Flash Judge，生成 Prompt 为
`baseline-cited-v3`，评测协议为 `d10-ragas-v1.5.3-final`。Dev 已选择
256-token chunk、32-token overlap、Top-K 10；Test 600 尚未运行。

实验流程固定为：

1. Smoke 20：确认数据、索引、生成和评测流程可以跑通；
2. Judge acceptance 100：使用独立人工标签验证 Judge 可靠性；
3. Dev 180：完成模块消融和参数选择；
4. Test 600：全部系统冻结后各运行一次。

组员添加 Retriever、Reranker、Planner、Critic、Citation Repair 或完整系统后，先在
相同 Smoke 20 上完成接口与流程检查，再进入 Dev。组员配置通过 `team_config`
默认继承 Top-K 10 baseline；任何修改必须显式记录。Smoke 不用于参数选择。

## Shared committed files

- `data/splits.json`：唯一正式 Smoke 20 / Dev 180 / Test 600 清单；
- `configs/experiment_freeze.json`：当前配置、划分和 Prompt 哈希；
- `configs/baseline.yaml`：最终 A0 基线；
- `configs/smoke/qwen38flash.yaml`：Smoke 流程检查配置；
- `configs/dev/topk{4,6,10}.yaml`：Dev Top-K 对照配置；
- `configs/evaluation.yaml`：所有系统共用的 evaluator 配置；
- `docs/protocol.md`：指标定义和 Judge 可靠性边界；
- `docs/team.md`：组员模块接口、输出契约和接入步骤；
- `reports/current_results.md`：最新可公开精简结果；
- `reviews/v153_acceptance100_20261203_selection.json`：100 题验收选样；
- `reviews/v153_acceptance100_20261203_labels.csv`：100 题人工标签。

拉取仓库后首先运行：

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[dev]'
cp .env.example .env
python scripts/verify_experiment_freeze.py
pytest -q
```

## Local-only files

以下内容由每位组员在本地准备，不进入 Git：

- `.env` 中的 API Key；
- `data/raw/MultiHopRAG.json` 和 `data/raw/corpus.json`；
- `artifacts/index/` 下的 FAISS 索引；
- `outputs/` 下的逐题生成、评测结果和 API 日志；
- Judge SQLite 缓存；
- 完整盲审 packet 和 review 页面。

现有本地记录包括 Smoke 20、100 题生成与两轮 Judge、Dev K4/K6/K10。GitHub 仓库
只保存能够复核这些结果的配置、哈希、人工标签和精简报告。

## Teammate system contract

组员可以实现完整的 `RAGSystem`，也可以实现单个模块协议。自定义系统必须：

- 只接收 `question_id` 和 `question`，不能接收 Gold answer/evidence；
- 返回 `nlp_final.models.Run`；
- 通过 `team_config` 默认继承正式 Top-K 10 baseline；
- 把生成器实际看到的全部证据保存到 `Run.hits`；
- 保持题目 ID、文本和顺序不变；
- 使用独立 `system_id`、配置和输出目录；
- 用 `nlp_final.team.write_system_run` 写出 JSONL 和 manifest；
- 使用现有 evaluator，不在模块分支中修改评测协议。

接入示例见 `examples/teammate_system.py`。Smoke 输出通过以下命令评测：

```bash
python -m nlp_final.cli evaluate \
  --config configs/evaluation.yaml \
  --split smoke \
  --runs outputs/systems/<system-id>/smoke.jsonl \
  --output outputs/systems/<system-id>/smoke.evaluation.jsonl \
  --disable-cache \
  --confirm-api-calls
```

## Before Test 600

- 三个系统的配置、Prompt、模块版本和输出目录均已确定；
- 每个系统都通过固定 Smoke 20 的集成检查；
- Dev 选择已经结束，不再修改参数；
- `python scripts/verify_experiment_freeze.py` 通过；
- Ruff 和 pytest 通过；
- 三个系统使用完全相同的 Test 600 ID 和顺序；
- Test 结果只用于最终报告。

不要重新生成 `data/splits.json`，不要覆盖现有运行文件，也不要把 Test 结果用于
继续开发。

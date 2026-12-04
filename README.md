# Reproducible Classical RAG Baseline for MultiHop-RAG

一个面向课程项目和多人协作的可复现 Classical RAG 基线。项目提供固定数据划分、
FAISS 检索、带引用回答生成、独立 Judge 评测、人工可靠性验收，以及供组员扩展
Retriever、Reranker、Planner、Critic 或完整 RAG System 的稳定接口。

当前正式链路为 **Qwen3.8-Flash Generator + DeepSeek Flash Judge**。生成 Prompt
版本为 `baseline-cited-v3`，评测协议为 `d10-ragas-v1.5.3-final`。

## Project status

| 阶段 | 用途 | 状态 |
|---|---|---|
| Smoke 20 | 检查数据、索引、生成、评测链路能否完整运行 | 完成 |
| Judge acceptance 100 | 人工标签与两轮独立 Judge 的可靠性验收 | 完成并通过 |
| Dev 180 | 只用于模块消融和参数选择 | Top-K 4/6/10 完成，选择 Top-K 10 |
| Test 600 | 三个系统冻结后进行一次最终评测 | 尚未运行 |

Smoke 是流程和接口检查，不承担参数选择。组员添加或修改模块后，应先在固定
Smoke 20 上确认系统能生成完整、可评测的输出，再运行 Dev。组员配置默认继承
Top-K 10 baseline；如实验需要修改，必须在模块配置中显式覆盖并由 manifest 记录。
Test 结果只用于最终报告，不得用于调参或修改 Judge。

## Frozen baseline

| 项目 | 设置 |
|---|---|
| 数据划分 | Smoke 20 / Dev 180 / Test 600；`data/splits.json` |
| 检索 | BAAI/bge-base-en-v1.5 + FAISS IndexFlatIP |
| 分块 | 256 BGE tokens，overlap 32 |
| 最终 Top-K | 10，由固定 Dev 180 选择 |
| Generator | qwen3.8-flash，thinking disabled，temperature 0，max tokens 1536 |
| Judge | deepseek-flash，thinking disabled，temperature 0，max tokens 2048 |
| 评测库 | Ragas 0.4.4 |
| 冻结清单 | `configs/experiment_freeze.json` |

冻结校验不会调用 API：

```bash
python scripts/verify_experiment_freeze.py
```

该命令检查正式配置、Smoke/Dev 配置、Test 600 清单和公开生成 Prompt 的哈希。
任何有意修改都应先在独立分支完成，并在全组确认后创建新的协议/冻结版本；不要
直接覆盖现有冻结记录。

## Repository layout

```text
.
├── configs/                 # 基线、评测、Smoke、Dev 配置和冻结清单
├── data/                    # 可提交的划分清单；raw/ 原始数据不提交
├── docs/                    # 评测协议、实验流程和团队接口
├── examples/                # 控制样例和组员系统接入示例
├── reports/                 # 可提交的精简结果，不包含逐题模型输出
├── reviews/                 # 可提交的选样与人工标签；盲审全文不提交
├── scripts/                 # 冻结校验、划分和实验辅助脚本
├── src/nlp_final/           # Python 包与稳定数据契约
├── tests/                   # 不依赖 API、原始数据和历史输出的离线测试
└── .github/workflows/       # GitHub Actions 离线质量检查
```

`outputs/`、`artifacts/`、`data/raw/`、`.env`、缓存和本地虚拟环境均被
`.gitignore` 排除。GitHub 仓库只共享代码、配置、冻结划分、人工标签和精简报告。

## Installation

推荐 Python 3.12：

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e '.[dev]'
cp .env.example .env
```

在本地 `.env` 中填写 `DASHSCOPE_API_KEY`、与其地域和业务空间匹配的
`DASHSCOPE_BASE_URL`，以及 `DEEPSEEK_API_KEY`。不要把密钥写入代码、配置、
日志、Issue 或提交记录。

将官方 MultiHop-RAG 文件分别放到：

```text
data/raw/MultiHopRAG.json
data/raw/corpus.json
```

数据要求和划分说明见 [data/README.md](data/README.md)。

## Offline verification

推送前运行：

```bash
ruff check src tests scripts examples
ruff format --check src tests scripts examples
pytest -q
python scripts/verify_experiment_freeze.py
```

CI 执行相同的离线检查，不读取 API Key，不下载原始数据，也不运行付费实验。

## Build the local index

每位组员使用相同语料和冻结配置在本地构建索引：

```bash
python -m nlp_final.cli index --config configs/baseline.yaml
```

索引构建完成后不会被静默覆盖。生成命令还会核对语料、索引文件和关键配置哈希。

## Experiment workflow

### 1. Smoke 20

Smoke 用于确认完整流程能够运行。现有 Smoke 配置与验收阶段使用相同的生成设置；
它不用于选择最终 Top-K，也不要求与 Dev 选出的 Top-K 10 相同。

```bash
python -m nlp_final.cli generate \
  --config configs/smoke/qwen38flash.yaml \
  --split smoke \
  --confirm-api-calls

python -m nlp_final.cli evaluate \
  --config configs/evaluation.yaml \
  --split smoke \
  --runs outputs/generator_comparison/qwen38flash/smoke.jsonl \
  --output outputs/generator_comparison/evaluation/qwen38flash_smoke.jsonl \
  --disable-cache \
  --confirm-api-calls
```

所有付费命令都要求显式提供 `--confirm-api-calls`，输出路径已存在时程序拒绝覆盖。

### 2. Judge acceptance 100

人工标签和两轮 Judge 结果已经冻结。Answer 两轮人机一致率均为 99.00%，
Groundedness 均为 91.84%，Citation Correctness 均为 90.70%，通过当前 90%
验收标准。该批次已经揭盲，不能再次用于独立验收、调参或修改 evaluator。

### 3. Dev 180

| Top-K | 严格综合通过 | Answer PASS | Gold Evidence Recall@K |
|---:|---:|---:|---:|
| 4 | 33/180 | 76/180 | 43.97% |
| 6 | 38/180 | 88/180 | 48.69% |
| 10 | 39/180 | 104/180 | 57.60% |

按预先规定的规则选择 Top-K 10。完整精简结果及运行哈希见
[reports/current_results.md](reports/current_results.md)和
`reports/dev_topk_ablation_latest.json`。

### 4. Test 600

只有在所有组员系统、Prompt、配置和模块接口冻结后才能运行。三个系统必须使用
相同的 Test ID 和顺序，并写入不同输出目录。基线命令为：

```bash
python -m nlp_final.cli generate \
  --config configs/baseline.yaml \
  --split test \
  --confirm-api-calls

python -m nlp_final.cli evaluate \
  --config configs/evaluation.yaml \
  --split test \
  --runs outputs/generator_comparison/qwen38flash/test.jsonl \
  --output outputs/generator_comparison/evaluation/qwen38flash_test.jsonl \
  --disable-cache \
  --confirm-api-calls
```

## Extending the baseline

公共契约位于 `src/nlp_final/interfaces.py` 和 `src/nlp_final/models.py`：

- 替换单个模块时，实现 `Retriever`、`Reranker`、`Planner`、`Critic` 或
  `CitationRepairer`；
- 替换完整工作流时，实现 `RAGSystem.run(question_id, question) -> Run`；
- 最终生成器实际看到的全部证据必须写入 `Run.hits`；
- Gold answer 和 Gold evidence 不得进入检索、规划、生成、批评或修复模块；
- 每道题都必须保留一行输出，系统错误写入 `trace.system_error`，不能静默删除。

`nlp_final.team.team_config` 默认继承 Top-K 10 baseline，并允许通过模块配置显式
覆盖；`write_system_run` 核对 Smoke/Dev/Test 的完整 ID 和顺序，并生成 evaluator
可直接读取的 JSONL 和 manifest。最小示例见
[examples/teammate_system.py](examples/teammate_system.py)，详细协作约定见
[docs/team.md](docs/team.md)。组员应使用独立系统 ID 和独立输出目录。

## Reproducibility and evaluation boundaries

- Answer 只读取问题、完整回答和参考答案；
- Groundedness 只读取回答和生成器实际看到的完整证据；
- Citation Correctness 只读取对应句子引用的证据子集；
- evaluator 不读取组员模块内部状态；
- manifest 记录题目顺序、配置哈希、Prompt 哈希和输出哈希；
- Test 600 保留原 Test 300 的 ID 和顺序，再以固定种子分层加入 300 题。

完整指标定义见 [docs/protocol.md](docs/protocol.md)，实验阶段和冻结规则见
[docs/experiment_workflow.md](docs/experiment_workflow.md)。

## Collaboration

建议每个模块使用独立分支，并通过 Pull Request 合并。PR 至少应说明：改动模块、
系统 ID、使用的 split/config、Smoke 状态、离线测试状态，以及是否影响冻结文件。
不要提交原始数据、索引、逐题输出、API 缓存或密钥。

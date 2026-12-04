# Team integration contract

## Stable boundary

公共类型定义在 `src/nlp_final/models.py`，协议定义在
`src/nlp_final/interfaces.py`。当前提供：

| 接口 | 用途 |
|---|---|
| `Retriever` | 根据问题返回候选 `Hit` |
| `Reranker` | 对候选证据重新排序和截断 |
| `Generator` | 根据问题和可见证据生成回答 |
| `Planner` | 生成检索或推理子问题 |
| `Critic` | 检查并修改回答 |
| `CitationRepairer` | 在不引入新事实的前提下修复引用 |
| `RAGSystem` | 替换完整系统工作流 |

经典 `Pipeline` 是一次检索、一次生成的 A0 基线，不要求其他系统采用相同内部
结构。完整系统只需满足：

```python
async def run(self, question_id: str, question: str) -> Run:
    ...
```

Evaluator 不读取系统内部对象，只读取最终 `Run` JSONL。

## Information boundary

系统运行时只允许获得：

- `question_id`；
- 问题文本；
- 系统自己的公开配置、索引和运行状态。

Gold answer、Gold evidence、question type、Dev/Test 标签和 evaluator 判定不能进入
Planner、Retriever、Reranker、Generator、Critic 或 Citation Repairer。共享 writer
只把 ID 和问题文本传给 `RAGSystem.run`，以减少误传风险。

## Run output

`Run` 必须保留：

- `question_id`：冻结清单中的原始 ID；
- `question`：未经修改的原始问题；
- `answer`：提交给 evaluator 的完整最终回答；
- `hits`：最终生成器实际看到的全部证据，按显示顺序排列；
- `latency_ms`：系统端到端延迟；
- `config_hash`：该系统完整公开配置的哈希；
- `trace`：组件耗时、模型用量、错误和必要诊断。

Display ID 必须从 1 连续分配，并与回答中的引用一致。系统不得只记录最初检索结果
却遗漏 Planner、Web/Agent retrieval、Critic 或 Repair 阶段实际展示给生成器的新证据。

系统异常也必须为该题保留一行：使用空回答并在 `trace.system_error` 中记录阶段、
异常类型和无敏感信息的消息。不能静默丢弃失败或 unresolved 样本。

## Standard writer

`nlp_final.team.team_config` 从正式 baseline 创建组员配置，因此默认 Top-K 为 10。
模块如需改变公共字段，必须显式覆盖；完整最终配置和哈希会写入 manifest。

`nlp_final.team.write_system_run` 负责：

- 固定题目顺序；
- 核对题目 ID 与指定 Smoke/Dev/Test 完整清单完全一致；
- 默认使用 Top-K 10 baseline，并记录任何显式覆盖；
- 防止覆盖已有输出；
- 检查 `Run` 类型和题目身份；
- 检查声明配置与 `Run.config_hash` 一致；
- 写入 evaluator 所需的 completed manifest；
- 计算完整 JSONL 的 `run_hash`。

示例：

```python
system_config = team_config(
    {
        "system": "hybrid-v1",
        "candidate_k": 50,
        "hybrid_weight": 0.5,
    }
)

await write_system_run(
    system,
    questions=questions,
    question_ids=splits["smoke"],
    output="outputs/systems/hybrid-v1/smoke.jsonl",
    system_id="hybrid-v1",
    config=system_config,
    split="smoke",
)
```

完整适配器见 `examples/teammate_system.py`。Writer 不负责关闭模型客户端；创建系统
的调用方仍需在运行结束后关闭自己的 HTTP、模型或数据库资源。

## Output namespaces

建议每个系统使用稳定、小写的 slug：

```text
outputs/systems/
├── classical-a0/
│   ├── smoke.jsonl
│   ├── dev.jsonl
│   └── test.jsonl
├── hybrid-retrieval-v1/
└── agentic-rag-v1/
```

不要让不同系统共享同一路径，不要用 `final`、`new`、`latest2` 等无法复现的名称。
模型、Prompt、组件版本和超参数进入配置/manifest，而不是全部堆进文件名。

## Integration sequence

1. 在独立分支实现模块和离线单元测试；
2. 运行 Ruff、pytest 和冻结校验；
3. 使用固定 Smoke 20 生成完整 JSONL；
4. 用共同 evaluator 评测 Smoke，确认协议和证据字段兼容；
5. 只在 Dev 180 上选择模块配置；
6. 将选中的系统配置冻结并记录哈希；
7. 全组确认后运行一次 Test 600。

Smoke 只证明系统和 evaluator 可以协同运行，不用来比较或选择模型。组员在 Smoke、
Dev、Test 三个阶段默认使用同一个 Top-K 10 baseline；需要改变时必须显式写入配置。
关闭新增模块时，组员系统应能复现 A0 的输入输出契约；不要求内部实现与
`Pipeline` 相同。

## Pull request checklist

- 离线测试和 Ruff 通过；
- 固定 Smoke 20 可以完整生成和评测；
- 没有提交密钥、原始数据、索引、缓存或逐题输出；
- 系统 ID、配置、Prompt 和组件版本明确；
- Gold 数据没有越过系统边界；
- `Run.hits` 等于生成器实际看到的证据；
- evaluator 和冻结文件未被意外修改；
- 结果声明写明 split、系统 ID 和 manifest。

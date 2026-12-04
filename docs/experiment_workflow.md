# Experiment workflow and freeze policy

## Stage 1: Smoke

固定 Smoke 20 用于检查从数据加载、索引读取、系统生成、JSONL/manifest 写出到
Judge 评测的完整流程。Smoke 成功的最低要求是：

- 20 个题目 ID 和顺序与 `data/splits.json` 一致；
- 每题都有一条 `Run`，失败样本也没有被删除；
- manifest 状态为 `completed` 且 `run_hash` 有效；
- evaluator 能读取全部 20 条并生成 summary；
- 没有因字段、引用 ID 或证据序列化错误导致的系统性失败。

Smoke 不用于模型或参数选择。任何组员新增模块后，都应使用相同 Smoke 划分检查接口。
组员的正式比较链路通过 `team_config` 默认继承 Dev 选定的 Top-K 10 baseline。
任何覆盖都必须显式进入配置和 manifest；Smoke、Dev、Test 的 ID 与顺序保持冻结。

## Stage 2: Judge acceptance

可靠性验收使用划分之外的 100 题人工盲标样本和同一生成文件上的两轮独立 Judge。
Judge 缓存关闭。每个指标分别计算有效样本量、混淆矩阵、一致率、Wilson 区间、
Cohen's Kappa、FPR/FNR 和两轮一致率。

当前验收已经通过并揭盲，只作为 evaluator 可用性的冻结证据。该批次不能再次用于
独立验收、Prompt 修改、模型选择或 Judge 调整。

## Stage 3: Dev ablation

所有模块选择只在 Dev 180 上完成。A0 的 Top-K 4/6/10 对照已经选择 Top-K 10。
组员系统应分别保存自己的 Dev 配置、输出 manifest 和精简报告；关闭新增模块时，
保持与 A0 相同的数据边界和 evaluator 契约。

## Stage 4: Test

Test 600 在以下条件全部满足后才运行：

- 数据划分、evaluator 和 A0 冻结校验通过；
- 所有参评系统的模块、Prompt、模型和参数完成冻结；
- 所有参评系统已通过 Smoke 集成检查；
- Dev 选择已经结束；
- 输出目录互不重叠；
- 全组确认 Test 只运行一次且不用于后续开发。

每个系统必须按 `data/splits.json["test"]` 的同一顺序生成 600 条。Test 完成后，
只允许汇总、统计和写报告；不能根据结果修改系统再重新运行。

## What is frozen

`configs/experiment_freeze.json` 固定：

- baseline、evaluation、Smoke 和 Dev 配置文件的 SHA-256；
- 配置解析后的语义哈希；
- Test 600 split 文件和语义哈希；
- 公开生成 Prompt 哈希；
- Dev 选择的最终 Top-K。

`python scripts/verify_experiment_freeze.py` 在无 API、无原始数据的环境中即可检查
这些共享文件。原始数据和本地索引由生成命令通过 dataset/corpus/index 哈希继续核对。

## Intentional protocol changes

如果全组决定修改冻结内容：

1. 在独立分支说明原因和受影响的历史结果；
2. 新增协议版本或 freeze ID，不覆盖旧记录；
3. 重新运行相应的离线测试、Smoke、Judge acceptance 或 Dev；
4. 在 PR 中由其他组员复核；
5. Test 开始后不再接受会改变系统输出或评分的协议修改。

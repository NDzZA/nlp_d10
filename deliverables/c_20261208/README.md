# C 部分交付入口（至爱）

本分支交付 C 的 Critic / Citation Repair 模块、A0+C 消融实验及8例人工案例复核。A、B分支保持独立，未改动 main。

## 队友从哪里开始

1. [先读交付说明](先读这里_C交付说明.md)
2. [人工抽查记录](人工抽查_给队友的记录.md)：已完成，属于辅助式定性复核，不是独立盲评，不据此计算总体准确率。
3. [代码和报告压缩包](D10_C_code_and_reports.zip)
4. [逐题运行结果压缩包](D10_C_run_artifacts.zip)：约25MB，包含生成/评分JSONL、manifest、证据、案例和调用记录。
5. [SHA-256校验值](checksums.json)

仓库内可直接阅读：

- 实现：`src/c_postprocessing/`
- 接入和运行说明：`docs/c_postprocessing.md`
- 结果摘要：`reports/c_postprocessing/`
- 人工复核：`reviews/c_manual_audit_20261208.md` 与同名 JSON
- 冻结配置：`configs/c_postprocessing_plan.json`、`configs/c_postprocessing_freeze.json`

## 完成范围

- Smoke20、Dev180、Test600：C0/C1/C2/C3均已生成和评分。
- Test 同轮结果：C0 Answer 349 / strict 126；C1 359 / 129；C2 342 / 130；C3 356 / 131。
- Dev 四组严格通过均为40/180，按预先记录的规则选择C0；未根据Test改选。
- 98项离线测试通过；1项FAISS测试受本机Windows应用控制阻止而排除，C的保存结果重放不依赖FAISS。
- API密钥、虚拟环境、缓存、原始数据及包含私人对话的记录不在交付中。

## FULL交接

A负责数据/Runner；B接Planner/Hybrid；C接Critic/Repair。FULL由三人共同联调。
目前完成的是A0+C独立消融；B+C FULL仍需B的最终配置和包含answer、hits的冻结生成输出。
不要依据已公开的Test结果修改模块、提示词或重新选择参数。

## 合并提示

源代码、配置、结果摘要和人工复核记录可合并到main。
`deliverables/c_20261208/`中的压缩包是团队交付快照；是否一并合入main由团队决定。
不要把本机.env或缓存加入版本控制。

# Developmental RSI

项目研究目标与边界以[科研宪法](RESEARCH_CONSTITUTION.md)为准。研究进展看可核查证据及减少的不确定性，不以代码量、commit 或排行榜成绩替代。

## 最新实验进展（2026-12-07）

Gemini 完成了规则迁移、SFT、KL-GRPO 及 draft/repair 消融；现有输出经 CPU 重核。共同评价路径下，1.5B 的最终强测通过数为：

| 条件 | MBPP /120 | HumanEval /60 | 合计 /180 |
|---|---:|---:|---:|
| 基座 | 51 | 24 | 75 |
| draft-only | 73 | 24 | 97 |
| repair-only | 67 | 28 | 95 |
| draft+repair | 78 | 32 | 110 |

混合比基座增加19.44个百分点；这是单种子、固定题、自定义评分下的真实训练增益。**尚未分离任务能力提升与反馈利用提升，也未证明持续 RSI 或发展门槛。** 早期规则迁移/SFT的负面与限定结果一并保留。

[复核报告](reports/GEMINI-TRAINING-PROGRESS-2026-12-07.md) · [实现快照](research/gemini_playbook_snapshot/README.md) · [原始产物及来源](evidence/GEMINI-2026-12-07/manifest.json)

无需模型、GPU 或下载即可重算：

~~~bash
node scripts/verify_gemini_progress.mjs
~~~

本次仅发布已完成结果，没有追加模型调用；EXP-001 独立评分仍 PENDING。下方治理与早期状态保留其历史边界；研究者后续明确简化的工作方式优先，旧流程不构成反复停工理由。

## 历史治理入口（保留）

新会话、恢复或上下文压缩后按以下顺序读取：

| 文件 | 唯一职责 |
|---|---|
| [RESEARCH_CONSTITUTION.md](RESEARCH_CONSTITUTION.md) | 稳定研究目标、原则、范围及变更权限 |
| [ROADMAP.md](ROADMAP.md) | 当前阶段、事实/有限结论/假设/STOP/候选 |
| [CURRENT_TASK.md](CURRENT_TASK.md) | 唯一当前执行范围、预算、验收及停止点 |
| [DECISION_LOG.md](DECISION_LOG.md) | 相关历史、正反证据、决策与批准状态；只追加 |
| [AGENTS.md](AGENTS.md) | 前审→执行→阶段检查→后审的强制执行协议 |

当前执行范围与关闭状态仅见 CURRENT_TASK.md；GOV-001 治理整合已交付。候选列表、自审 PASS、旧任务或可用 GPU 均不授予新实验权限。

## 早期研究状态与保留问题

- EXP-001 v4 已有 1600 份固定答案、4800 次调用；原评分与规则辅助自审分开，独立逐题评分仍 PENDING。不能据此得出纵向发展、元认知必要性或 RSI 结论。
- RSI 开发另有 249 次调用；四个工程 run 不是四代发展，失败和限定结果保留。
- DRSI-FEEDBACK-EVIDENCE-v1 只是未执行/未批准的工程候选；历史审查绑定迁移前章程，重新提出前须对齐现行治理。
- 详细数字、解释边界、旧提案 STOP 与证据链接统一见路线图，不在 README 另建排期。

保留的证据入口：[原实验报告](reports/EXP-001.md)、[CPU 自审](reports/EXP001-CPU-AUDIT-v1.md)、[独立审阅交接](docs/reviews/EXP-001-independent-handoff-2026-12-06.md)、[八维能力矩阵](reports/Developmental-RSI-capability-calibration-2026-12-06.md)、[原实验账本](EXPERIMENTS.md)。

## 工程复核的适用范围

封存包只读完整性检查（标准库，无模型推理）：

~~~bash
python scripts/verify_formal_result.py
~~~

该命令不确认标签语义真值或独立评分。全表精确重建使用其 --reproduce 选项，但当前存在已记录的冻结基线失败，不能据本页宣称全面复现通过；本轮治理不运行或修复该路径。

完整 CPU 工程测试在 Linux / Python 3.11 上按以下现有环境操作，仅在相应任务授权内使用：

~~~bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements-cpu.txt
python -m pip install --no-deps -e .
CUDA_VISIBLE_DEVICES="" HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1 python -m pytest -q -r s
~~~

精确代码 5c20f73 的[Linux CI](https://github.com/Faraday-2024/developmental-rsi-eval/actions/runs/47605291815)工程测试 242 通过/1 跳过，来源与证据检查通过；**整体 CI FAILURE**，失败于旧 EXP-001 全表冻结基线重建。实际记录见[ci_check.json](evidence/DRSI-CAPABILITY-CALIBRATION-v1/ci_check.json)。Linux 差异未量化；Windows 的微小 B1 差异不能直接充当 Linux 解释。缺题库的跳过和 Linux 专用测试限制均保留。TEST_DOUBLE 不能作为真实能力证据。

## 历史操作与复现材料

[原 EXP-001 v4 协议](docs/protocol_exp001_v4.md)、[原自审](docs/reviews/EXP-001-v4-review.json)及全部运行/失败记录保留。原批准只覆盖当时精确实例与范围，不因 clone、CI、历史命令或新端口而复用。实际批准秘密、权重、缓存、私有标签和机器凭据不进入源码仓库；需要保留原数据盘。

迁移前 README 的下载、实例路径、运行命令和历史状态见[801ba8c 固定快照](https://github.com/Faraday-2024/developmental-rsi-eval/blob/801ba8cfa8aaa4cf00ec60ec7efc4e12a9274c05/README.md)。它们仅是历史复现信息，不能覆盖当前任务书。旧章程/状态/审批入口已改为兼容链接，迁移影响见 DEC-GOV-002。

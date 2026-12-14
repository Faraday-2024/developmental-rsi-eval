# Developmental RSI

项目研究目标与边界以[科研宪法](RESEARCH_CONSTITUTION.md)为准。研究进展看可核查证据及减少的不确定性，不以代码量、commit 或排行榜成绩替代。

## SimPhys 四代实验复核（2026-12-14）

给定外部判错，双角色模型首次纠错分别从 9/46、11/46 提升到 21/46、19/46。用其教材训练相同起点的新学生，独立答题分别从 60/120、71/120 变成 56/120、64/120。首帧静态规则在测试集得到 120/120。尚未证明动态物理推理或后续学习能力提高。

[实验代码、复核结果和限制](research/simphys_v1/README.md) · [匿名配对数据](evidence/SIMPHYS-2026-12-14/paired.json)

```bash
python research/simphys_v1/verify.py
```

## RF7B 最终复核（2026-12-09）

课程训练在三个合成射频世界的原始历史 IoU 为 **0.67345**，stateless训练为 **0.44631**；有效输出90/90对59/90。共同有效59条的差仅+0.00091，主要观察收益是可靠性；错误先验+证据图条件仍有+0.05658的分数增益。
官方长历史仍失败，且直接RL缺236条评测。**结果可复核，代码有已确认的续跑/概率一致性/种子问题；未证明Developmental RSI机制。**

[审查报告](reports/GEMINI-RF7B-REVIEW-2026-12-09.md) · [原始源码及已知问题](research/gemini_rf7b_snapshot/README.md) · [结果与来源](evidence/GEMINI-RF7B-2026-12-09/manifest.json)

```bash
python scripts/verify_gemini_rf7b.py
```

本次仅发布已完成实验和事后核查，不新增模型调用。旧结果、失败及EXP-001独立人工评分PENDING均保留。

## Cycle2 评分与记录修复（2026-12-08）

[独立修复版](integrations/drsi_code_confirmation/README.md)固定大整数评分，先记录完整原文/Token IDs再评分，并绑定代码、数据、权重和参数后恢复。默认仅文件检查；旧结果不导入、不覆盖。它不能恢复旧Cycle2缺失的生成原文，也没有重新训练或重新评测。训练预算按采样组数表述，任务bootstrap不代替种子不确定性；[验证范围](integrations/drsi_code_confirmation/VALIDATION.json)。

## 集群交付代码修复（2026-12-07）

[PhysVLM bridge 修复版](integrations/drsi_physvlm_bridge/README.md)已完成18项CPU回归与8项Linux启动/故障检查，零跳过；[验收记录](integrations/drsi_physvlm_bridge/VALIDATION.json)。三个基准接口、评分解析、数据隔离、续跑身份与资源清理已修正。真实VLM/CUDA及导出重载仍需在目标机先跑有界smoke，本次没有新增正式实验。训练拒绝覆盖旧目录，尚不支持优化器断点续训。

## 此前进展：Step5–8 综合复核（2026-12-07）

Step5–8逐步加入共同错误集、去旧代码提示、匹配诊断格式、对比式训练、7B及自身错误对照。**原始记录可复核；尚未建立训练提高反馈利用能力或发展门槛的可靠证据。**

共同Step7解码/纠错流程下的最终强测通过数：基座105/180、旧混合114/180、新去旧代码107/180、新对比式118/180。新对比式对旧混合新增21/损失17题，净增4题（精确配对p≈0.627）。Step8自身错误上，新对比式具体反馈14/68、笼统19/68、错配7/68；优于错配不能单独证明真实反馈有收益。

[综合报告](reports/GEMINI-STEP5-8-REVIEW-2026-12-07.md) · [代码与使用边界](research/gemini_playbook_snapshot/README.md) · [结果/复核证据](evidence/GEMINI-STEP5-8-2026-12-07/manifest.json)

~~~bash
node scripts/verify_gemini_step5_8.mjs
~~~

各轮共享数据和部分原始输出，不是独立重复或纵向发育代际。Step7改了解码/纠错流程，不能拿下方早期75/180直接对比118/180归因于新训练。当前建议是先验证反馈新增信息与有效上限，再决定下一次训练；本次仅发布既有结果，没有新增模型调用。

## 先前训练结果：Step3–4（保留原口径）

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

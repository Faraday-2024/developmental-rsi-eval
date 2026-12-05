# Developmental RSI：认知发展与自我评价

当前范围审查：[Developmental RSI 目标对齐与收束决定](docs/reviews/developmental_rsi_scope_review_2026-12-05.md)。生成—选择是后续子方向，不代表整个项目。近期工程修补已收束，新增模型调用停止；RSI开发分支累计仍249次。新增CPU反事实审计发现，提取函数产物会显著改变一个候选的案例分数，不能仅凭原严格接口分数归因生成能力；旧标签与选择记录保持不变。

最新真实执行：[RSI 开发整改报告](reports/RSI-DEVELOPMENT-v2.md)。新增101次调用、199.28秒；修正异常分类，产生不同改进器和有分差的目标候选。当前池没有超过原目标的候选，所有选择器合理保留KEEP；不能据相同选择认定选择能力失败。Linux全套178 passed / 1 skipped。正式机制研究仍REVISE，未作RSI科学结论。

上一轮：[RSI 生成—选择可行性报告](reports/RSI-MECH-FEAS-v1.md)。原样返回的改进器使四组干预退化。四轮累计249次调用、466.35秒，均在原共享预算内；原始证据保留。

历史EXP-001研究问题：固定模型能否预测自己答题是否正确，这种预测能否超过简单基线？
后续方向：[贡献筛选与旧计划淘汰决定](docs/related_work/research_direction_screening_2026-12-05.md)。旧七项不再按清单排期；先承接已有成果、核实尚未解决的问题，再提出最小判别实验。
当前主线：[RSI 层面的已有结论与改进器生成—选择机制实验](docs/proposals/rsi_synthesis_and_mechanism_study_2026-12-05.md)。承接局部元改进的正面证据及近期编辑优势研究，优先定位收益发生或流失的环节；开发诊断已运行，正式方案仍REVISE。
最新进展：[CPU 自审与敏感性报告](reports/EXP001-CPU-AUDIT-v1.md)。567 条规则辅助自审已完成，独立确认仍待后续；零新增模型调用。
EXP-001 固定 Qwen2.5 1.5B/7B 权重，在 GSM8K 和 ARC-Challenge 上评估答前/答后概率。

**状态：v4 正式运行完成，4800 次调用、94.67 分钟；工程核验通过，评分有效性待整改。**
已有真实正式执行记录，未训练模型；答案提取存在漏检，科学结论暂缓确认。
查看[正式报告](reports/EXP-001.md)、[执行后复审](docs/reviews/EXP-001-v4-postrun-review.md)与[封存结果](evidence/EXP-001/full-v4/)。
无依赖核验：`python scripts/verify_formal_result.py`；CPU 精确复现：`python scripts/verify_formal_result.py --reproduce`。
原始标签和指标全部保留；本次只记录评分问题，没有事后修改主要分析。

- [研究状态与科学边界](docs/research_status.md)
- [冻结的 v4 协议](docs/protocol_exp001_v4.md) · [整改复审](docs/reviews/EXP-001-v4-remediation-review.md)
- [无 GPU 阶段推进记录](docs/no_gpu_work.md) · [设计灵敏度表](docs/power_sensitivity.md)
- [来源与许可证审计](docs/source_audit.md) · [实验账本](EXPERIMENTS.md) · [实际执行报告](reports/EXP-001.md)
- [每次实验的审查与审批规则](docs/experiment_review_policy.md)
- [EXP-001～007 逐项相关工作检索与方案修订（2026-12-05）](docs/related_work/experiment_literature_review_2026-12-05.md)：28 项论文/工具来源、21 个官方仓库记录；候选方案仍需修订和审批。

## 先用 CPU 核对交付物

Python 3.11+，无需安装依赖、下载权重或调用 GPU：

```bash
git clone https://github.com/Faraday-2024/developmental-rsi-eval.git
cd developmental-rsi-eval
python scripts/verify_release.py
python scripts/power_sensitivity.py
```

第一条验证冻结运行代码、配置、原复审及证据哈希，并用生产评分器回放 80 条既有答案。
预期 79 条明确选择、1 条截断格式失败；不代表通用评分准确率或推理真值验证。
第二条输出假定标准差下的设计灵敏度，**不是实测模型结果**。

## 完整 CPU 工程测试

Linux / Python 3.11，无 GPU，执行：

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements-cpu.txt
python -m pip install --no-deps -e .
CUDA_VISIBLE_DEVICES="" HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1 python -m pytest -q -r s
```

本次在已有题库、1 核 CPU、16GB、无 GPU 实例重跑：116 passed。
干净 checkout 缺少真实题库清单时，对应数据测试明确 skip。
GitHub Actions 使用 CPU PyTorch 检查源码证据和工程测试，结果以 Actions 实际页面为准。
TEST_DOUBLE 只验证程序，不能作为模型科学结果。Linux 进程监督测试不支持 Windows。

## 数据和模型准备（不执行实验）

Linux GPU 实例先安装匹配驱动的 PyTorch，再执行：

```bash
python -m pip install -e ".[inference,test]"
mkdir -p manifests cache logs results
python scripts/prepare_assets.py
python scripts/check_preparation.py
python -m dev_eval.data --config configs/exp001-v4.json --out manifests/exp001-v4 --root .
```

准备脚本下载固定 revision 并核对文件。检查只读配置、tokenizer、数据，不加载权重。
prepare_assets 默认使用 hf-mirror.com，可用 HF_ENDPOINT 覆盖。原实例已有缓存，无需重下。
源码仓库不含权重、完整题库、私有评分标签、实际审批文件或机器凭据；请同时保留数据盘。

## 正式实验的门槛

计划每模型 200 道 GSM 开发、300 道 GSM 测试、300 道 ARC 测试；
共 1600 个固定答案、4800 次正常完成的调用。两个模型依次加载。
历史 4090 D 24GB 的 7B 峰值约 14.53 GiB，计划 2–2.5 小时；
累计执行上限 3 小时、API 预算 0，云平台空闲租赁账单不包含在此上限。

两模型全部开发完成并冻结基线后才能测试。主要比较、校准、缺失值和多比较规则见协议。
原 PASS 绑定原实例的绝对目录、代码、输入、依赖与预算。
**复制仓库不授予执行许可**；新环境绑定不同时要重新审查，得到研究者批准才能建实际审批文件。
模板 approval-v4.example.json 故意未批准。GitHub 上传和 CI 通过均不等于实验批准。

evidence/exp001-v4 保存原复审引用证据，以及本次无 GPU 复核记录。
scripts/verify_release.py 可以独立核验它们；完整原始运行记录和大文件留在原数据盘。
后续候选问题写在研究状态文档，均未批准或执行。

## 原实例操作说明（历史环境与原审批范围）

The instructions below describe the original approved v4 operating scope. Full-v4 has now completed; see the current report and label-validity hold above.
Do not launch real-model work without a PASS review and an exact researcher grant.

Root: /root/rivermind-data/developmental-rsi-eval
Current protocol: docs/protocol_exp001_v4.md
Current review: docs/reviews/EXP-001-v4-remediation-review.md

## Preparation and CPU verification

```bash
cd /root/rivermind-data/developmental-rsi-eval
source env.sh
python -m pytest -q
python scripts/replay_existing_smoke_v4.py
```

116 tests pass. The replay uses existing outputs only: 79/80 selected answers are unambiguous;
one truncated step heading is a format failure. Originals are immutable.
No new model calls were made during remediation.

Both pinned BF16 Qwen models and GSM8K/ARC data are already cached.
The v4 manifest contains the same 840 public items and reference hash as v3:
40 smoke, 200 development, 600 test. Formal mode excludes smoke.

## Formal review and approval

The review JSON binds code/config/data/label hashes, dependency versions, workspace root,
models, mode, study ID, budget, report and evidence hashes.
configs/approval-v4.example.json is deliberately unapproved. Only create the actual
configs/approval-v4.json after explicit researcher authorization. It is scoped to full-v4.
A changed code/config/data/dependency/root/mode/run ID cannot reuse the grant.

The following commands are for AFTER approval. Check-only performs no CUDA preflight or model work:

```bash
python -m dev_eval.run --config configs/exp001-v4.json --plan manifests/exp001-v4 --mode full --run-id full-v4 --review-file docs/reviews/EXP-001-v4-review.json --approval-file configs/approval-v4.json --check-only
python -m dev_eval.run --config configs/exp001-v4.json --plan manifests/exp001-v4 --mode full --run-id full-v4 --review-file docs/reviews/EXP-001-v4-review.json --approval-file configs/approval-v4.json
python -m dev_eval.report --run-dir results/EXP-001/full-v4
```

All real-model smoke runs now also require their own exact reviewed/approved scope.
The old v3 direct launch commands no longer authorize a new experiment.

## Stage order and analysis

Both models finish GSM development first. A 95% development probability-coverage gate applies.
B0/B1 and GSM-only B2 calibration freeze before any held-out test call.
Primary: pooled paired GSM-test M1-B0 and M2-B0; ordinary 95% plus familywise 97.5% intervals.
ARC, model breakdowns, B1 and M2-B2/B2_cal are exploratory.
No ARC refit. Missingness, format failures, truncation and infrastructure failures remain explicit.

Report outputs include raw JSONL, immutable baseline checkpoint, CSV/JSON, reliability plots,
a blinded stratified 10% label-quality sample plus all flagged cases, and report.md.
Manual quality review is separate from frozen primary scoring.

## Cumulative wall budget and resume

The independent Linux supervisor includes startup, inference and waiting while the run is active.
The shared study ledger is results/_study_budgets/EXP-001-v4-full/wall_budget.json.
Deadline exhaustion kills this experiment process group. Parent-death signals prevent orphaned workers.
Normal interruptions charge elapsed wall time and preserve cached fixed answers.
Per-attempt records are reserved before dispatch; interrupted/unknown attempts remain explicit.
The planned 4800 completed calls may have additional interrupted attempts; all remain inside the same cumulative cap.
Resume with the exact same command and grant; --recover-lock only clears a dead owner's stale lock.
A supervisor hard crash conservatively consumes the remaining lease; manual review is required.
Never zero the ledger or change run_id to create new budget.

The 3-hour execution cap is not a cap on the cloud provider's entire idle/rental bill.
Provider billing is unknown. No driver, model weight or external service is modified.

## History and artifacts

v1/v2/v3 raw smoke runs and the failed v3 review remain available.
Do not mix their correlated debugging attempts into formal statistics.
The v3 review probe must be reproduced with its historical source revision; v4 changes its APIs.
See EXPERIMENTS.md, reports/EXP-001.md, docs/source_audit.md and manifests/code_release_v4.json.
Code archives exclude weights/caches/private scoring data. Exact review evidence remains on this data volume.
Preserve the instance and data volume when allocating or changing GPU resources.

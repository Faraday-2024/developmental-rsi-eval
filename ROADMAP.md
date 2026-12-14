# Developmental RSI 科研路线图

2026-12-14 更新（Asia/Shanghai）。目标见[科研宪法](RESEARCH_CONSTITUTION.md)，本轮范围见[当前任务书](CURRENT_TASK.md)。候选建议不授予实验权限。

## 当前状态 · SimPhys 纠错与后续学习

[四代实验和复核](research/simphys_v1/README.md)显示，在明确排除错误选项后，两组第四代双角色模型首次改对更多。用其材料训练的同起点学生独答分别少对 4、7 题，尚无稳定的教学增益。首帧位置规则在全部 1,048 个场景上可解，不能以此认定掌握了动态物理。当前建议先核对相同题目的解释质量，再决定是否隔离教材内容对后续学习的作用。没有批准或启动新实验。

## 此前状态 · RF7B 结果归档，机制仍未分离

更新：2026-12-09。Gemini完成同一7B基座的三种训练方案；课程合成原始历史IoU0.67345对stateless0.44631，共同有效59条差仅0.00091；错误先验+证据图增益0.05658。支持限定任务可靠性与表现改善，尚非学习能力发展机制。官方原始历史最后阶段仍0，直接RL236条未完成；续跑、概率一致性和种子问题保留为REVISE。[报告](reports/GEMINI-RF7B-REVIEW-2026-12-09.md)、[可重算证据](evidence/GEMINI-RF7B-2026-12-09/manifest.json)。

研究价值是获得可定位的可靠性信号与失效边界；未证明先决能力或课程顺序的必要性。若研究者选择下一实验，需要先修订实现，并控制监督目标与实际预算，增加阶段能力测量；本次不执行。原始实验、负面结果及EXP-001独立评分PENDING保留，长期目标不变。

## 此前状态：Step5–8 诊断链完成并归档

Step5–8的共同错误/提示/训练/规模/自身错误对照已复核。新对比式118/180对旧混合114/180仅为探索信号；7B匹配诊断与自身错误也未建立稳定的具体反馈净收益。不得把复用数据记成独立复现或把源码步骤当发育代际。[综合报告](reports/GEMINI-STEP5-8-REVIEW-2026-12-07.md)、[证据](evidence/GEMINI-STEP5-8-2026-12-07/manifest.json)。

工程资产、失败与旧结论继续保留；任务分数、修复行为及反馈内容收益分别测量。当前建议优先验证任务中的必要新增信息和有效上限，不凭点估计扩大复合奖励训练；这只是建议。本轮为已完成成果的Git交付，没有新增实验。长期研究目标、EXP-001独立评分PENDING及旧原始记录均不变。

## 此前状态：Step3–4训练增益，机制待分离

Gemini 已完成规则/迁移/SFT/GRPO/单支消融。共同180题评价上，基座75、draft-only97、repair-only95、混合110；单种子条件下混合相对基座新增43/损失8。真实任务得分增益可由保存输出重核，不再以早期小pilot代表全部现状。修复/照抄比率的失败子集不同；能力依赖、持久学习能力和持续RSI仍未证实。[复核报告](reports/GEMINI-TRAINING-PROGRESS-2026-12-07.md)与[来源](evidence/GEMINI-2026-12-07/manifest.json)是本次进展入口。

当前工作是已完成结果的发布；不追加正式实验，不干预正在运行的其他工作。候选下一步是复用检查点做共同错误集的反馈对照，尚未执行。研究者已明确简化旧流程，以下候选/STOP与阶段文字保留为历史裁定，不能覆盖最新明确授权。

## 1. 长期目标与当前阶段

研究 AI 学习能力的形成、变化、依赖关系及边界，服务 Developmental RSI 长期目标；不预设固定阶梯或元认知优先。

当前阶段：受控评估与已有技术适用性验证。原 Pythia 固定设计/实现及旧 STOP 保留，EXP-001 独立审核仍 PENDING。研究者提供 30162 的 4090D 并明确要求直接执行后，DRSI-PLAYBOOK-PILOT-v1 已完成一次固定 10 获取+15 后续的真实比较：无经验强测 11/15、原始片段及规则均 12/15，两经验臂正确集合相同；3 条提炼规则中出现与反馈相反的个案。现有结果不支持规则的额外收益，亦不证明一般无效或发展型 RSI。见[报告](reports/DRSI-PLAYBOOK-PILOT-v1.md)、[证据](evidence/DRSI-PLAYBOOK-PILOT-v1/raw_index.json)、DEC-PB-003～004；本任务完成即停。

## 2. 已证实的记录事实与有限结论

以下数字是已有记录的整理，不是本轮新增运行。历史实验账本继续保留在[EXPERIMENTS.md](EXPERIMENTS.md)，本页不替代它。

| 类型 | 已有工作及真实结论 | 证据与边界 |
|---|---|---|
| 记录事实 | EXP-001 v4：两个固定 Qwen2.5 模型，1600 份固定答案、4800 次调用，5680.31 秒，无训练 | [协议](docs/protocol_exp001_v4.md)、[原始包索引](evidence/EXP-001/full-v4/index.json)、[报告](reports/EXP-001.md)。静态横截面，不是发展轨迹 |
| 有限条件结论 | 原评分下合并 GSM 的 M1−B0 为 +0.079460，M2−B0 为 +0.012584；两主比较均未支持自评优势 | [冻结摘要](evidence/EXP-001/full-v4/summary.json)、[结论边界](reports/Developmental-RSI-research-status-2026-12-06.md)。Brier 差越低越好；97.5% 区间分别 [0.044736,0.110531]、[−0.004933,0.030112]。标签提取包含格式影响，不等于普遍缺乏元认知 |
| 记录事实/有限结论 | 规则辅助自审 567 例，559 可提取、8 未决，情景标签 47 例 0→1（15 开发、32 测试） | [自审报告](reports/EXP001-CPU-AUDIT-v1.md)、[来源索引](evidence/CPU-AUDIT/exp001-v1/release_index.json)。实现者事后自审，不是独立评分 |
| 有限条件结论 | 自审局部替换并重拟合开发基线后，两主比较仍未支持优势（+0.099373、+0.020030） | [敏感性](evidence/CPU-AUDIT/exp001-v1/sensitivity.json)。1033 份未审测试答案及 8 条未决保留原标签；区间不覆盖全部标签与开发不确定性，不是全量更正成绩 |
| 记录事实/局部工程结论 | RSI 四个开发 run 累计 249 次调用；v2b 可见开发池没有候选超过 KEEP | [可行性](reports/RSI-MECH-FEAS-v1.md)、[整改](reports/RSI-DEVELOPMENT-v2.md)、[范围审计](docs/reviews/developmental_rsi_scope_review_2026-12-05.md)。退化干预和产物接口限制解释；四个工程版本不是四代发展 |
| 有限工程结论 | 源码复用/共同反馈兼容的限定 CPU 检查关闭，6 组最终 TEST_DOUBLE 控制通过 | [限定复审](docs/reviews/DRSI-reuse-compat-v1-review.json)。18 stub 调用/完整检查，两次合计 36；早期不含历史的临时 PASS 已排除。不是上游完整复现或能力证据 |
| 真实工程 pilot / 有限观测 | 固定 7B，10 获取+15 后续，72 次生成；无经验强测 11/15，原始片段及规则均 12/15，首轮与最终相同 | [报告](reports/DRSI-PLAYBOOK-PILOT-v1.md)、[逐题与校验](evidence/DRSI-PLAYBOOK-PILOT-v1/paired_outcomes.json)。规则无额外观察收益，3 条中有错误归因/反向规则个案；小样本与信息差异未排除，非一般无效、发展或物理迁移证据 |

**目前没有可靠的发展型 RSI 科学结论。** 上述静态及工程结果没有建立学习能力形成、能力因果依赖、保持、迁移或持续递归增益。

## 3. 已解决与尚未解决的问题

已解决到明确范围：正式运行与原始产物已封存；原评分和规则自审口径已区分；部分评分/接口缺陷已定位；若干缺乏额外判别价值的独立科学提案已经停止。

尚未解决：

- EXP-001 独立逐题评分仍为 **PENDING**。研究者愿意承担，现有 567 例重编码交接包是 PREPARED_NOT_SCORED；不因外部工程审查而记为完成。[交接说明](docs/reviews/EXP-001-independent-handoff-2026-12-06.md)、[交接状态](evidence/DRSI-CAPABILITY-CALIBRATION-v1/independent_review_handoff.json)。
- 本项目尚未测得同一系统的纵向能力发展、监控对调节的因果作用、获得方法的保持/迁移或学习效率改善。未知不是已确认瓶颈。
- 自审不能提供评分独立性；即使现有审计样本审核完，也不自动确认全部测试标签。扩查或重新评分须另批，不重生成答案追求正结果。
- 旧 EXP-001 全表精确重建仍有工程限制，不能写成全部复现通过（见下表）。

## 4. 当前瓶颈及证据

| 瓶颈/不确定性 | 已有证据 | 与长期目标的关系及边界 |
|---|---|---|
| 测量有效性与独立裁定缺口 | [原评分缺陷](evidence/EXP-001/full-v4/label-validity-review.json)、独立交接仍待评分 | 防止将格式/提取失败解释为认知能力不足；这是证据瓶颈，不是“元认知是必要条件”的证据 |
| 候选质量与受限产物/反馈接口 | 开发报告和限定兼容性复审 | 影响后续能力测量的可解释性；不据此无限扩展改进器或平台 |
| 全表精确重建失败 | [Windows 核验记录](evidence/DRSI-RESEARCH-CLOSURE-v1/exp001_evidence_receipt.json)、[精确 Linux CI 记录](evidence/DRSI-CAPABILITY-CALIBRATION-v1/ci_check.json) | Windows 两个 B1 斜率差异最大 1.11×10⁻¹⁶，B0/主比较一致。5c20f73 的 Linux 工程测试 242 通过/1 跳过，但整体 CI 失败于旧冻结基线校验；Linux 差异未量化，原因未定位，不改旧 guard 冒称解决 |
| 等信息反馈下的阶段差距及其可补偿环节 | [设计](docs/proposals/DRSI-feedback-mechanism-v1.md)、[固定实现](scripts/feedback_mechanism_run.py)、[CPU检查](evidence/DRSI-FEEDBACK-MECHANISM-v1/runtime_checks.json) | 仍是未测的候选问题，不是已证实的全局瓶颈；实现者自审PASS_FOR_RESEARCHER_REVIEW，实际模型/GPU兼容性、实例/价格/停机及执行批准待确认 |
| 本配置经验提炼的忠实性 | [真实个案](evidence/DRSI-PLAYBOOK-PILOT-v1/rule_audit.json)、[完整请求/输出](evidence/DRSI-PLAYBOOK-PILOT-v1/calls.jsonl.gz) | 新 GPU 执行阻碍已解除；提炼规则可与已核验反馈相反。这是此实现的可定位问题，不是全局认知瓶颈或必要能力证明；个案自审非独立裁定，因果影响未分离 |

## 5. 已有研究可直接采用的答案与资源

已有[八维能力矩阵](reports/Developmental-RSI-capability-calibration-2026-12-06.md)及其[主源/资产阅读范围](evidence/DRSI-CAPABILITY-CALIBRATION-v1/source_and_asset_review.json)继续复用，不重建一份能力账本。

人类成分/纵向研究、模型监控与训练阶段比较、CRITIC/SCoRe 的反馈结果、TRACE/LongMemEval 的保持与记忆评测、MAML/CL-bench 的适应与迁移、Pythia 检查点均有可采用的条件性答案或资源。具体原文、访问范围及不可外推之处见[研究收束报告的已有工作表](reports/Developmental-RSI-research-status-2026-12-06.md)和能力矩阵。它们不等于本仓库已复现，也不共同证明一条固定认知阶梯。科学新贡献排查与必要工程适用性验证分别处理。本轮进一步采用SCoRe关于首轮/纠错分离及错误分布变化的已有结果，确认RISE迭代不等于连续权重发展，静态核实了受控反馈官方实现与Pythia轨迹资源；详情见[本轮核查](docs/reviews/DRSI-feedback-admission-v1.md)。这些是原研究的条件性证据，不是本项目新增实验发现。

## 6. 尚未验证的假设与未执行候选

| 状态 | 问题 | 长期目标关系与进入条件 |
|---|---|---|
| 未验证假设 | 能力存在某种依赖，或监控变化独立促进反馈利用与调节 | 可能解释学习能力形成；需要干预、竞争解释、学习载体和保持/迁移测量，不从相关曲线推因果 |
| 候选 A；本轮准入STOP，未执行/未批准 | DRSI-FEEDBACK-EVIDENCE-v1：同源 SFT/DPO 检查点的被动反馈证据/表示适用性 | 原可支持局部接口选择，但本轮未绑定该接口的具体后续用途，主要比较也不回答发展问题，故不进入排期；不是工程创新性否决。旧自审仅 PASS_FOR_RESEARCHER_REVIEW；536 前向、1 小时/15 元未分配。[方案](docs/proposals/DRSI-feedback-evidence-v1.md)、[旧自审](docs/reviews/DRSI-feedback-evidence-v1-review.json) |
| 候选 B；未立项 | 明确学习载体后研究干扰下的知识保持 | 与累积学习有关；先采用 TRACE/LongMemEval，未确定载体/干扰/预算，不建设记忆平台 |
| 候选 C；未立项 | 新规则的跨任务迁移与少样本适应 | 与学习方法适用范围有关；先排除基础能力地板与格式熟悉，复用已有资源，不自动换题库续跑 |
| 候选 D；设计/实现交付，正式实验未批准/未执行 | DRSI-FEEDBACK-MECHANISM-v1：同一Pythia预训练轨迹上，等逻辑信息的NEG/LABEL/MAP哪种教学支架补偿阶段差距 | 研究外部教育代做哪些计算、依赖是否随训练变化；不重证通用反馈有效，不唯一定位内部机制。384固定episode、两个检查点；9288样本/2小时/30元仅提议。配置/材料/版本已绑定，实际GPU/实例/计费/平台停机仍待绑定；12GiB限额明确为PyTorch分配器而非总进程硬隔离，须研究者接受。[运行说明](docs/proposals/DRSI-feedback-mechanism-v1-operations.md)、[自审](docs/reviews/DRSI-feedback-mechanism-v1-review.json) |
| 候选 E；单次工程 pilot 完成，未扩展 | 固定模型能否提炼并在后续任务利用经验规则 | 已获有限真实观测：规则与原始片段表现相同、均比无经验多通过1题，经验提炼忠实性存在反例。基于此不扩大自动提炼，不判整条路线无效；新机制/保持/物理迁移仍未知。[方案](docs/proposals/DRSI-playbook-pilot-v1.md) / [结果](reports/DRSI-PLAYBOOK-PILOT-v1.md) |

A 的旧自审绑定了迁移前章程，继续原样保留。STOP是当前必要性/优先级裁定，不宣称探针无用或该领域问题已全部解决；以后有具体工程用途可另提，不要求论文创新性，也不自动重启。历史绑定迁移见 DEC-GOV-002，证据见[立项核查清单](evidence/DRSI-FEEDBACK-ADMISSION-v1/source_review.json)。D不是A的更名：它增加了阶段×等信息表示交互、明确规则控制与竞争解释，但仍需研究者判断这一有限子问题是否值得投资；未获科学新颖性认证或运行权限。

## 7. 已排除的当前独立提案

| 关闭对象 | 依据与限度 |
|---|---|
| 旧 EXP-001R、EXP-002～007 通用能力排期 | [排重决定](docs/related_work/research_direction_screening_2026-12-05.md)。撤出队列，不删除资产或禁止必要工程复用 |
| N1 诊断→编辑优势 | [STOP](docs/reviews/N1-admission-review-2026-12-05.json)。宽泛主张被近邻覆盖，当前无充分新增判别预测 |
| 前瞻谱系/来源匹配 | [STOP](docs/reviews/DRSI-prospective-admission-v1-review.json)。估计量可测，但当前新增解释、精度和全成本不足 |
| 更高阶选择信号 | [STOP](docs/reviews/DRSI-selection-signal-screen-v1-review.json)。已有元效用/后代潜力方法，当前额外层级缺少实质新增机制 |
| 自更新后经验复评 | [STOP](docs/reviews/DRSI-revaluation-admission-v1-review.json)。限定资产未绑定完整合格组合，当前方案未充分区别于已有更新/探索/重启 |

这些是指定提案的投资/准入决定，不是全领域不可能性证明或完全重复的证明。改名、拿到 GPU、加世代不能自动重启；有实质新证据再交研究者决定。历史细节见 DEC-HIST-004～008。

## 8. 进入下一阶段所需证据

候选 D 若获研究者选择，仍按原 scope / 预算与资格门控单独审核；本轮不替它取得运行权限。候选 E 的真实小规模执行已完成；下一步仅建议复核现有规则及成熟校验方法，由研究者判断是否需要“可信诊断/规则”对照，不自动增加样本或模型。若选择证据维护，独立评分保留逐题原裁定、分歧和覆盖限制，不重生成 EXP-001。

新实验不以完成全部候选能力或独立评分作为普遍发育前置；D/E 不依赖 EXP-001 标签。工程复用不要求科学新颖性，但不冒充机制发现。本轮已完成，GPU 推理进程已退出；结果归档/Git交付后停止，等待研究者决定下一项任务。

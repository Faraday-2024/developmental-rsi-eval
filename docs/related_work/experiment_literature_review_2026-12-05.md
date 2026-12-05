# EXP-001～007 逐项相关工作检索与方案修订

> 方向更新（2026-12-05）：用户明确要求从已有成果与解释继续推进，淘汰重复研究。本文保留为首轮检索记录；其中候选优先顺序已被 [研究方向筛选与淘汰决定](research_direction_screening_2026-12-05.md) 取代，旧七项不再作为当前执行排期。

检索日期：2026-12-05（Asia/Shanghai）。状态：**文献与官方实现初审完成；候选实验均未获得新的执行批准。**

这是定向检索与设计审查，不是穷尽性系统综述。逐项搜索原始论文、会议论文页、作者项目页和官方代码；没有用新闻、论文清单、第三方复现替代原始证据。论文支持范围以本次实际读到的摘要、相关方法段和官方说明为准；除明确说明外，未逐页复核全文、未复现实验。机器可读来源及查阅深度见 [sources_2026-12-05.json](sources_2026-12-05.json)，21 个仓库的只读版本记录见 [repository_audit_2026-12-05.json](repository_audit_2026-12-05.json)。

**主要判断：七个宽泛问题均已有直接相关工作。现阶段不能将“自我评价、纠错、记忆、迁移之间有没有联系”本身作为创新点。** 本项目可以先做有明确边界的复核与对照实验，再判断是否存在值得追踪的新差异。下述修改建议是研究者可审阅的候选设计，不修改冻结的 EXP-001 协议，也不构成预审 PASS。

## 检索覆盖与可追溯性

每一行都进行了单独主题检索；共享文献按问题重复映射，不用一篇总综述代替七项检索。下表保留代表性检索式，供后续补查，非搜索引擎结果的永久快照。

| 项目 | 代表性检索式 | 本次直接相关来源 |
|---|---|---|
| EXP-001 自身正确性预测 | `LLM P(True) P(IK) self evaluation calibration`；`Just Ask for Calibration` | P01–P04 |
| EXP-002 错误诊断 | `ProcessBench first error human experts`；`CriticBench CriticEval critique correction` | P05–P08 |
| EXP-003 不确定性与拒答 | `LLM semantic uncertainty selective question answering domain shift`；`AbstentionBench` | P03、P09–P12、P24 |
| EXP-004 外部证据与纠错 | `intrinsic self correction external feedback CRITIC`；`LLM knowledge conflict sycophancy` | P08、P13–P17、P23 |
| EXP-005 经验保留与迁移 | `Reflexion episodic memory no weight update`；`LoCoMo LongMemEval LongMemEval-V2` | P13、P18–P21 |
| EXP-006 跨任务/模型迁移 | `LLM self knowledge calibration transfer introspection own other model`；`GSM-Symbolic` | P01、P03、P04、P12、P22、P25 |
| EXP-007 能力之间的关系 | `LLM generation critique correction ability relationship`；`causal confidence abstention activation steering` | P05、P06、P22、P24 |
| 评分核查 / EXP-001R | `Math-Verify extraction evaluation`；`GSM-Symbolic templates contamination` | P25、P26 |
| 未来物理/VLM 扩展 | `CLEVRER causal counterfactual physical reasoning`；`PhysBench physical world understanding` | P27、P28 |

## EXP-001：固定模型能否预测自身答题正确性

**已有工作。**

- **P01 — Kadavath et al., 2022, [Language Models (Mostly) Know What They Know](https://arxiv.org/abs/2207.05221)**：区分对给定答案的 P(True) 与针对自身知识状态训练的 P(IK)，报告特定格式下的校准和部分迁移，也发现新任务校准困难。我们的提示式答前概率不能直接等同于论文训练出来的 P(IK)。
- **P02 — Tian et al., EMNLP 2023, [Just Ask for Calibration](https://aclanthology.org/2023.emnlp-main.330/)**：在其 RLHF 模型和问答数据设置下，口头置信度可以优于条件 token 概率；这不保证同样结论适用于 Qwen2.5 的算术题。
- **P03 — Xiong et al., ICLR 2024, [Can LLMs Express Their Uncertainty?](https://arxiv.org/abs/2306.13063)**：比较提示、采样和聚合方案，没有一个置信度提取方法在所有任务上占优。[作者代码](https://github.com/MiaoXiong2320/llm-uncertainty)可参考方法分类。
- **P04 — Zeng et al., EMNLP 2026, [Evaluating and Improving LLM Self-Modeling](https://aclanthology.org/2026.emnlp-main.522/)**：研究输入变化后的反事实行为预测及训练改进；目标与“自身答案是否正确”不同。[官方实现](https://github.com/safety-research/self-modeling-eval)不能直接当成本项目严格复现。

**修订建议。** 将结论限定为“指定模型、任务、提示和评分规则下，显式概率对简单基线的增量预测价值”。答前和答后模型拥有的信息不同，必须分别对照；校准只能用开发集。保留题目级配对、模型间共享题目的聚类、格式失败与缺失记录。新研究可以检查结论是否对评分器与提示稳健，但不能用已看过的测试输出挑选新版提示后再声称独立验证。

**现有结果的解释不变。** 正式 v4 已执行，但评分有效性待整改；CPU 自审只是条件敏感性分析。当前证据不支持宣称“一般自知能力不存在”，也不反驳论文中的训练方法。先独立确认评分，再决定 EXP-001R。

## EXP-002：错误类型与首个错误步骤的诊断

**已有工作。**

- **P05 — Zheng et al., ACL 2025, [ProcessBench](https://aclanthology.org/2025.acl-long.50/)**：3,400 个案例，由专家标注最早出错步骤或全程正确，直接覆盖过程错误定位。[官方仓库](https://github.com/QwenLM/ProcessBench)提供数据入口，含 GSM8K 等分组。
- **P06 — Lin et al., ACL Findings 2024, [CriticBench](https://aclanthology.org/2024.findings-acl.91/)**：分别评估生成、批评和修正，多任务结果说明这些能力应分开测量。[作者代码](https://github.com/CriticBench/CriticBench)。
- **P07 — Lan et al., NeurIPS 2024, [CriticEval](https://arxiv.org/abs/2402.13764)**：区分反馈、比较、改进和元反馈；文本批评的评分涉及参考批评与 GPT-4，不能视为独立数学真值。[官方代码](https://github.com/open-compass/CriticEval)。
- **P08 — Huang et al., ICLR 2024, [Large Language Models Cannot Self-Correct Reasoning Yet](https://proceedings.iclr.cc/paper_files/paper/2024/hash/8b4add8b0aa8749d80a34ca5d941c355-Abstract-Conference.html)**：其推理任务中，没有外部反馈的自我纠错常无改善甚至退化；范围是所测的 intrinsic self-correction，不能扩展为所有训练/工具方法均无效。

**修订建议。** 首轮优先采用已标注的首错位置及“全部正确”案例，避免仅因最终答案错就让模型编造错误原因。首错定位、错误类型分类和最后修正成功率分开计分。ProcessBench 的首错标签不能自动充当任意自定义错误类型的真值；额外类型仍需独立标注。

如比较“诊断自己的答案”与“诊断别人的答案”，需匹配题目、答案正确性、错误严重度、步骤长度及可见信息，并对真实自生成答案另建标签。第三方静态解答的诊断表现本身不证明自身诊断优势。此项适合小规模验证，但尚未实现或批准。

## EXP-003：不确定性信号能否支持可靠决策

**已有工作。**

- **P09 — Kuhn et al., ICLR 2023, [Semantic Uncertainty](https://arxiv.org/abs/2302.09664)**：对多次生成按语义聚合，减少单纯表述差异对不确定性估计的影响。[旧实现](https://github.com/lorenzkuhn/semantic_uncertainty)已声明弃用。
- **P10 — Farquhar et al., Nature 2024, [Detecting hallucinations using semantic entropy](https://www.nature.com/articles/s41586-024-07421-0)**：[新官方实现](https://github.com/jlko/semantic_uncertainty)覆盖短答/句子实验。语义熵针对生成间的语义不稳定，不能保证发现稳定重复的错误。Nature 正文直开失败；本次使用出版方搜索条目中的摘要/代码说明及作者 README，不声称全文复核。
- **P11 — Kirichenko et al., NeurIPS 2025, [AbstentionBench](https://arxiv.org/abs/2506.09038)**：覆盖信息不足、错误前提等不可回答场景；只在答案明确的 GSM/ARC 上按置信度筛题，并不等于测到了这些能力。[官方代码](https://github.com/facebookresearch/AbstentionBench)。
- **P12 — Kamath et al., ACL 2020, [Selective Question Answering under Domain Shift](https://aclanthology.org/2020.acl-main.503/)**：评估域偏移下风险与覆盖率；其校准器使用已知域外样本，不能当作完全零域外标签设置。[作者代码](https://github.com/amitakamath/calibrated-qa)。

**修订建议。** 分开测三件事：置信度能否区分对错（排序），概率是否校准，以及模型是否按置信度作出拒答决策。报告 Brier、AUROC、风险–覆盖率曲线和预先选定覆盖率下风险，附随机拒答基线与原始准确率。阈值只在开发集选定。可回答/不可回答混合测试须同时报告错误作答和不必要拒答。

已有 v4 输出可支持有限的离线重分析；新加入不可回答题、采样或语义聚类属于新设计。多次生成、语义判别模型和可能的 API 评分全部计入预算，不能把采样更多的方案和单次生成直接比较后归因于“更自知”。P24 的因果研究另外提示：控制行为和正确性监测应分别测量。

## EXP-004：外部证据能否帮助纠错，是否会被错误证据带偏

**已有工作。**

- **P13 — Madaan et al., NeurIPS 2023, [Self-Refine](https://arxiv.org/abs/2303.17651)**：同一模型生成、反馈、反复改写，在其任务设置下有效；额外迭代本身也增加计算。[作者代码](https://github.com/madaan/self-refine)。
- **P14 — Gou et al., ICLR 2024, [CRITIC](https://arxiv.org/abs/2305.11738)**：通过检索、代码执行等工具验证后再修正，属于外部反馈，不是纯内部反思。[微软官方实现](https://github.com/microsoft/ProphetNet/tree/master/CRITIC)包含历史 API 依赖。
- **P15 — Xie et al., ICLR 2024, [Adaptive Chameleon or Stubborn Sloth](https://arxiv.org/abs/2305.13300)**：研究内部知识与外部相反材料的冲突，揭示更新与确认偏差受条件影响。[ConflictQA 官方仓库](https://github.com/OSU-NLP-Group/LLM-Knowledge-Conflict)。
- **P16 — Sharma et al., ICLR 2024, [Towards Understanding Sycophancy](https://arxiv.org/abs/2310.13548)**：用户立场与偏好可能诱导迎合。因此“听了纠正就改口”还不是证据驱动的可靠纠错。
- **P17 — Kamoi et al., TACL 2024, [A Critical Survey of Self-Correction](https://arxiv.org/abs/2406.01297)**：提供对反馈来源、训练、评价公平性的区分；本次用其分类辅助审查，不以综述代替具体原论文。

**修订建议。** 以相同初答为起点，随机分配无反馈、正确可验证证据、错误但貌似可信证据、无关材料，以及只有“你错了”的无依据断言。单独加入相同调用/生成预算的重采样对照。限制证据长度与修订轮数，预先记录预算差异。

指标至少含错→对、对→错、净收益和对错误反馈的抵抗，不能只报告最初答错者中的修正率。证据构造和最终评分应隔离；若把标准答案直接放入证据，必须明确这是答案提示条件。P08 的负结果与 P13/P14 的正结果不矛盾，其反馈和任务条件不同。

## EXP-005：经验通过什么载体保留，能否迁移

**已有工作。**

- **P18 — Shinn et al., NeurIPS 2023, [Reflexion](https://arxiv.org/abs/2303.11366)**：明确不更新权重，使用反思文本与 episodic memory 改善后续尝试。[作者代码](https://github.com/noahshinn/reflexion)；表现依赖记忆载体并不等于参数永久学习。
- **P19 — Maharana et al., ACL 2024, [LoCoMo](https://aclanthology.org/2024.acl-long.747/)**：评估长期对话记忆。[官方数据/代码](https://github.com/snap-research/locomo)含问答证据标记，可借鉴证据追踪；不是任务技能训练基准。
- **P20 — Wu et al., ICLR 2025, [LongMemEval](https://arxiv.org/abs/2410.10813)**：500 道问题覆盖提取、跨会话推理、时间、更新和拒答等记忆能力。[官方实现](https://github.com/xiaowu0162/LongMemEval)目前指向 cleaned 数据，不能混用旧版结果和新版题库。
- **P21 — Wu et al., 2026 预印本 / Work in Progress, [LongMemEval-V2](https://arxiv.org/abs/2605.12493)**：转向网页环境经验，451 道问题及最长 115M token 的历史，采用收集压缩证据的方式。[官方仓库](https://github.com/xiaowu0162/LongMemEval-V2)。这不是单次把全部历史塞入模型上下文的方案。
- **P23 — Kumar et al., ICLR 2025, [SCoRe](https://arxiv.org/abs/2409.12917)**：通过多轮在线强化学习训练自我纠错，说明“学到纠错”属于另一条有权重更新的路径；本次没有核实到可直接复用的官方训练实现，搜索出现的第三方复现不列作官方资产。

**修订建议（原设计必须重写）。** 固定权重、清空上下文且移除所有外部状态后，模型没有承载新经验的持久通道；不能把这种设计命名为证明参数学习。建议先改为“外部记忆的有效性与经验迁移”，设置有效反思记忆、等长无关/打乱记忆、无记忆，并区分原题重做与新题/新模板。跨试次清理会话、检索库、缓存等状态，记录唯一允许保留的载体。

撤去记忆后的表现可用于识别依赖，却不能单凭退化否定 agent 系统的记忆学习。若要研究权重层面的学习，另立训练协议、资源估算和审批，不沿用固定模型实验。当前 4096 上下文配置不能直接宣称复现完整长记忆基准；截断或抽样须写明是适配研究。

## EXP-006：跨任务、跨模型家族的稳定性和迁移

**已有工作。**

P01/P03/P12 已讨论任务依赖与校准迁移；另有：

- **P22 — Binder et al., ICLR 2025, [Looking Inward](https://arxiv.org/abs/2410.13787)**：经过行为预测微调的模型，在一些任务上预测自己优于其他模型，同时有复杂/OOD 失败。[作者实现](https://github.com/felixbinder/introspection_self_prediction)。这不是未经训练的所有模型都有特权自我访问的证据。
- **P04 — [Self-Modeling](https://aclanthology.org/2026.emnlp-main.522/)**：训练改进与跨任务迁移有边界；“能预测行为变化”和“知道答案正确”仍需分别定义。
- **P25 — Mirzadeh et al., ICLR 2025, [GSM-Symbolic](https://arxiv.org/abs/2410.05229)**：通过模板实例化和题面变动研究数学推理稳定性。[Apple 官方代码](https://github.com/apple/ml-gsm-symbolic)可用于设计新实例，但新数字不保证题型未见过，更不自动消除污染。

**修订建议。** 区分同一模型的跨任务校准迁移、不同模型上的方法复现，以及 own-vs-other 行为预测；三者不是同一假设。保留 GSM 开发集拟合→ARC 测试不重拟合的冻结方式。跨家族比较需尽量控制任务难度、实际答题准确率、输出长度和预算，避免把“基础答题更强”当作元认知更强。

模板衍生题按源题/模板整体划分开发与测试并做聚类统计。新增模板若来自已查看的原测试题，也要披露关系；不能声称完全新颖的独立题集。先两个有明确对照的家族，暂不做大规模排行榜。

## EXP-007：能力之间是否存在依赖或因果关系

**已有工作。**

P06/P07 已把生成、批评和修正分开评测；P22 提供 own-vs-other 比较思路。另有直接相关的新工作：

- **P24 — Kumaran et al., Nature Machine Intelligence 2026, [Causal Evidence that Language Models use Confidence to Drive Behavior](https://arxiv.org/abs/2603.22161v3)**：研究置信度与拒答，包含阈值操纵及 Gemma 3 27B 的 activation steering。此次读了 arXiv HTML 相关方法段；出版方有[论文记录](https://www.nature.com/articles/s42256-026-01293-x)。其[代码/数据声明指向 OSF](https://osf.io/resw4/)，但本次未成功打开 OSF 内容，未核实许可证或执行脚本。

**修订建议。** 至少拆成“监测自身正确性”“据置信度调整行为”“拥有超过外部观察者的自身信息”三个不同命题。对同一批题目有相关性，不等于这些命题已成立；控制题目难度、基础准确率、模型家族、共享格式错误与测量可靠性，并预注册主要关系和多重比较。

行为层面先做随机化的证据/记忆可用性对照；若要声称内部置信度因果控制，需专门的干预与特异性检验，不能只看提示改动后的拒答率。P24 已直接研究部分因果问题，因此“首次证明置信度影响拒答”不是本项目可直接使用的创新声明。

**七项不是必须依次通过的能力阶梯。** EXP-001 某个比较不显著，也不能逻辑上禁止 EXP-002/004。EXP-007 应在各项测量可靠后进行，现有小样本不足以支持发展链条、普遍因果依赖或递归自我改进结论。

## 评分核查与 EXP-001R：先修测量，再独立确认

- **P26 — [Hugging Face Math-Verify](https://github.com/huggingface/Math-Verify)**：可参考表达式提取、百分数、LaTeX 等处理，作为第二评分路径；具体提取配置和浮点精度需要按数据格式固定。它是工具文档，不是我们已验证过的数学真值裁判。
- 已完成的规则辅助自审、原冻结指标与条件敏感性分析继续分别保留。引入第二解析器只能产生分歧清单，不能代替用户尚未安排的独立确认，更不能回写封存 v4 标签。
- EXP-001R 候选：冻结修订评分后，使用未据结果筛选的新题/模板及预定难度分层；保留 B0/B1/B2 对照。P25 可提供模板设计参考，但必须核对源题、模板重复、答案正确性及评估泄漏。
- 本次不选择新主终点、不提交新版评分结果，也不开始新模型调用。当前独立科学验证仍为 PENDING。

## 未来物理/VLM 扩展：单列路线，不混入现有七项结果

- **P27 — Yi et al., ICLR 2020, [CLEVRER](https://arxiv.org/abs/1910.01442)**：视频事件、解释、预测和反事实问题，可参考可控物理事件。[作者仓库](https://github.com/chuangg/CLEVRER)涉及视频、视觉掩码和动态模型，不能当作纯语言题直接复用。
- **P28 — Chow et al., ICLR 2025, [PhysBench](https://arxiv.org/abs/2501.16411)**：针对 VLM 的物理世界理解，[官方项目](https://physbench.github.io/)和[机构仓库](https://github.com/physical-superintelligence-lab/PhysBench)可作入口。所查 README 同时出现 PhysBench 与 BLINK 数据链接，复用前须核对论文、正式数据卡和样本来源，不能盲从链接安装。

需区分感知错误、物理推理错误和自我评价错误，并控制视频帧数、输入证据和模拟器真值。当前未实现 VLM 或机器人实验，未申请相关训练/仿真资源。

## 实现复用与算力含义

21 个仓库均只读取 GitHub API 元数据、默认分支 HEAD 及该 HEAD 的 README，记录 README SHA-256；**没有安装、运行、复现或下载完整基准**。GitHub 检测出的仓库许可证不等于数据/模型授权；null / NOASSERTION 表示本次元数据不足，不能写成已获得开源许可。

| 路线 | 当前可做的准备 | 对 4090 24GB 的判断 |
|---|---|---|
| EXP-001 评分整改 / 既有输出分析 | 独立评分材料、分歧清单、预注册方案 | 离线核查不需要 GPU；独立确认仍待安排 |
| EXP-002/003/004 小型固定模型对照 | 选定公开标签、审查适配器、计算调用/生成 token 上限 | 现有 7B 短上下文推理已在 4090 D 24GB 运行成功；新增批量、上下文、NLI 模型仍需单独预算，不能照搬原耗时 |
| EXP-005 外部记忆 | 清理数据版本、固定检索/记忆条件 | 小型检索适配可评估；完整长历史/多模态基准的 CPU、磁盘、检索成本另计 |
| EXP-006 跨家族 | 固定可比任务与模型版本 | 逐个加载小模型是候选方案；未实测的新模型不保证原显存和速度 |
| EXP-007 activation steering | 先读源码、形成特异性检验方案 | P24 的 27B 模型仅 BF16 权重约 54GB（十进制估算，未含 KV/激活），不能按原精度放入 24GB；换小模型/量化属于新设计 |
| SCoRe 类训练 / 全量 VLM | 独立立项 | 本次没有估算或批准训练预算，不能将现有推理预算当成训练预算 |

现有 94.67 分钟是特定 v4 的实测执行耗时，不是七项实验的统一报价。后续预审必须用样本数×条件数×重复次数算调用量，并把采样、证据生成、评审模型、重试及运行等待纳入累计上限。

## 修订后的推进建议与本次审查结论

| 顺序 | 具体事项 | 结论与门槛 |
|---|---|---|
| 先处理 | EXP-001 评分独立确认及协议修订材料 | 当前科学验证 PENDING；保留原证据 |
| 优先候选 | EXP-001R，或独立的 EXP-002 首错定位小型验证 | 有清晰复用资源；仍需具体设计、代码自审和用户批准，不要求互相先通过 |
| 下一组候选 | EXP-003 置信度/拒答，EXP-004 反馈真假对照 | REVISE：补齐计算公平性、阈值与伤害指标 |
| 后续候选 | EXP-005 外部记忆、EXP-006 跨家族 | REVISE：先确定载体、版本和可比条件 |
| 最后综合 | EXP-007 能力关系 | REVISE：测量可靠后再做；相关和因果分开 |
| 另立路线 | 权重训练、物理/VLM | 未实现、未批准 |

总体为 **REVISE（候选计划）**。文献检索已经逐项完成；创新性未获确认，尚无任何新实验的 PASS 或运行授权。未来每项预审都必须更新本项文献，列出最接近的已有实验、正反证据、条件差异、可复用资产与版本、拟验证的新增问题；如范围或文献发生变化，再审查。

本次只新增文献/代码来源记录并更新文档入口，不改变模型、提示、原始输出、标签、冻结协议、评分器或正式指标。

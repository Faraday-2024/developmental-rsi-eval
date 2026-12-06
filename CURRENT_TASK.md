# 当前任务书

## 1. 身份、授权与结束点

- Task ID：DRSI-MECHANISM-IMPLEMENT-v1；状态COMPLETED_AWAITING_RESEARCHER_REVIEW。内容关闭，仅余Git交付核验。
- 批准依据：研究者于2026-12-06对“补推理实现＋运行自审，CPU先核验；真实运行另审”的具体下一步回复“那就做吧”。
- 本轮批准：实现一个固定实验的推理、记录、门控、分析及预算约束，完成无模型CPU核验与自审，Git交付。
- 未批准：任何预训练模型/API推理、GPU/SSH、下载权重、训练、付费资源或新研究对象。9288样本/2小时/30元仍是正式运行提议，未分配。
- 前任务DRSI-MECHANISM-DESIGN-v1已在77698ee47a900365667dba96d0bef8d06ca87497交付关闭。DEC-MECH-002与原方案/解析产物保留，不回写历史绑定。
- 自限150分钟：2026-12-06 15:47:01+08:00至18:17:01+08:00，含核查、实现、CPU验证、自审与Git交付；不是新实验预算。完成、预算到达或发现关键设计问题时记录并停止，不自动运行。

## 2. 具体问题与长期目标

工程问题：能否用可审查的一次性程序，可靠执行[固定设计](docs/proposals/DRSI-feedback-mechanism-v1.md)，并把真实输出、预算消耗与预定解释完整对应？

科学问题仍是同一Pythia预训练轨迹中，NEG/LABEL/MAP三种逻辑等价教学支架对阶段差距的补偿；研究外部教育代做哪些计算及依赖是否变化。实现不证明假设，不把反馈立为全项目关键瓶颈。

当前路线图阶段仍是受控评估的立项与测量准备。现在要补的是真实执行条件，而不是重新选方向、扩大架构或再画假想曲线。

## 3. 已有证据、复用与本轮不确定性

已有：[设计代码](scripts/check_feedback_mechanism_design.py)、[384任务解析核验](evidence/DRSI-FEEDBACK-MECHANISM-v1/design_check.json)、[原始来源/固定模型及tokenizer](evidence/DRSI-FEEDBACK-MECHANISM-v1/design_evidence.json)。其中治理文件哈希对应上轮77698ee的历史快照，本轮任务切换后不伪改旧证据。

复用现有src/dev_eval/supervision.py及其依赖的持久时限、进程清理；复用固定设计生成器和指标/阈值。保留旧被动探针STOP，不运行或修改它。

本轮解决：任务材料/选项续接绑定、右padding后的取分、资格失败门控、完整原始logit和请求预记账、失败/超时停止、来源真实性和完整性核验、结果分类是否严格符合设计。技术API仅查原始官方文档/源码，不重开广泛综述。

## 4. 允许范围与不执行

允许编辑：
- CURRENT_TASK.md、ROADMAP.md、仅追加DECISION_LOG.md；
- scripts/feedback_mechanism_run.py、configs/feedback-mechanism-v1.json；
- tests/test_feedback_mechanism_run.py；
- docs/reviews/DRSI-feedback-mechanism-v1-review.json；
- docs/proposals/DRSI-feedback-mechanism-v1-operations.md；
- evidence/DRSI-FEEDBACK-MECHANISM-v1/下新增runtime_scope.json、runtime_checks.json、runtime_sources.json和必要的固定任务压缩材料。

只读复用原设计、原方案和全部历史数据/评分/审查/停止决定；不改宪法、AGENTS或既有通用平台。CPU测试只能使用明确标为TEST_DOUBLE/解析参照的输出和小型数值数组，不加载语言模型。可复用已有本地依赖及小型官方API源码/文档，下载权重和完整基准均为0。

## 5. 实现与验收

- 固定Pythia两个revision，保留三条件全部prompt及资格/正式分离；不改变主要问题、网格或指标。
- 推理入口先验证精确scope、自审、研究者批准、版本与资源绑定；内部worker也验证，无隐藏绕过入口。无批准时不得进入任何模型加载/下载路径。
- 正式运行将限Linux/CUDA、单一固定实例；本轮CPU检查不冒称Linux/GPU端到端通过。原始结果仅在完整、真实、来源与请求链一致时作正式分析。
- 工程验收：定向CPU测试涵盖实际错误风险和完整执行闭环，允许注入故障；固定材料可重复、绑定可验证、旧科学资产不变。
- 科学验收：实现不引入新假设或以格式错误伪造能力差；支持/削弱何种解释仍由未来真实结果决定。资格失败、无效控制、不完整及小差距保持分列。
- 交付：实现/配置/固定材料、简明运行说明、自审结论及可核查CPU结果；真实机器、租赁报价或GPU兼容性无法本轮实测的，如实列待绑定/待验证。
- 不以自审PASS当实验授权；交付后停，等待研究者决定真实运行。

## 6. Phase A 七问

1. 原目标：AI学习能力的形成、变化、依赖与边界。
2. 当前子问题：让等信息教学支架的固定比较能够被可靠执行。
3. 当前价值：设计已交付，缺真实推理/计分/记录和成本控制；补齐后才有可批准的实验。
4. 已有答案：采用既有ICL/奖励研究与Pythia资产，复用监督代码；不重发明平台。
5. 授权：实现、CPU核验、自审明确批准；真实模型与资源尚未批准。
6. 减少不确定性：实现是否忠实、失败是否被误作负结果、成本与完整性是否可审计。
7. 更低成本：先用固定数值与TEST_DOUBLE故障验证，再审查真实调用。

## 7. 本轮后审

已交付[推理/分析程序](scripts/feedback_mechanism_run.py)、[配置](configs/feedback-mechanism-v1.json)、[CPU定向检查](tests/test_feedback_mechanism_run.py)、[运行交接](docs/proposals/DRSI-feedback-mechanism-v1-operations.md)、[正式执行范围](evidence/DRSI-FEEDBACK-MECHANISM-v1/runtime_scope.json)、[检查证据](evidence/DRSI-FEEDBACK-MECHANISM-v1/runtime_checks.json)、[官方技术来源](evidence/DRSI-FEEDBACK-MECHANISM-v1/runtime_sources.json)和[实现者自审](docs/reviews/DRSI-feedback-mechanism-v1-review.json)。后审见DEC-IMPL-002。

- 工程结果：自审PASS_FOR_RESEARCHER_REVIEW；Windows共24项，21通过/3项Linux专属跳过；已有本地Linux共24项全通过。包含数值数组取分、完整9288样本/1162批TEST_DOUBLE链、两检查点分别资格失败、错误批预记账、伪/坏/不完整记录拒绝、词汇块反向趋势及真实CPU超时/父进程死亡。不是预训练模型推理。
- 实际修正：gzip头OS字节跨系统差异已消除，任务prompt/target未改；旧缓冲区白名单改为严格匹配，NaN诊断和错账拒绝；首次Linux1项失败及中间核验记录保留。最终固定材料、scope及自审绑定一致。
- 已知限制：真实Torch/Transformers加载、GPU推理、峰值及完成时间未测试。Linux CPU检查Python3.10.12与目标Python3.11/CUDA分列，不能记为目标环境端到端通过。
- 资源澄清：12GiB约束是Torch分配器，不冒称总进程硬隔离；停止Python不停止计费。真实执行须研究者接受前者并确认平台停机、费率及实例，字段缺失则拒绝。9288样本/2小时/30元提议仍未分配。
- 科学结果：没有检验或支持/证伪任何真实模型认知假设；补齐了忠实执行/失败解释条件。假输出只用于程序验收，不能计作学习发展或RSI证据。
- 权限/保护：实际模型调用、GPU、SSH、训练、权重下载及新付费资源全0，无新依赖安装。宪法/AGENTS、原方案与原设计证据、EXP-001/评分/独立审核PENDING、249调用开发、旧STOP与旧整体CI状态保留，不重跑/伪改全套CI。
- Phase C/D：实现与关键CPU里程碑后顺序复查核心文件。工作仍是已批准的单实验实现与自审，未扩大研究对象/平台，未观察到目标漂移或未经批准范围扩展。旧设计证据的治理哈希仍对应77698ee历史版本，不迁就当前任务重写。
- 停止：Git交付核验后停止，等待研究者审核；当前真实执行批准NOT_CREATED，不自动启动资格模型调用或下一任务。

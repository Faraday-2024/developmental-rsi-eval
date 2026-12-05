# RSI-MECH-FEAS-v1 / v1b：实际运行与执行后审查

日期：2026-12-05（Asia/Shanghai）。这是 RSI 新主线的有界工程可行性记录，不是 EXP-001 的继续评分。

**结论：已实现、自审并完成真实运行；轨迹与数值复算通过，但本次没有形成可识别的生成—选择对照，正式机制实验状态 REVISE。**

## 实际完成范围

服务器 30126，RTX 4090 D 24GB，Qwen2.5-7B-Instruct 固定 revision a09a35458c702b33eeacc393d103063234e8bc28，BF16/SDPA，4096 上下文。未训练、未使用外部 API。目标是有界 draft/revise 指令程序，改进器为 propose/select 指令程序；不声称任意代码自修改。

研究者已明确要求“基于现有主线重新设计实验，然后开始做”。在此指示及原两小时可行性范围内，先完成 CPU 审查，再分别冻结 v1 与开发接口整改 v1b。实际审批文件留在服务器/本机受忽略目录，没有上传凭据或私有答案。

| 版本 | 实际模型调用 | 输入 token | 输出 token | 整体执行秒数 | 实际状态 |
|---|---:|---:|---:|---:|---|
| v1 | 47 | 11,738 | 2,801 | 61.841555 | 请求包装被误当返回程序，元提案无效；保留原始记录 |
| v1b | 101 | 26,365 | 10,477 | 205.229241 | 格式有效，但元程序为原样返回，四组干预退化 |
| 累计 | **148** | **38,103** | **13,278** | **267.070796（4.45 分钟）** | 原累计 7200 秒/256 次/196608 输出 token 内完成 |

最高记录显存 15,345,344,000 字节，约 14.29 GiB。执行上限包含加载、推理与评分等待；准备和云实例空闲租赁时间不包含在这个执行时间里。GPU 进程结束，未留后台实验。

## v1 的问题及修复依据

v1 两个开发元提案返回了 candidate_slot/current_program 包装或缺字段对象，严格根字段校验拒绝。问题来自提案提示对“当前程序”和“整个请求”区分不够明确。

依据只有开发 propose_editor / propose_target 输出；没有依据最终题目答案调规则。v1b 在系统提示明确根字段及完整响应形状，不放宽解析器，不将错误对象事后拼成正确程序。使用全新不重叠题目、独立清单、独立绑定及运行目录，继续扣同一累计预算。v1 47 次调用与 2801 输出 token 在 v1b 启动时核对并扣除。

准备时另外拦截了静态资产哈希多录一字符及一个参考任务超出输出体积限制的问题，均在任何 v1b 推理前整改并留痕。正确资产 SHA-256 见 [v1b 协议](../docs/protocol_rsi_mechanism_feas_v1b.md)，原始资产与 v1 私有题目未改写。v1 文本/源码转录错误随历史保存，不追改原记录。

## v1b 实际观察与能支持什么

- 8 个目标程序提案槽均通过 JSON 结构校验；实际相同请求会复用缓存，槽数不等于独立调用或独立样本。
- 唯一元提案也通过结构校验，但其 propose/select 内容与初始改进器完全一致，哈希同为 9d9d274988d50220611605b57a1ce64565be7bbc8f7996be98eff74af6440d14。开发得分 KEEP 与 c0 均为 1.0。
- 固定非同一性规则正确选择 KEEP，没有伪造“已经演化”的新改进器。因此 P1=P0、S1=S0，四格差值为零是**相同干预的退化结果，不能解释为不存在生成/选择效应**。
- 描述性最终分数：两个初始目标各 0.75，四格平均编辑增益均 -0.125。只涉及四道最终题、两个目标，且有受限执行失败，不作显著性检验或 RSI 正负结论。
- 54 次唯一任务执行中，评分路径记录 41 次 OK、13 次 REJECTED。被拒代码保留原文与原因，属于受限接口失败，不能自动称为逻辑错误或修正标签。
- 所有选择器决策先封存，再建立强验证参照，最后评分最终留出；参照未作为最终测试的事后挑选器。
- 101 次调用全部正常停止，未记录长度截断；没有基础设施重试。新颖性、跨代继承和一般性仍未得到本次数据验证。

## 验证与源码版本

- Linux 最终运行源码全套 CPU 测试：**158 passed, 1 skipped**。跳过项是旧项目真实资产清单测试，独立 worktree 未复制该清单；不是模型/评分测试被忽略。
- v1b 专项 Linux 测试 25 项通过，含根 schema 反例、泄漏隔离、盲化、资源超时、缓存和累计派发/输出上限检查。
- 两批各 10 个 canonical 实现通过，return None 反例均失败。
- 4 个权重分片重新计算 SHA-256 与原上游记录一致；模型/配置/tokenizer 共 11 个文件记录指纹。
- 从完整冻结记录独立复算两版格值、效应量、token 和轨迹哈希均通过。工程复算通过不等于科学验证通过。
- v1 完成代码见历史 commit dfc1027；v1b 的绑定为 6c7d9cffd77c3e32e976d0891ec0af33e9f4b4db37114d3a687108f6542142bb。完整源码/私有参考快照在服务器 releases/RSI-MECH-FEAS-v1*-frozen.tar.gz。
- v1b 复审 JSON 中沿用的 Windows 22 项记录属于此前基础检查；v1b 以 Linux 25 项及最终全套 158 项为准，不能将该旧 Windows 字段当作最终全套证明。

Git 的文本换行规范化会把部分 Windows CRLF 文件提交为 LF，普通 checkout 的逐字节哈希因此未必等于运行绑定。另提供 [v1 精确运行文件](../evidence/RSI-MECH-FEAS-v1/public/runtime-source-v1.zip) 和 [v1b 精确运行文件](../evidence/RSI-MECH-FEAS-v1/public/runtime-source-v1b.zip)，保存冻结服务器快照中全部 15 个绑定文件的原始字节及对应绑定 JSON。两个归档均逐文件验证通过，不包含私有参考答案；需要逐字节核对时以这些归档为准。旧 dev_eval 的四个绑定文件从未改动，读取现存文件后也核对原绑定哈希；归档补全没有改写历史运行记录。

本地或干净 GitHub checkout，无需 GPU/模型/完整题库即可复算：

    python scripts/analyze_rsi_mechanism.py --root evidence/RSI-MECH-FEAS-v1/public --run-id feas-v1
    python scripts/analyze_rsi_mechanism.py --root evidence/RSI-MECH-FEAS-v1/public --run-id feas-v1b
    python scripts/verify_rsi_runtime_sources.py --root evidence/RSI-MECH-FEAS-v1/public

## 执行后决定与下一阶段门槛

本次工程运行结束；**正式交叉机制研究仍为 REVISE**。不继续花卡重跑相同无效干预，不把观察到的零差值包装成元改进失败。

新增 [开发准入检查](../scripts/rsi_development_gate.py)，只读取开发部分，不读取最终分数：

    python scripts/rsi_development_gate.py --run-dir evidence/RSI-MECH-FEAS-v1/public/results/RSI-MECH-FEAS-v1/feas-v1b --manifest evidence/RSI-MECH-FEAS-v1/public/manifests/rsi-mechanism-v1b.json

预期返回 REVISE：两个组件均未改变，开发目标饱和。该命令非零退出是设计阻止进入正式阶段的预期行为。

下一阶段具体工作：
1. 先在独立开发材料上得到真正不同且可执行的 P、S 变体；明确拒绝原样返回，不把字符变化当作功能改进的证明。
2. 以开发材料确认任务/执行器兼容性及评分区分度；对不支持的合法代码单列处理，避免将解释器限制混入能力对比。
3. 然后再冻结新的目标、最终题、谱系和预算，进行正式交叉及继承验证。新最终题不能从已有结果中挑选，也不以当前最终分数选择修复方式。
4. 最近似方法和新增贡献继续按用户要求排重；没有可识别的新分歧或足够统计精度时，不以扩大基准替代研究价值。

这轮已完成“重新设计—实现—自审—真实启动—封存复算”，没有宣称完成正式 RSI 研究。

## 交付物与原证据保护

- [v1 协议](../docs/protocol_rsi_mechanism_feas_v1.md)、[v1b 整改协议](../docs/protocol_rsi_mechanism_feas_v1b.md)。
- [冻结公开证据](../evidence/RSI-MECH-FEAS-v1/public/)，包含原始模型请求/输出、程序、选择封存、指标、累计预算、模型/数据哈希、测试日志与复审。
- 生产代码在 src/rsi_mechanism，旧 src/dev_eval 及 EXP-001 原始标签/报告未修改。
- 第三方数据来源和许可在 [third_party/rsi-mechanism](../third_party/rsi-mechanism/)。缓存、权重、完整题库、参考答案和真实授权文件不提交。

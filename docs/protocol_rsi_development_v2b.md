# RSI-DEVELOPMENT-v2b：开发执行异常分类整改

日期 2026-12-05；补充 [v2 协议](protocol_rsi_development_v2.md)，不覆盖 v2 原始记录。

v2 在基线十二次调用后按规则停止：HumanEval/77 的负数立方根代码产生 TypeError，是普通程序行为错误；HumanEval/114 含显式 raise ValueError，被旧 AST 接口整体拒绝。前者不应与平台拒绝混为一类。六个新题全部是开发材料，允许据其诊断结果整改；没有新增最终测试或科学比较。

整改采用独立 src/rsi_development_v2b 包与新配置、绑定、复审和运行目录，v2 代码/清单/日志不变：

- 保持无 I/O、反射、类、额外模块、动态调用的受限执行；仅增加显式 raise ValueError(...) / TypeError(...)，不允许 raise 变量或 cause。不会删掉异常分支、静默改写程序或放开任意 Python。
- 在子进程逐输入捕获普通算法运行异常，仅返回异常类别或真实返回值，不发送预期答案到子进程。评分分别统计每个案例；普通错误标为 WRONG_RUNTIME，平台拒绝/资源失败仍单列并阻止准入。
- 模型开发反馈增加粗粒度 error_type，仍不提供私有测试输入、预期输出、参考源码或最终结果。所有版本收到相同的基线反馈。
- 其他流程和四个探索方向保持不变。仍只做六题开发诊断，单次提案差异不能识别生成策略因果效应；选择分歧也不等于选择能力改善。

先用 CPU 检查显式异常语义、动态异常/反射/I/O拒绝、逐案例分数以及六个 canonical/负控制。复审后最多91次调用、51328输出token、900秒，沿用原7200秒共享账本。此前两轮148次及v2十二次均扣除，累计最多 **251次调用、65693输出token**，仍低于原256/196608。API0、无训练。

本修订与同日文献核查中 EvalPlus 对正确执行/加强测试的要求一致；[MetaShare v2](https://arxiv.org/html/2610.21887v2) 的结构准入不等于预测质量，本轮亦不以通过语法冒充改进。本次补充精确问题检索：EvalPlus runtime exception correctness sandbox HumanEval per-test evaluation；并核查 [官方执行文档](https://github.com/evalplus/evalplus)。仅复用固定资产和工程原则，未复现官方执行器、不宣称新算法。

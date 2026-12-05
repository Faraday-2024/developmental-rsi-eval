# RSI-DEVELOPMENT-v2 逐项文献与复用审查

日期 2026-12-05（Asia/Shanghai）；只核查本轮工程整改的必要性与最近似解释。未进行系统综述、上游复现或创新性确认。

检索式：Hyperagents self improvement meta agent diversity evaluation；Waiting for Gödel editor advantage；EvalPlus official Docker sandbox；self improving agent selection diversity saturation MetaShare follow-up；GitHub MetaShare Bhutani。

| 原始来源和阅读深度 | 已有做法/解释及本轮用途 | 条件差异与不能声称的内容 |
|---|---|---|
| [MetaShare v2](https://arxiv.org/html/2610.21887v2)，3.2–3.4、B.2；[版本记录](https://arxiv.org/abs/2610.21887)核实 2026-11-19 修订 | 有符号失败记录、减少冗余、引导探索及确定性结构准入已有研究；本轮据此明确反馈和结构门槛 | 上游有多谱系检索、审计和容器评估，本轮没有；四个人为探索方向不是复现其机制，也不是新算法。v2 修改过结果及实现细节，不沿用 v1 温度范围。未确认可复用的官方仓库，不安装不明同名代码。 |
| [Waiting for Gödel v1](https://arxiv.org/html/2612.06167v1)，3、4.4、6 starting harness/affordances | 编辑优势必须同目标、同信息和预算比较；起始提示和可编辑空间会影响结果 | 当前为小型开发诊断，没有 editor advantage 的独立评价；不能用改善初始提示的结果宣称递归增益。 |
| [EvalPlus 官方 README](https://github.com/evalplus/evalplus)，评估与 Docker 执行章节 | 加强测试和隔离执行已有成熟接口；本轮复用已固定 Mini 资产，保持 canonical/负控制及操作失败分开 | 此主机此前没有 Docker；本轮不安装并冒充官方完整评估，而保持受限纯函数接口。代码受限结果不能当作完整 Python/HumanEval+ 分数。官方 README 仅文档核查，未复现最新版。 |

后续工作检索查到 MetaShare 的 v2，而非可据此确定全部局限仍未解决。未找到可验证的后续结果，不等于不存在。本轮没有把“多生成几个、补失败反馈、加门槛”立为研究贡献；只为防止正式交叉研究再次退化而做必要集成验证。当前研究增量是否超出现有工作仍为 REVISE。

新权限/反馈：所有版本看到相同六题开发题意及同一基线逐题统计；选择器看到同一池及同一开发统计。没有私有测试输入/输出、最终集、外部教师、训练或记忆搜索服务。输出/调用/全过程时间均累计，预算详见协议。数据许可沿用仓库 third_party/rsi-mechanism；不复制论文正文或未知许可的实现。

# 实验预审与审批规则

用户要求（2026-12-05）：“以后每次实验你都要先审查一下。”

1. 每个新的真实模型实验或实质修订，在任何真实模型调用前先做自审。
   预审覆盖问题能否被识别、对照公平性、评分可靠性、标签隔离、统计/功效、
   成本与停止条件、版本固定、恢复与复现。
2. 保存审查报告、复现证据及准确版本。结论为 PASS、REVISE 或 STOP。
   有未解决的关键问题时不能标 PASS，也不能提交为可直接执行。
3. 预审 PASS 后，把具体方案、预算、结论边界和改动提交研究者审批。
   SSH 登录、资源分配或要求检查本身不能代替新实验的具体批准。
4. 批准应绑定实验 revision/范围、代码、配置、数据/标签清单、审查报告和累计预算。
   实质变更后重新审查并提交；不能用旧批准覆盖新代码或新统计口径。
5. 用户批准范围内的正常执行、相同版本的断点恢复和既定分析无需逐命令重复请示，
   但预算必须累计，不能换 run_id 自动重置整个批准范围的额度。
6. 只读核查、CPU 单测、明确标记的 TEST_DOUBLE 反例、既有数据的离线汇总
   不属于新增真实模型实验，可以继续用于整改和复审。不得冒充模型实验。
7. 正式测试开始后不根据测试结果调整提示、解析器或校准规则；
   发生问题保存原运行，说明偏差并重新提交修订方案。
8. 如需要新增真实 smoke、改变模型/数据/采样/生成/校准/评分/主比较或扩大预算，
   必须在审查和审批的明确范围内进行。
9. 报告区分工程通过、真实执行和科学证据。负结果和证据不足均可接受。
10. 用户在当前对话中的后续明确指示优先；范围变化应留痕。
11. 用户另要求“每个实验都要搜”相关工作。每项新实验或实质修订先单独检索原始论文和官方实现，记录检索日期/问题、最近似设计、正反证据、条件差异、可复用版本及未核实部分，并将发现落实到具体对照、评分与预算；不能只引用一篇综述覆盖全部实验。定向检索不等于创新性确认或实验批准。
12. 用户进一步明确：已经回答或已有足够解释的问题不重复立项。文献审查先筛选贡献，再决定实验；须说明最近似方法的长处、局限是否被后续研究补齐、具体新增问题及判别价值。常规换模型/数据、补已知对照或组合模块不自动构成贡献。必要复现只服务新问题并说明最低预算。当前旧七项候选排期撤下，见 docs/related_work/research_direction_screening_2026-12-05.md。

当前审查：docs/reviews/EXP-001-v3-preflight-review.md，REVISE，禁止正式执行。

Current update 2026-12-05: v4 self-review PASS; researcher approval remains pending. See docs/reviews/EXP-001-v4-review.json. Historical v3 REVISE findings are retained and closed only by the v4 evidence.

Current 2026-12-05 update: researcher authorized the exact submitted v4 scope; full-v4 completed under the 3-hour cap. Engineering checks PASS, label-validity review REVISE. New experiments and changed scientific scoring still need separate review and approval.

# RF7B 原始实验实现快照

这是 Gemini 已完成实验的历史源码，审查结论为 **结果可复核，方法与运行器仍需修订（REVISE）**。
实现/执行来源保留为 Gemini；Git 作者和提交者遵循研究者指定的 Faraday-2024。

入口：`drsi_7b_dev_curriculum.py`（三种训练方案与四模型评测）、`eval_priority_dev7b.py`（补完课程与 stateless 评测）、`bsm_causal_ablation_7b.py`（前置探针源码；本包不声称重新验证了其独立实验结果）。
`bsm_dgp/dgp.py` 复用上游生成器，附许可证与来源；未复制未使用的 `corpus.py` / `task.py`。
三个入口保持捕获字节；DGP 仅统一换行，映射见 [SOURCE.json](SOURCE.json)。

**不要将源码开头的 “True Longitudinal”、必要前提、完全撤除支架或严格等步长表述当成审查认可的结论。**
实际有效更新数、采样 token、监督目标及提示不同，最后 60 步中 25 步仍有外部证据图；只有最终适配器，没有逐阶段能力测量。

已知限制：优先评测脚本会覆盖 manifest 且不恢复日志，禁止原目录直接续跑；采样分布与梯度概率不一致、LoRA 初始化种子未固定。
源文件中含原机器的绝对路径与依赖查找方式。它们不是可直接交给集群开跑的修复版；启动下一轮前须另存修订版本并重新核查。
本次不改历史实现、不补生成、不覆盖既有结果。完整问题及适用范围见[审查报告](../../reports/GEMINI-RF7B-REVIEW-2026-12-09.md)。

原运行版本记录：Torch `2.8.0+cu128`、Transformers `4.57.1`、PEFT `0.22.0`；另依赖 `datasets`（原 manifest 未记该版本）。
模型为 `Qwen/Qwen2.5-7B-Instruct`，bf16 LoRA，L40S 48GB；不将该版本说明视为已验证的全新环境安装配方。
权重、完整官方语料、GSM8K parquet 和完整生成缓存不入 Git；数据/适配器身份与配置见[证据清单](../../evidence/GEMINI-RF7B-2026-12-09/manifest.json)。

无需安装模型或访问网络即可核查发布文件、完成度及统计：

```bash
python scripts/verify_gemini_rf7b.py
```

取得私下保留的原始 `snapshot/` 后，可以复跑原文评分及训练奖励核算；该命令只运行纯 CPU 评分函数：

```bash
python scripts/audit_gemini_rf7b_raw.py --snapshot /path/to/snapshot --output /path/to/audit.json
```

公开投影统计复算与原文重评是两种不同检查；没有原文时不能宣称独立重评成功。

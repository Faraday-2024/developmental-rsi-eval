# Gemini 实现：Step1–8 捕获快照

当前新增Step5–8代码与已完成结果，最新捕获时间2026-12-07 15:49:06+08:00。已有源码字节未改；新增四个入口保留原始内容。[Step5–8综合报告](../../reports/GEMINI-STEP5-8-REVIEW-2026-12-07.md)及[新来源清单](../../evidence/GEMINI-STEP5-8-2026-12-07/manifest.json)。这仍是运行后捕获，不补称事前冻结。

| 新入口 | 实际工作 |
|---|---|
| src/step5_frozen_error_feedback_probe.py | 同一84个基座弱测失败上的反馈/从头解答比较 |
| src/step6_scale_deanchor_probe.py | 去旧代码提示及7B探索；文件名不代表已证明门槛 |
| src/step7_deanchored_contrastive_grpo.py | 两种新训练、匹配诊断对照及共同180题评估 |
| src/step8_scale_phase_and_self_owned_probe.py | 7B匹配诊断提示及自身错误的单次重试对照 |

在仓库根运行node scripts/verify_gemini_step5_8.mjs即可核对公开产物与统计，无需GPU/模型/下载。原始绝对路径和续跑缓存行为保留；完整重跑须另设输出目录与独立预算，避免覆盖历史结果。权重没有进入Git，来源哈希见各run_config/train_stats。

Step7日志只含逐候选奖励/状态/短哈希，没有候选文本或Token IDs；其注释中的full candidate rollouts并非完整可回放轨迹。eval阶段重写了run_config，不能据此恢复所有训练调用参数。详细局限以上述报告为准。

## 原Step1–4说明（历史原文）

# Gemini playbook / internalization / GRPO：原实现快照

来源：Gemini 的 drsi_playbook_exp；研究者提供目录，Codex 事后复核并归档。此处不是重新实现。src 文件逐字节保留 2026-12-07 01:00:15+08:00 的捕获内容；各文件 SHA-256 见[来源清单](../../evidence/GEMINI-2026-12-07/manifest.json)。捕获晚于运行，不能当作事前冻结版本。

| 入口 | 已有用途 |
|---|---|
| src/experiment.py、playbook.py | 40 获取 + 60 后续题的规则/原始片段比较 |
| src/teacher_student.py、ablation_gated.py | 教师规则迁移、检索及修复阶段注入 |
| src/step1_cross_dataset.py | HumanEval 经验向 MBPP 迁移 |
| src/step2_internalize.py | 直接 SFT 与含修复轨迹的 SFT |
| src/step3_kl_grpo.py | 原始 1.5B + 新 LoRA 的 KL 约束训练与双数据集评价 |
| src/step4_causal_ablation.py | draft-only / repair-only 采样组数匹配比较；文件名不代表已证明因果机制 |

[研究结果及局限](../../reports/GEMINI-TRAINING-PROGRESS-2026-12-07.md)；[原作者 README](ORIGINAL_README.md)保留为历史说明。

## 复核与复现

无需 Python、GPU 或下载即可重算结果表：在仓库根目录运行 node scripts/verify_gemini_progress.mjs（Node 18+）。它检查来源哈希并读取已存评价输出，不执行模型生成的代码，也不重新评分。

原运行环境为 Linux / Python 3.11.13 / Torch 2.8.0+cu128 / Transformers 4.57.1；完整捕获版本、数据划分/缓存哈希、五个 LoRA 权重哈希见[runtime_metadata.json](../../evidence/GEMINI-2026-12-07/runtime_metadata.json)。权重仍在原服务器，没有上传 Git。依赖版本是事后环境捕获，不是原始 lockfile。

原代码以 python -m src.<入口> 运行，包含绝对路径、缓存复用及按题续跑行为。为保留历史实现，此处未替换这些路径；在其他机器完整重跑前，需要另设缓存/模型/输出目录并确认参数，避免复用旧输出。目录内的历史命令不自动启动执行；本次发布没有重跑。sandbox.py/_mbpp_child.py 是受限评测器，不能视为通用安全隔离。

复现限制：训练候选文本/逐候选奖励缺失；部分实际 CLI 参数无法恢复；当前源代码不保证等于每次运行时版本。因此可核查评价产物、检查点身份及当前实现，但不能声称原训练过程已逐步精确复现。

## 上游资源

模型：[Qwen2.5-1.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct)、[7B-Instruct](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct)。数据/评价来源：[EvalPlus](https://github.com/evalplus/evalplus)、[HumanEval](https://github.com/openai/human-eval)、[MBPP](https://github.com/google-research/google-research/tree/master/mbpp)。适配器/模型实现：[PEFT](https://github.com/huggingface/peft)、[Transformers](https://github.com/huggingface/transformers)。上游内容遵循各自许可；本仓库不另行授予模型或数据权限。训练材料中的公开题面与示例用于保存输入来源，未打包完整 benchmark 答案/测试缓存。

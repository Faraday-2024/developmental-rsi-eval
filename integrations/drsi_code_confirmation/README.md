# Cycle2 修复交付

本包修复现有三种子代码实验的评分、原文保存和恢复机制。它不改变训练配方，不修补历史分数，也不启动模型。原始 Step1–8、Cycle2、射频结果及权重均保留。

- HumanEval 采用固定的整数严格判等、有限浮点容差和递归容器比较；不会因大整数转浮点而崩溃。MBPP 继续使用原强测脚本。这仍是项目评分器，不能冒称完整官方 EvalPlus。
- 每次生成先保存原文、提示、输入及输出 Token IDs，再评分；评分中断后可复用已保存生成，不重新抽样。完整弱测、强测、每轮代码及数学回答均保存。
- 训练候选在评分前落盘，奖励日志保留候选原文和 Token IDs。记录零方差跳过及实际更新；只声称采样组数相同，不声称 FLOPs 相同。
- 代码、数据缓存、基座、检查点、参数与库版本绑定运行清单。旧目录、外来日志、重复记录和改变输入的恢复均被拒绝。训练不支持优化器/RNG断点恢复；残缺训练保留并停止。
- 任务 bootstrap 明确标记为固定这三个检查点的条件区间，不把它解释为训练种子不确定性。保留逐种子分数。

## 准备独立副本

在仓库根目录执行；准备程序检查原源码哈希，拒绝覆盖原目录或已有目标：

```bash
python integrations/drsi_code_confirmation/prepare.py \
  --source /root/rivermind-data/drsi_playbook_exp \
  --destination /root/rivermind-data/drsi_code_confirmation_fixed_v1
```

它仅复制源码和修复，不复制权重或结果。若 Gemini 改了原源码，哈希检查会停止，需要先审查差异。`PREPARED_MANIFEST.json`记录复制来源及新文件哈希。

## 只做CPU检查

进入生成的独立目录，在已有实验 Python 环境中运行：

```bash
python test_cycle2.py
CUDA_VISIBLE_DEVICES='' HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 \
python -m src.cycle2_track_a_confirm \
  --out-dir /root/rivermind-data/drsi_code_confirmation_fixed_v1/results/reeval_001 \
  --checkpoint-root /root/rivermind-data/drsi_playbook_exp/results/cycle2_track_a_confirm
```

不写`--stage`时默认`preflight`。它只读取现有题库/数学数据，校验文件与模型/检查点哈希，不加载模型、不生成、不训练；首次哈希读取权重会产生磁盘I/O。缓存缺失时直接失败，不自动下载或重建题库。原数据缓存和旧检查点均只读。

本目录首次建立运行清单后，同一版本、参数及输入才允许恢复。不要手改清单绕过检查。文件锁仅覆盖本次新目录，不影响原实验。

## 之后如何使用

正式评测必须另获研究者批准。若决定只用已有六个权重重新评测，在上述相同命令中显式加`--stage eval`；不需要重新训练。评测为241道代码题和100道数学题/检查点，含基座共7个检查点，最多两轮代码生成。`--smoke`仅用于训练调试，不缩小正式评测，禁止与`--stage eval`组合。

`--stage train_s42/train_s43/train_s44/all`会调用模型或训练，属于未执行的可选入口；本次交付不授权运行。训练应使用另一个新输出目录、不传`--checkpoint-root`；`--smoke`须配合显式训练阶段。

旧Cycle2缺失的原文不能从布尔评分恢复。此次修复不会使旧表变成统一重评分结果。若没有额外原文存档，保留其限制；不为追求正结果自动重跑。射频40/90等截断失败继续保留；提高输出预算或修改输出格式都是另一个标记清楚的实验条件，不属于本包已验证效果。

`eval_generations.jsonl`包含所有模型调用；`eval_code_episodes.jsonl`包含逐轮原文和完整评分；`eval_gsm8k_records.jsonl`包含数学原文；训练另有评分前候选日志。包含隐藏测试信息和失败详情的运行产物留在实验机，不直接上传GitHub。

本地/CPU测试只能证明协议、记录和评分边界；真实GPU训练、显存和数值行为需要另行批准的目标机器验证。

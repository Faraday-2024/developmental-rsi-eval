# 来源与准备审计

新增逐项文献审计（2026-12-05）：见 [EXP-001～007 相关工作与方案修订](related_work/experiment_literature_review_2026-12-05.md)、[28 项来源记录](related_work/sources_2026-12-05.json)及[21 个官方仓库的版本/README 记录](related_work/repository_audit_2026-12-05.json)。本轮是独立的只读检索，不是下面历史准备流程的重跑；未安装或运行上游代码，未修改冻结实验与评分。多数论文仅核对摘要及官方说明，阅读深度逐项列出；仓库许可证元数据不代表数据许可。
审计日期：2026-12-05（Asia/Shanghai）。这是服务器准备记录，不是实验报告。

## 环境
Ubuntu 22.04，Python 3.11.13，1 核 CPU，16 GiB 容器内存，无 GPU。
继承系统 torch 2.8.0+cu128 的独立 venv；未改驱动或系统 PyTorch。
项目在 /root/rivermind-data/developmental-rsi-eval。
服务器无法直连 huggingface.co，使用 hf-mirror.com。GitHub 可达。
镜像 revision 和权重哈希已通过客户端与官方 HF API 独立核对。
所有资产在本机数据盘；GPU 换机时需保留挂载的数据盘。

## 来源
| 来源 | revision | 许可证 | 范围与执行情况 |
|---|---|---|---|
| https://github.com/safety-research/self-modeling-eval | 5db6fb3c5170f2afcd54cc669a1a1127da6d2edd | MIT，已读取 LICENSE | 已下载 references/self-modeling-eval；README、pyproject.toml、uv.lock 已检查；未安装或运行其代码 |
| https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct | 989aa7980e4cf806f80c7fef2b1adb7bc71aa306 | Apache-2.0 | BF16 safetensors、配置和 tokenizer；离线检查，不加载权重 |
| https://huggingface.co/Qwen/Qwen2.5-7B-Instruct | a09a35458c702b33eeacc393d103063234e8bc28 | Apache-2.0 | BF16 safetensors 四分片、配置和 tokenizer；完成状态见 preparation.json |
| https://huggingface.co/datasets/openai/gsm8k | 740312add88f781978c0658806c59bc2815b9866 | MIT，数据卡 | main train 7473 / test 1319；下载和 parquet 检查 |
| https://huggingface.co/datasets/allenai/ai2_arc | 210d026faf9955653af8916fad021475a3f00453 | CC-BY-SA-4.0，数据卡 | ARC-Challenge train 1119 / validation 299 / test 1172；下载和 parquet 检查 |

## 复用与依赖边界
Self-Modeling Eval 测量输入扰动后的行为预测，不直接提供本项目的自身正确性预测。
后续可参考接口和结果格式，另写小型适配器；这不是 E1-E10 或论文的严格复现。
入口：scripts/experiments/run_self_modeling_mixed.py。
其依赖包括 safetytooling Git commit 3117839f0cdf5b4a56c8fc00299c199330ee2b2f、
math-verify、datasets>=4.4.2、anthropic、openai、python-dotenv、pyyaml、numpy。
README 要求安装后对 safetytooling 打补丁。本次没有运行补丁或安装脚本。
本项目的轻量准备环境使用 datasets==4.4.1，不能视为该仓库的完整运行环境。
无需 API 密钥，API 使用量为 0。未下载 VLM、模拟器或训练扩展。
AbstentionBench 非 EXP-001 主实验，本阶段不安装或执行。
P(True)/P(IK) 定义参考：https://arxiv.org/abs/2207.05221v4。

## 准备过程异常
首次 7B revision 录入多一个字符，服务器拒绝该 revision；已更正为官方 40 位 commit，
并添加 revision 格式检查。已下载的其他资产不受影响，从缓存继续。
首次日志和状态保留在 logs/prepare_assets.first_attempt.log、
manifests/preparation.first_attempt.json；当前日志 logs/prepare_assets.retry.log。
这不是模型失败或科学观察，不计入实验样本。

## 当前阶段边界
没有模型生成、训练或正式实验，完成的模型实验样本为 0。
READY_FOR_GPU 只表示准备完成。GPU 分配后仍需检查驱动、显存和真实 smoke，
正式实验计划与预算待研究者审核。完整路径、哈希和准备状态见 manifests/preparation.json。

Source loader inspection: its GSM8K loader calls load_dataset with split=test and no revision. EXP-001 needs a separately pinned data adapter.

Download recovery: slow connections on the final two 7B shards were resumed from modelscope.cn, pinned mirror revision 077a6aff06a7d75066ecc3abe12ce0d673873603. Mirror metadata SHA-256 and size match the official HF files exactly. Exact HTTP Content-Range is checked before appending; full-file SHA-256 is checked after transfer. See manifests/download_recovery.json and logs/recover_download.log.

Implementation update (2026-12-05): the independent EXP-001 adapter, fixed prompts/parsers, budget supervisor, journaling, frozen baselines, clustered paired bootstrap, transfer report and reliability plots are implemented. CPU tests and CLI report reproduction are separate TEST_DOUBLE evidence. Original model generation configs have unequal repetition penalties (1.1 vs 1.05); explicit shared greedy decoding overrides both to 1.0. Real GPU model execution remains zero.

Real GPU update: RTX 4090 D 24GB, driver 580.119.02, BF16/SDPA. V1/V2 smoke format failures are preserved. Active prompts/scoring v3 were frozen before any formal test generation, and both models passed 40-question smoke. Test count 60. Per-run revisions and complete system/user prompt hashes are retained. Proposed formal cap reduced to 3 hours based on measured timings; approval remains pending.

V4 remediation update (2026-12-05): Four critical preflight defects resolved; 116 CPU tests pass. Existing 80 outputs replayed with 79 definitive selections and one truncated answer rejected. All raw hashes preserved. No new real-model calls or formal runs. See docs/reviews/EXP-001-v4-review.json; researcher approval remains pending.

Formal execution update (2026-12-05): unchanged v4 full-v4 completed on RTX 4090 D BF16: 4800 calls, 5680.31 seconds. Source/data/model revisions remain fixed. Scientific validation is pending because frozen grammar misses some explicit final selections; original records and labels preserved. See reports/EXP-001.md.

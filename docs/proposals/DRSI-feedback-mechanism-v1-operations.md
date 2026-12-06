# DRSI-FEEDBACK-MECHANISM-v1 运行交接

本页是[固定科学设计](DRSI-feedback-mechanism-v1.md)的实施说明。当前只批准实现与CPU核验；本页的命令和模板不授予真实运行权限。[配置](../../configs/feedback-mechanism-v1.json)、[自审](../reviews/DRSI-feedback-mechanism-v1-review.json)和[scope](../../evidence/DRSI-FEEDBACK-MECHANISM-v1/runtime_scope.json)共同绑定实验。

## 1. 固定执行

- 单一Pythia-1b预训练轨迹的step16000和step143000；所有revision、5项文件/检查点的大小与哈希固定。模型与框架不自动升级。
- 两检查点各36个资格查询，均须接口4/4、MAP≥28/32；然后各4608个正式查询。总上限9288个样本前向，不计为9288次批调用：batch=8时完整运行1162个批调用。不得额外warmup推理。
- 顺序固定：早期资格→晚期资格→晚期正式→早期正式。两点资格通过才进入任一正式查询；晚期模型复用已载入对象，合计3次模型加载、每个资产至多下载一次，不跨查询保留模型状态。
- 用原设计生成器生成相同prompt、顺序/标签分布与正确目标。每条输入right-pad512、pad id0、明确attention mask与position ids，不加BOS/EOS、不截断、不用chat模板。
- 取每行最后一个有效token位置的全词表logit；保存4选项原始logit、全词表log-partition、选项概率质量、margin、选项、prompt哈希、样本/批ID和显存统计。精确平局按A/B/C/D；不生成、不训练。
- 正式加载为BF16/eager，关闭缓存/隐藏状态/注意力输出，eval且禁用梯度。缺权重或未知多余权重停止，不以随机初始化补齐；只容许已知旧GPT-NeoX注意力mask缓冲区为多余键。
- 不自动重试、恢复、换参数或扩大任务。固定results目录排他创建，失败保留部分记录，换run_id不能重置本研究。

## 2. 本轮CPU核验

从仓库根目录使用现有Python运行，无需模型栈：

```text
python scripts/feedback_mechanism_run.py prepare
python scripts/feedback_mechanism_run.py validate
python tests/test_feedback_mechanism_run.py
```

prepare只生成固定公开任务与scope；validate不导入Torch/Transformers或联网。测试数据全标TEST_DOUBLE，正式分析入口拒绝它。Windows测试数值/记录路径，已有本地WSL验证真实Linux进程超时与父进程死亡清理；两者均不是预训练模型测试。准确结果见[runtime_checks.json](../../evidence/DRSI-FEEDBACK-MECHANISM-v1/runtime_checks.json)。

## 3. 资源定义与本轮澄清

7200秒/30元为**尚未分配的总租赁上限**，自实例计费起算，包含安装、下载、加载、资格、正式推理、失败与等待。费率、固定费用及计费取整须由研究者绑定。程序以当前剩余租期设置独立Linux进程监督；监督者异常退出时保守时间预留不返还。

**Python退出不会停止实例计费。** 本程序不操作云平台或自动部署。真实运行须先由实例所有者确认平台自动停机时间，且该时间不得超过墙钟与按计费粒度计算的费用上限；审批记录必须保留该确认。本实现无法独立认证云平台确实按记录停机，费用保证依赖该外部设置。

原方案“12GiB显存上限”在这里明确为**PyTorch缓存分配器的限额与峰值reserved统计**，不是总进程瞬时显存的硬隔离。CUDA上下文及分配器外内存不由该API完整覆盖。运行审批必须明确接受这一测量边界；若研究者要求总进程硬限额，本版不得冒称已实现。官方依据见[runtime_sources.json](../../evidence/DRSI-FEEDBACK-MECHANISM-v1/runtime_sources.json)。

固定资产总8,098,528,700字节，其中两份权重8,094,299,152字节；下载总上限9GB。已有资产仍逐项校验，不重复下载。下载仅在批准后的受监督worker中发生，单次流式请求、不重试，部分文件保留为.part。网络/加载失败只记工程失败，不进入正式科学分析。实际GPU峰值、完成时间及模型兼容性尚未测得。

## 4. 运行审批模板（当前未批准）

以下只是说明性模板；本轮不创建真实approved=true文件。scope与review哈希以交付版本为准；实例信息/价格/时间不得填猜测值：

```json
{
  "approved": false,
  "approved_by": null,
  "protocol": "DRSI-FEEDBACK-MECHANISM-v1",
  "scope_sha256": "<runtime_scope.json的LF-SHA256>",
  "review_sha256": "<review.json的LF-SHA256>",
  "accept_allocator_only_vram_limit": false,
  "site": {
    "hostname": "<实际主机名>",
    "gpu_uuid": "<实际GPU UUID>",
    "gpu_name": "<nvidia-smi原始名称>",
    "hourly_price_cny": null,
    "fixed_charge_cny": null,
    "billing_quantum_seconds": null,
    "lease_started_at": "<含时区的实际起租时间>",
    "provider_auto_stop_at": "<平台已设置的停机时间，含时区>",
    "auto_stop_confirmed_by": null
  }
}
```

目标运行环境为Linux x86_64、Python3.11和配置内固定依赖。主机名、单卡UUID/名称、运行版本、磁盘空间和CUDA可用性先验证，失败不回退CPU语言模型推理。真实版本/驱动/内核写environment.json；当前没有借CPU验证替代GPU端资格检查。

批准后的命令（本轮不执行）：

```text
python scripts/feedback_mechanism_run.py run --approval /private/researcher-approval.json
python scripts/feedback_mechanism_run.py analyze
```

## 5. 证据与判断

results/DRSI-FEEDBACK-MECHANISM-v1包含scope/review/approval副本、identity、environment、下载/门控事件、逐批预记账、逐样本响应、completion、finished和监督预算。原始记录fsync后才完成批记账；未完成、不合来源、错prompt、重复/缺失样本、门控失败或logit/选项矛盾均拒绝正式分析。日志及哈希是来源与完整性核验，不是第三方签名或独立外部复现。

分析直接使用原设计的精确分数和阈值，报告I、J、各阶段bE/bG、词汇块和类别分解；不报总体CI。模拟算法的漂亮成绩只验证程序，不支持任何真实认知假设。资格失败与正式无差异按原决策表结束，后续实验另由研究者批准。

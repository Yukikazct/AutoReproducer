# 2026-10-30 晚间修复与验证记录

工作截止时间为当日 21:00（Asia/Shanghai）。本记录保留本轮事实与未完成项，不改写下午已有实验结论。最终修正已通过双版本全量与重点回归、真实 PDF 验证，并已推送。21:01 最终核对时，当前提交的远端检查为 24/24 项成功、0 项失败、0 项仍在运行。

## PR #71 冲突处理：已提交并推送

已将 `main@b20de473f22e3db35b7a4626190f05f0759954af` 合并至 `codex/p0-recovery-hardening-20261024`，解决 15 个文件的冲突。合并提交为 **`fb503c2213597c9e47db4becaa97212261f84b21`**，远端 SHA 已核对，GitHub 显示 `MERGEABLE`。PR 保持打开，未合入 main。

合并保留阶段协作、共享恢复预算、取消来源、被中断结果的持久化、有限轮次源码修复与候选反馈。补充统一了旧格式和嵌套清理回执的判定，保留清理未确认时的工作区，修复作者数据恢复绕过共享模型请求预算的问题，并在 v6 报告中保留普通 AI 复现判断。后台 API 版本统一为 16。

Windows CI 的完整双编码回归时限从 45 分钟增加到 60 分钟，Linux 保持 30 分钟。依据是 main 最近一次 Windows 3.12 检查已用时 43 分 26 秒，合并后的回归范围进一步扩大。全部检查保留。

| 验证 | 结果 |
| --- | --- |
| Python 3.12 / UTF-8 全量 | 5,974 passed / 200 skipped |
| Python 3.11 / 默认编码全量 | 5,978 passed / 196 skipped |
| 原生 CPU 集成选择 | 87 passed / 0 skipped |
| 最终源码与测试快照 | 验证期间未变化，与提交内容一致 |
| 暂存区检查 | 无冲突标记、未解决索引或凭据匹配 |

跳过项保留原始测试原因，不计作通过。完整回执见 [交付审计](../.tmp/pr71_delivery_audit_20261030.json)、[推送与 PR 状态](../.tmp/pr71_push_receipt_20261030.json) 和 [main 的 CI 时长](../.tmp/pr71_main_ci_duration_20261030.json)。19:36 的远端检查为 20 项成功、3 项运行中、1 项失败；PR 保持 `MERGEABLE`，检查尚未全绿。

### Windows CI 取消用例：已修正并推送

合并提交的 push 工作流 `41043806397` 中，Windows Python 3.12 默认编码完整回归出现 1 项失败：`test_cancelled_dependency_recovery_preserves_meter_and_confirms_cleanup` 预期 `repair_actions=1`，实际为 0。同一任务随后的 UTF-8 完整回归通过。

用例目前通过 `runtime_repair_environment.json` 是否存在触发外部取消。生产顺序是先写出待用的环境配置，随后在 `record_repair` 中预留修复预算并保存计量回执，之后才执行安装重试。因此，文件存在并不能证明该次动作已记账。隔离产品副本在该间隙增加 2 秒调度延迟后，Python 3.12 与 3.11 各完成 6 项诊断：旧触发点稳定得到 0 次，`recovery_meter.json` 已记账触发点稳定得到 1 次，取消和清理均确认。候选修正只改变测试触发条件，保留精确的 1 次断言；生产源码与正在验收的运行保持冻结。

Python 3.11 第一次临时诊断因更深的工作目录在进入取消场景前返回 `ValueError`；原始 6 项失败记录保留。改用较短临时路径后 6 项通过，该第一次诊断不计入通过结果，不据此宣称产品问题已修复。

[原始失败日志](../.tmp/pr71_failed_windows312_push_20261030.log) · [隔离时序诊断](../.tmp/ci_cancel_race_probe_20261030/test_cancel_meter_probe.py)

20:14 已推送两个限定范围的提交：`9e3b8aac65c13426c64741161d8de528f494c430` 保存作者汇总次数及来源、拒绝矛盾次数；`f0db2e0008f307afd1900544d0e2c90586846c55` 将取消测试同步到已记账回执。远端 SHA 与本地一致，PR #71 保持打开且 `MERGEABLE`。本轮只提交 3 个源码文件与 2 个测试文件，跟踪文件工作区干净；报告、实验结果及原有 stash 均保留。

[最终推送回执](../.tmp/evening_push_receipt_20261030.json)

## 最终提交的本地验收：已完成

| 验证 | 结果 |
| --- | --- |
| Python 3.12 / UTF-8 全量 | 6,053 passed / 200 skipped |
| Python 3.11 / 默认编码全量 | 6,057 passed / 196 skipped |
| Python 3.12 重点回归 | 627 passed / 0 skipped |
| Python 3.11 重点回归 | 627 passed / 0 skipped |
| 最终源码 SGC PDF 流程 | 已完成，环境释放，任务关闭 |
| GPR-GNN 成功输出在最终解析器中的只读回放 | 指标及来源字段完全一致 |
| 跟踪文件工作区与交付范围 | 干净，仅限定 5 个代码与测试文件 |

两套最终全量分别于 20:43 和 20:45 正常结束，每套收集 6,253 项，验证期间源码与测试哈希未变化。Git 对 5 个交付文件进行了 CRLF/LF 换行规范化：原始文件字节哈希不同，但规范化后的完整文本与包含行列位置的 AST 完全相同。此项与逐字节相同区分记录，没有因换行差异重写已完成的运行证据。

[最终完整审计](../.tmp/evening_delivery_final_20261030.json)

## 合并后的真实 SGC PDF 验证：已完成

从原始 PDF 经生产后台、真实 DeepSeek 调用和作者命令执行，完成运行 `repository_4cc1cd6fd26141aa9001173cef996470`。模型实际调用 7 次，作者源码版本为 `2c7a2727e82e462d8ef9d6e57f0b08888e16488f`。

```text
python citation.py --dataset cora --tuned --no-cuda
```

作者命令正常返回，观察到 100 次优化器更新，测试输出为 `0.8100`。普通 AI 判断为 `ai_reproduced`，但比较为 `reference_only`，`paper_metrics_verified=false`，严格核验为 `not_requested`。单次作者运行不能等同论文的 10 次均值或严格独立复现。

54 个原始文件哈希未变；7 个证据 ZIP 成员及报告附件哈希核对通过。报告、结果与保存的评估记录一致。环境已释放，任务已关闭，92 个文本证据文件扫描无凭据匹配。

[源码与 ZIP 完整性](../.tmp/pr71_sgc_integrity_20261030.json) · [报告与附件一致性](../.tmp/pr71_sgc_artifacts_20261030.json)

### 最后两处修正后的新 SGC PDF 验证：已完成

最终源码再次从真实 PDF 经生产后台完成运行 `repository_ee9f2e7e77514dce8f67e877f5f50ae5`。作者版本与命令同上，模型调用 6 次，观察到 100 次优化器更新。54 个原始文件与 7 个 ZIP 成员核对通过，报告与结果一致，环境已释放，任务已关闭。普通评估为 `ai_reproduced`，`paper_metrics_verified=false`、严格核验 `not_requested`；仍不属于严格独立复现。

Python 3.12 / UTF-8 与 Python 3.11 / 默认编码各通过 627 项重点回归、0 跳过，覆盖指标、对比语义、报告、结论和两个真实外部取消用例。最终只读回放覆盖 30 次保存运行、46 段成功输出，仅 5 段 GPR-GNN 汇总新增次数与来源；原始历史结果未改写。最后的解析器逐字段回放本轮 GPR-GNN 输出，结果与保存证据一致。交付范围的 95 个文本文件无凭据匹配。

[推送前审计](../.tmp/evening_delivery_prepush_20261030.json) · [最终 SGC 完整性](../.tmp/evening_final_sgc_integrity_20261030.json) · [最终历史回放](../.tmp/summary_header_corpus_delivery_20261030.json)

## 作者输出的重复次数证据：GPR-GNN 与最终补充验证已完成

本轮新增修改限定在指标解析、比较语义、来源标识与对应测试。支持紧邻统计行的明确作者汇总头，例如 `GPRGNN on dataset cora, in 100 repeated experiment:`，保留具体步骤、输出流和原始日志行。此类次数明确标记为作者汇总所报，未独立计数。

解析拒绝上下界、未来计划、否定、次数范围、负数、种子编号、裸 `n` 值和论文参考次数；冲突次数保持未知。不会跨步骤、输出流、空行、失败尝试或多个汇总头借用次数。结构化指标仍优先，外部注入的汇总来源字段会丢弃。单位保持显式证据要求，不按数值大小推断。

已完成 615 项扩大回归，以及后续 290 项边界回归。只读回放 28 次历史运行、42 段成功输出，只有 4 段 GPR-GNN 汇总新增次数；历史结果与报告哈希未变。

19:45 前，冻结版本的两套全量回归均已结束：Python 3.12 / UTF-8 为 6,047 passed、200 skipped；Python 3.11 / 默认编码为 6,051 passed、196 skipped，源码和测试哈希未变。另发现同一行含多个不同次数时，汇总头仍可能补入次数。内存候选修正通过 5 个针对性诊断，并确认不改变 GPR-GNN 的正常汇总解析；等待当前真实运行完成后再应用并验证，以上全量结果不冒充该后续修正的全量结果。

[最终源码只读回放审计](../.tmp/summary_header_corpus_final_20261030.json) · [运行状态](../.tmp/evening_work_state_20261030.json)

19:01 启动新的双版本全量回归与真实 GPR-GNN PDF 运行。作者版本为 `4e0a7ee5435058b70eaec3c23c55fb96dc37f2d5`，已冻结 20 个原始文件与以下命令；作者默认 `epochs=1000`、`early_stopping=200` 保留。

```text
# cwd: src
python train_model.py --RPMAX 100 --net GPRGNN --train_rate 0.025 --val_rate 0.025 --dataset cora --lr 0.01 --alpha 0.1
```

运行 `repository_483171b26876460ca850ce93580ffd66` 于 20:07 完成。首次执行完成 100 次后在 NumPy 不规则数组均值处报错；生产兼容恢复保留原始命令，第二次重新完成 100 次，退出码为 0，观察到 21,012 次优化器更新。原始 20 个源码文件哈希未变，7 个 ZIP 成员验证通过；环境已释放，任务已关闭，报告与结果一致。7 次真实模型调用、两次完整执行均有记录。

作者原始输出为测试均值 `79.3774`、标准差 `1.6925`、验证均值 `81.3824`。测试和验证统计都保留 `runs=100` 与 `gprgnn_cora:stdout:2` 的确切汇总来源，标注为作者汇总所报次数。输出未显式给出单位，保持未知，不按数值大小推断百分比。论文指标配对未通过来源校验，比较为 `unavailable`，普通评估为 `blocked / insufficient_evidence`，保留 `author_code_completed`；`paper_metrics_verified=false`，严格核验为 `not_requested`。这不是新论文严格独立复现。

20:08 后的最终解析器对该次成功输出进行只读回放，指标、标准差、次数和来源字段与保存结果完全一致。最后的守卫同时拒绝单指标行与多指标行中的矛盾次数，并保留冲突说明；两套最终全量、双版本 627 项重点选择和新的 SGC PDF 入口均已通过。

只读排查发现，两个模型配对尝试都提交了不能匹配任何单个原始 PDF 片段的 `context_quotes.split`。原文在页末被脚注、换页和后续表格打断；模型第二次解释声称已修正，但保留了相同的无效引文。来源门槛正确阻止了该配对。后续应改善较短、可逐字核对的上下文片段提示，保留原始来源校验；本轮不改变历史配对结果。

[本轮冻结记录](../.tmp/evening_summary_protocol_freeze_20261030.json) · [GPR-GNN 交付审计](../.tmp/evening_summary_delivery_audit_20261030.json) · [源码、ZIP 与报告完整性](../.tmp/evening_summary_integrity_20261030.json)

## 原生崩溃诊断：根因仍未确认

下午保留的 Python 3.12 原生访问冲突仍是未解决风险。晚间同一保存用例的 40 次诊断运行未再出现原生崩溃；这不构成修复证据。

本轮找到与 16:32 事件对应的本地 `python.exe.7792.dmp`，仅读取，未上传。转储 SHA-256 为 `fbdd41513de8a817d4a3cb603093b0041fd487722b90c95afee4b5e7c7aaf668`。从 Python 官方 3.12.10 符号包提取 PDB，其 GUID `BCE8A026179B4DF78F3A5EB76C30A449`、Age 1 与本机 DLL 一致。

异常为读取访问冲突，位置 `python312.dll+0x85085`，匹配 `_PyEval_EvalFrameDefault` 的 `Python/bytecodes.c:577`，即 `STORE_SUBSCR_DICT` 的字典类型检查。该位置只能确认发生异常时的操作，不能独立确定根因或归责某个组件。

已按匹配 PDB 的类型偏移找到异常线程，但转储缺少读取 Python 帧所需的堆地址 `0x200d4860750`，未恢复完整 Python 调用位置。保存的原始栈地址候选未经过展开，不能当作真实调用栈。下一步需要可重复触发以及包含相应堆内存的转储。

后续使用匹配 PE 的 x64 展开元数据、转储中的真实栈内存与 Windows `StackWalk64`，获得 328 个原生调用帧，栈指针递增，所有程序地址均落在已核对映像的可执行节内，最终到达进程入口与系统线程启动层。异常附近包含 `type_new_init_subclass` 和模块导入调用链。这补足了原生调用链，但仍无法确定具体 Python 函数或内存损坏来源，不构成根因或修复确认。

[40 次诊断](../.tmp/evening_native_crash_probe_20261030.json) · [转储与模块](../.tmp/native_dump_analysis_20261030.json) · [匹配符号](../.tmp/native_dump_symbols_20261030.json) · [Python 调用帧读取边界](../.tmp/native_python_frames_20261030.json) · [原生调用链展开](../.tmp/native_dump_unwind_20261030.json)

## 21:00 截止交接（21:01 最终核对）

远端最终状态采集于 21:01:06。最终远端提交为 `f0db2e0008f307afd1900544d0e2c90586846c55`，SHA 核对通过，PR #71 为 `MERGEABLE` / `CLEAN`，保持打开。当前 24 项远端检查成功、0 项失败、0 项运行中。

本地测试和作者运行均已结束，跟踪文件工作区干净，原有 stash 保留。后续诊断包括原生访问冲突根因与 GPR-GNN 跨页引文选择，未宣称已解决。

[21:00 交接回执](../.tmp/evening_cutoff_20261030.json)

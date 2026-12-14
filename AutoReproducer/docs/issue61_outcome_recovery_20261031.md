# #61 自动纠正与本机真实 PDF 验证

工程修复和本机验证已完成。自动补参及真实完整复跑由 final2 覆盖；随后引用反馈增量由保存输出的真实 API 再分析、575 项回归与 final3 完整 PDF 流程验证。final3 的 DGC 因原 AI 证据不足未启动 child，不能将它记为纠正分支覆盖。仅处理本机验证，不处理 GitHub CI。

## 实现范围

- 作者正常退出且进程清理确认后，依据原比较与 AI 判断判断是否需要纠正。不会修改原判断、原容差或按测试结果搜索参数。
- 仅当固定 README 指定的作者复现命令唯一、与冻结入口/数据集一致，且能证明原命令遗漏了作者参数时，补齐这些参数。显式参数、seed、训练轮数、数据和作者源码保持不变。静态输入有歧义、清理未确认、数据恢复缺少独立复制合同时保留 unresolved。
- 最多一次独立工作副本与独立 spec/source packet 的完整作者复跑。最终使用实际 child 结果，不选两轮中更好的成绩。原运行六份核心工件保留。
- canonical run_dir 保持根目录，active_attempt_dir 明确指向唯一 child；结果、报告、清理和运行状态一致收尾。未启动纠正或准备失败时，报告明确仍使用原运行。
- 比较摘要记录本次 argv 的显式值及唯一静态 argparse 默认值，不再把未执行 launcher 中的参数当成本次输入。此摘要不证明解析后的配置或运行时有效值。
- 未知引用 ID 的反馈同时列出所有被选择的错误 ID 及真实来源目录。只有同一指标先被未知 ID 遮挡、解决 ID 后暴露原文字面标签错误时，额外允许一次比较纠正；总计最多三次请求，其他情况仍最多两次。第三次不能增加其他指标，哈希、原文、观测值及上下文校验均保留。
- 官方 DGL HTTPS raw ZIP 与本次加载的八份 raw 文件可以逐字节比对。匹配当前官方快照不代表不可变发布校验和、processed graph/masks、论文完整协议或独立模型数值验收；离线默认不下载。

## 最终本机测试

最终源码综合测试：**575 passed、10 skipped、0 failures**，75.80 秒。跳过项需要独立 Torch 2.5.1+CPU / NumPy 1.26.4 或 reviewed DGL 1.1.2 / CPython 3.11 fixture 环境，没有计作通过。另有 PyPDF2 弃用警告。

回执：[综合测试 XML](/D:/code/AutoReproducer/AutoReproducer/.tmp/outcome_recovery_delivery_final3_20261031.xml)；[20 份源码/测试的交付范围检查](/D:/code/AutoReproducer/AutoReproducer/.tmp/issue61_delivery_scope_audit_final3_20261031.json)。交付范围检查 11/11，通过 index/工作区一致性、AST、diff 和两枚授权测试凭据的精确零匹配扫描。

## DGC/Citeseer 验证合同

真实输入 PDF SHA-256 为 `295dae352e820b0db6817ca5b6ec5f338bb27c74c39960f4eb519aec2842307e`，作者仓库 `yifeiwang77/DGC` 固定版本 `f91b35a0d4388660e250d575d4c1b8fef41d7039`。

真实 API 首先从 PDF 与作者原文规划完整命令。回归 harness 只在首次规划后预先移除 `--T/--K/--lr/--weight_decay`，保留原 CPU 开关和其余设置；使用作者真实默认值运行。未注入模型指标、判断、补丁或纠正命令。这是旧论文的**受控遗漏回归**，不是自然发生的 AI 规划缺陷或新论文 holdout。

唯一作者原文纠正命令：

```text
python main.py --dataset citeseer --T 3.78 --K 300 --lr 1.39 --weight_decay 2e-4 --no-cuda
```

两轮均应完成作者原版 10 trials × 100 epochs（1000 optimizer updates），数据、source manifest、seed 和训练协议不变。

最终 final3：`COMPLETED`，310.83 秒，root `e51d5dfc7e234df592063c3a7d1b398a`。真实 10 trials/1000 updates，**70.88%±0.04%**。比较第二次请求修正非字面方法名后通过引用校验，`validation_errors=[]`；普通 AI 因论文 split/table-column 及配置证据缺口判 `insufficient_evidence`。policy 正确保留 `not_needed`，没有 child，也没有改判或靠缩放容差强行重跑。strict `not_requested`，`paper_metrics_verified=false`。

原 baseline 六工件、原 AI 与 2.5pp/null 容差保持不变；32 项 source、8 项数据、12 项 capture、spec、CLI、结果与报告绑定核对通过。final2 的 149 个历史证据文件哈希未变。

- [final3 真实 PDF 回执](/D:/code/AutoReproducer/AutoReproducer/data/recovery/e51d5dfc7e234df592063c3a7d1b398a/acceptance_receipt.json)
- [final3 独立审计](/D:/code/AutoReproducer/AutoReproducer/.tmp/issue61_outcome_citeseer_final3_independent_audit_20261031.json)
- [final3 生产报告](/D:/code/AutoReproducer/AutoReproducer/data/recovery/e51d5dfc7e234df592063c3a7d1b398a/reports/Dissecting_the_Diffusion_Proce_20261031_214658.md)
- [final2 实际纠正与完整 child 审计](/D:/code/AutoReproducer/AutoReproducer/.tmp/issue61_outcome_citeseer_final2_independent_audit_20261031.json)
- [保存 child 输出的只读真实 API 再分析](/D:/code/AutoReproducer/AutoReproducer/.tmp/issue61_citeseer_child_final2_reanalysis_20261031.json)

## CCA-SSG 正常流程

从真实 CCA-SSG PDF 走正常生产流程，无命令、加载器或指标注入。使用作者 README Cora 命令、原 DGL `CoraGraphDataset()`、CPU，50 epochs 加原作者 2000 轮线性评估，总 2050 optimizer updates。

最终 final3：`COMPLETED`，291.03 秒，root `0b947654a06e428eae563ef5ef059c29`，准确率 **84.00%**、2050 updates。比较在第二次请求纠正非字面方法标签后通过所有引用校验，普通 AI 结论仍为 `partially_reproduced`，没有纠正 child。

独立审计 **66/66 通过**：另行下载的官方 ZIP 与实际八份 raw 文件一致，201 份生产源码 before/after/current SHA 一致，结果/报告/清理绑定正确。`dataset_provenance_verified=false`、`paper_metrics_verified=false`、strict `not_requested`，没有提升为完整数据协议或严格数值验收。

- [final3 回执](/D:/code/AutoReproducer/AutoReproducer/.tmp/issue34_ccassg_canonical_real_pdf_final3_20261031.json)
- [66 项独立审计](/D:/code/AutoReproducer/AutoReproducer/.tmp/issue34_ccassg_canonical_final_audit_final3_20261031.json)
- [源码冻结证据](/D:/code/AutoReproducer/AutoReproducer/.tmp/issue34_ccassg_final3_source_freeze_20261031.json)
- [生产报告](/D:/code/AutoReproducer/AutoReproducer/data/recovery/0b947654a06e428eae563ef5ef059c29/reports/From_Canonical_Correlation_Ana_20261031_214719.md)

## 保留的历史尝试

| 尝试 | 实际结果与边界 |
| --- | --- |
| DGC `44409039…` | harness 对正常 CPU 开关的预检查失败；未训练，released。 |
| DGC `fed1741f…` | harness entrypoint 格式预检查失败；未训练，released。 |
| DGC/Pubmed `17399c1d…` | 两参数遗漏，10 trials/1000 updates，79.02%；AI 接受数值但整体部分复现，没有 child。 |
| DGC/Pubmed `0e9f0c51…` | 四参数遗漏，79.50%；比较引用失败，assessment 证据不足，没有 child。 |
| DGC/Citeseer `e5cdcd80…` | 四参数遗漏，70.88%；未知 evidence ID 阻塞，没有 child。 |
| SGC/Cora `8003015d…` | 正常旧论文回归，81.00%、100 updates；bundled 数据，未覆盖官方 DGL raw 分支。 |
| CCA `c4e8bf07…` | 完整 2050 updates，84.60%，独立审计 52/52；保留原记录。 |
| CCA `e56a6903…` | 完整 2050 updates，84.20%，独立审计 61/61；保留原记录。 |
| CCA final2 `961b2375…` | 完整 2050 updates，82.30%，63/63 审计、8 raw 官方快照匹配；AI 部分复现，未触发纠正，报告正确保留原运行。 |
| DGC final2 `f9b0794f…` | 自动纠正实际触发，两轮各10 trials/1000 updates，70.88%±0.04% → 73.22%±0.189%；比较先修 ID 后才暴露非字面方法名，预算耗尽，最终 evidence insufficient / unresolved。原 baseline 六工件未变，收尾一致且 released。 |

final2 保存输出的真实 API 只读重分析经三次提取通过原文引用校验、无 validation_errors，普通 AI 仍为 partially_reproduced；原工件哈希未变。该诊断不覆盖原运行结果，也不代替新源码的完整 final3 验证。原模型关于配置差异或随机性的解释保留为模型判断，未把未经独立证实的因果归因当作事实。

## 清理与交付

旧默认依赖根保留历史外部中断的清理未确认门禁，没有复用，也未将 owner 死亡或锁释放视作清理证明。

最终指定 **12/12** 新运行均有终态回执，当前生产 task_status 全部 inactive、released，无活动 worker/run/execution/blocker、orphan 或清理异常。[最终清理核对](/D:/code/AutoReproducer/AutoReproducer/.tmp/issue61_delivery_task_cleanup_final3_20261031.json)。

DGC final3 扫描 89 个文本及 4 ZIP/32 解压成员，final2 扫描 146 个文本及 6 ZIP/48 成员，均为凭据零匹配、无读取错误或跳过；CCA final3 文本及 ZIP 8 成员的 CRC/manifest/解压凭据扫描通过。20 个暂存 blob 与 binary staged diff 对两枚聊天授权凭据精确匹配为零。报告、PDF、运行产物、审计与原有未跟踪文件留在本机，提交仅包含本轮 20 份 Python 源码/测试。

20 份源码/测试已提交并推送至 `codex/p0-recovery-hardening-20261024`，提交 [31249f572ebdd8b77762d819423509c9395dd41b](https://github.com/Yukikazct/AutoReproducer/commit/31249f572ebdd8b77762d819423509c9395dd41b)。`git ls-remote` 与本地 HEAD 完全一致，tracked 工作区干净，没有推送到 main。[#61 已按自动尝试机制的功能范围关闭为 completed](https://github.com/Yukikazct/AutoReproducer/issues/61#issuecomment-6544305884)，评论完整保留上面的未触发、比较受限及严格证据边界。

#27、#30、#34、#41、#42 的完整验收条件仍未由本轮证据覆盖，保持开放。

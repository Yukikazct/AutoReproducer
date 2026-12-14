# 2026-10-29 晚间修复与验收

用户要求继续修复至北京时间 19:00。本文记录下午交付之后的增量工作；[下午报告](afternoon_validation_20261029.md)、历史结果和测试回执保持原样。GPU 已获授权，本轮 GPR-GNN 延续 CPU 验证条件，数值库单线程、进程低优先级。没有提交或推送。

## 重复次数的原文语义修复

`src/author_comparison_semantics.py` 现在识别明确的主动或被动实验重复表述，例如论文原文 `We run each experiment 100 times with multiple random splits and different initializations.`。

同时修复误判：上界、下界、近似值、范围、否定、将来或条件表述，以及每秒运行次数、倍速等不能建立精确实验次数。检查会回到完整原始引用中的所有对应位置，防止缩短的 `context_quote` 把 `at most`、`not` 等限定词裁掉。不从 epoch、batch、任意循环或数据划分数量推断重复次数；保留原引用和来源。

首批用例在修改前重现 **23 failed / 69 passed**；后续补充裁剪引用和速率用例，总计新增 **44 个用例**。相关四组回归为 **310 passed**。比较成功门槛、方法身份、不确定度语义及严格验证状态没有因此放宽。

- [修改前回归](../.tmp/repetition_evidence_before_20261029.xml)
- [修改后回归](../.tmp/repetition_evidence_after_20261029.xml)
- [历史语料只读审计](../.tmp/evening_repetition_corpus_audit_20261029.json)：读取 21 个历史运行、核对 26 个次数字段、0 个错误；仅历史 GPR-GNN 论文次数从 unknown 变为有原文支持的 100。此回放不算新的生产验收，也未改写历史文件。

## 首轮真实 PDF 验证及发现

运行 `repository_4aa707acc866406db208d9bfe818df24`，17:47 启动，366.49 秒自然完成，调用真实 DeepSeek 7 次。从原 PDF 经仓库发现、命令规划、作者执行和比较报告进入完整生产后台流程，没有预设或预填命令。

AI 本次选择的是 README 的 Cora 演示：`python train_model.py --RPMAX 2 --net GPRGNN --train_rate 0.025 --val_rate 0.025 --dataset cora`，工作目录 `src`。实际执行 **2 次**，成功尝试观测到 **737 次优化更新**；均值 **81.6148%**，作者打印标准差 **0.0195**。不能把这一轮写成 100 次训练。

新逻辑在生产结果中把论文 `reference.field_evidence.runs` 核验为 **100**，对应 `pdf_p6_0` 的原句。论文值 **79.51%±0.36** 中的 ±0.36 保留为 **95% 置信区间**。实际次数和单位的字段语义证据仍为 unknown；系统也识别出学习率及重复次数差异，结论为 `ai_partially_reproduced / reference_only`，`paper_metrics_verified=false`、严格验证 `not_requested`。

NumPy 非齐次数组统计兼容错误触发受控恢复，按相同原命令重新完整执行；失败和成功执行目录分开。独立核对确认 20 个原始源码文件、8 个原始数据文件及 1 个处理后数据文件的哈希一致，7 个证据 ZIP 成员哈希有效，报告和结构化结果一致，环境 `released`，任务闭合。成功尝试的观测不累计失败训练。

- [生产运行](../data/runs/repository_4aa707acc866406db208d9bfe818df24/report.md)
- [入口回执](../.tmp/pdf_progress_20261029/gprgnn_evening_repetition_1793267221953382000/receipt.json)
- [原始文件及 ZIP 审计](../.tmp/gprgnn_evening_run_audit_20261029.json)
- [次数、PDF 来源及数据审计](../.tmp/gprgnn_evening_repetition_production_audit_20261029.json)

这一轮揭示了后续修复点：命令规划提示优先 README 示例，可能绕过作者已提供的正式复现脚本。正式脚本中的 Cora 命令为 100 次且学习率 0.01；README 演示为 2 次并采用默认学习率 0.002。

## 正式作者命令的选择优先级

在首轮全部回归完成后，调整 `src/author_execution_plan.py` 的规划提示：同一方法和数据集同时存在正式论文/表格复现命令及快速示例时，先读取正式脚本或配置并优先选择正式命令；保留其完整重复次数、学习率、种子、停止条件和启动器字面变量值。多数据集批量脚本可选其中一个对应实验，不削减该实验内部重复次数。没有对应正式命令时，README 示例仍然可执行。

没有添加特定论文判断、预填训练参数或改变命令验证器。无模型的原字面命令回退策略未改，因此这次改进属于真实模型规划指引；单次通过不能证明所有仓库和模型选择都完全稳定。

[真实模型只读规划探测](../.tmp/formal_command_priority_probe_20261029.json)调用 1 次，在不修改生产源码和历史运行的条件下选择了作者正式 Cora 命令。将同一提示应用到生产后，[相关命令规划回归](../.tmp/evening_planning_focused_change_20261029.xml)为 **116 passed / 12 skipped**。随后重新冻结生产源码并启动最终完整回归与真实 PDF 验证。

第二轮 `repository_0df7427896114897bc8b8cebd32848eb` 于 18:06:49 从原 PDF 启动，只通过已有接口选择方法 `GPRGNN` 和数据集 `Cora`，未指定命令。生产规划实际选择 `python train_model.py --RPMAX 100 --net GPRGNN --train_rate 0.025 --val_rate 0.025 --dataset cora --lr 0.01 --alpha 0.1`，对应固定作者版本 `4e0a7ee5435058b70eaec3c23c55fb96dc37f2d5`。

首轮作者训练进度达到 100/100，用时约 24:51，随后在 NumPy 非齐次数组汇总时失败。系统恢复后按原命令完整重跑；重跑最后打印进度为 **84/100**。18:55 达到事先设置的验收截止时间，测试程序发起取消，最终为 **ERROR / interrupted**，不是训练自然完成，也不是用户手动停止。总用时 2904.02 秒，环境已释放。正式命令的选择已经在真实 PDF 流程得到验证，但这一轮没有取得正式实验的完整结果。

[取消回执](../.tmp/pdf_progress_20261029/gprgnn_evening_formal_1793268409629431000/receipt.json) · [中断交接核对](../.tmp/gprgnn_evening_formal_interruption_audit_20261029.json)。后者确认外层和保存结果一致、运行目录及审计日志保留、20 个原始源码文件未变、任务关闭。回执里的 `cancellation_source=acceptance_time_budget` 才是来源；旧生产提示仍误写“用户已停止”，列为下一轮修复项。

## 首轮冻结快照回归

以下测试对应次数语义修复、正式命令优先级修改之前的快照。各回执均确认测试前后生产源码哈希一致；原生测试使用外置已验证的 CPU 缓存。

| 环境 | 通过 | 跳过 | 失败 |
| --- | ---: | ---: | ---: |
| Python 3.12 / UTF-8 全量 | 4992 | 184 | 0 |
| Python 3.11 / Windows 默认编码全量 | 4996 | 180 | 0 |
| Python 3.12 / Windows 默认编码重点回归 | 306 | 1 | 0 |
| Python 3.11 / UTF-8 重点回归 | 306 | 1 | 0 |
| 原生 CPU 恢复、比较与统计兼容 | 36 | 0 | 0 |

回执前缀为 `.tmp/evening_repetition_*_20261029`；这些结果不冒充修改命令选择提示后的最终快照测试。

## 最终快照验证

| 环境 | 通过 | 跳过 | 失败 |
| --- | ---: | ---: | ---: |
| Python 3.12 / UTF-8 全量 | 4992 | 184 | 0 |
| Python 3.11 / Windows 默认编码全量 | 4996 | 180 | 0 |
| Python 3.12 / Windows 默认编码重点回归 | 370 | 13 | 0 |
| Python 3.11 / UTF-8 重点回归 | 370 | 13 | 0 |
| 原生 CPU 恢复、比较与统计兼容 | 36 | 0 | 0 |

回执前缀为 `.tmp/evening_planning_*_20261029`。全部回执退出码为 0、测试前后生产源码哈希一致，且与交付快照一致。重点回归新增包含作者命令规划模块；跳过主要来自未配置的独立原生环境，另有专门的原生测试，不能说所有环境组合均已覆盖。

2026-10-30 恢复工作后完成只读交付核对：[交付审计](../.tmp/delivery_audit_evening_20261029.json)。24 个 PDF 任务全部关闭，无活动、孤儿或清理未确认状态；凭据扫描 2707 个文件、1004 个 ZIP 成员，命中 0。对比下午最终快照，仅 `src/author_comparison_semantics.py` 和 `src/author_execution_plan.py` 两个生产文件发生变化；第一轮晚间测试后仅调整了后者。`git diff --check` 通过。

分支仍为 `codex/p0-recovery-hardening-20261024`，HEAD 仍为 `dd33e461e7faa3887ca1184d95ff6cbe15304174`，未提交或推送。本轮完成了次数证据修复与正式命令选择指引，但没有新增严格独立复现成功。正式 GPR-GNN 实验需重新执行，不能合并失败或中断尝试中的部分训练冒充完整结果。

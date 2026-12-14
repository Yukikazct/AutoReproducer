# 2026-10-31 issue 本机修复交付

本轮修复了 #59 的损坏任务记录恢复问题，以及 #61 范围内 Pubmed 结果诊断崩溃。按用户本机验收标准关闭 #59；#61 的数值偏差自动纠正闭环尚未完成，保持开放。未检查 GitHub CI。用户随后授权 push，六个本地提交已推送至同名功能分支，远端 SHA 已核对一致。

## #59：损坏记录后可安全重新开始

原控制记录无法解析时，不再当成“没有后台任务”：界面显示清理未确认，原 owner 锁已释放时提供“重置并使用新环境”。新任务使用独立的 data/deps、训练解释器、运行时缓存和经验库，保留旧进度、损坏记录与旧依赖目录的阻断门禁。持锁、代际变化及旧运行时不兼容时拒绝切换。运行链接可在刷新和新浏览器中恢复。

额外修复了 Windows 首次并发创建目录时的 realpath 竞态，并确保后续 helper 进程也继承隔离目录，避免清理落回默认运行缓存。

[#59 已关闭为 COMPLETED](https://github.com/Yukikazct/AutoReproducer/issues/59#issuecomment-6541678718)，GitHub 实时复核关闭时间为 2026-10-31 17:26:40 +0800。关闭说明明确记录了修复仅保存在本机、尚未推送。

## #61：修复 Pubmed 诊断崩溃

AI 容差字典不再覆盖比较层的数值容差，修复 `TypeError: bad operand type for unary -: 'dict'`。新增 3 个在旧代码下失败的回归。

保存的真实 Pubmed PDF 运行材料经生产诊断接口离线重放，12/12 检查通过：诊断完成为 `evidence_limited`，两行参考值的接受判断仍为 `unknown`；原 `ai_partially_reproduced` 结论保留。272 个历史文件、25 个作者源码文件哈希不变，没有模型请求、调参或重训。

该修复解决诊断可靠性；正常退出后的数值偏差自动纠正并复跑仍未实现，[#61 保持开放](https://github.com/Yukikazct/AutoReproducer/issues/61)。

## 最终本机验证

- 合并回归：**349 passed、3 skipped、1 warning**，耗时 142.39 秒。三项跳过需要单独的原生 Torch/NumPy 测试缓存，未计为通过。
- 最终真实 PDF：从当天实际双 NUL 损坏记录，经生产 `create_isolated_restart` 创建新环境，从 SGC PDF 重新发现作者仓库并执行原作者代码。
- 原命令：`python citation.py --dataset cora --tuned --no-cuda`；自然完成 100 次优化器更新，测试准确率 **81.0%**，总耗时 171.45 秒，生成报告。
- 新任务活动 worker/run/execution 均为空，owner 为 finished，环境 released；训练解释器及依赖包已释放。
- 旧三份进度/控制证据文件哈希未变，旧依赖门禁仍阻断；旧任务进程清理继续保持未确认。
- 最终 15/15 验收检查通过，产品源码在运行中未变化。16 个变更代码/测试文件及 86 个新运行材料文件的测试凭据扫描均为零匹配。

SGC 本次为单次作者运行，普通 AI 判断为 `ai_reproduced`，论文比较为 `partial`；`paper_metrics_verified=false`，严格独立验证未请求。不能将此工程恢复验收视作整篇论文严格数值复现。

## 证据

- [最终作者运行报告](/D:/code/AutoReproducer/AutoReproducer/data/recovery/f3da783760c94e0d914f561fe0dc0ce2/reports/Simplifying_Graph_Convolutiona_20261031_172142.md)
- [最终 PDF 运行回执](/D:/code/AutoReproducer/AutoReproducer/.tmp/issue59_real_pdf_restart_20261031.json)
- [15 项验收检查](/D:/code/AutoReproducer/AutoReproducer/.tmp/issue59_final_acceptance_audit_20261031.json)
- [349 项通过的合并测试 XML](/D:/code/AutoReproducer/AutoReproducer/.tmp/issue59_issue61_local_regression_verified_20261031.xml)
- [Pubmed 离线诊断重放](/D:/code/AutoReproducer/AutoReproducer/.tmp/issue61_pubmed_diagnosis_fix_20261031.json)

## 交付状态

分支 `codex/p0-recovery-hardening-20261024`，本轮两个本地提交：

| 提交 | 内容 |
| --- | --- |
| `4740146d036458bce16ece4056f6f18c51f7204b` | 保留诊断数值容差，避免 AI 字典覆盖 |
| `ca200711f9baebb92dc01b5b934b798a2c3c3f7f` | 损坏任务的独立环境恢复及回归 |

六个提交（本轮两个及此前四个）已推送至远端 `codex/p0-recovery-hardening-20261024`，最新提交为 `ca200711f9baebb92dc01b5b934b798a2c3c3f7f`，本地与远端一致；尚未合入 main。报告、PDF、运行产物和原有未跟踪文件保留在本机。已有网页服务需重启加载修复；本轮未更改自动化或启动其他长期任务。

## 继续修复：作者命令的数据集请求核对（19:59 本机验证完成）

用户在前次交付后重新授权继续修复、本机真实 API 验证后自动上传。本次修复普通作者执行在冻结前未确定性核对 `experiment_request.dataset` 的缺口：现在根据固定入口的静态 argparse 声明、真实 argv 和默认值拒绝可证明的数据集冲突，并将错误交给已有规划重试。参数别名、等号形式、重复参数的最终值，以及入口直接调用的单层本地零参数解析函数均保留原始引用和源码哈希。

文档回退优先选择能观测到请求数据集的原命令；source fallback 筛除已知冲突。shell 循环仅在作者已枚举请求数据集、该变量直接且单独用于数据集参数时选择它，不改 seed、epochs 等设置。参数缩写、动态转换、REMAINDER、复杂位置参数、配置覆盖和不确定导入保持 `unverified`；方法身份和实际加载的数据集身份仍需另行证据。规划记录 `matched_cli_selection` 不代表运行时数据集来源已验证。

- 新增 **33 项**针对选择、回退、循环、多阶段及导入定位边界的回归；最终合并运行 **306 passed、15 skipped、1 warning**，78.77 秒。15 项原生运行测试需要独立的 Torch CPU/NumPy 缓存，未计为通过。
- 最新测试 API 参与真实 PDF 读取、仓库发现、命令规划、比较和评估；全程从 SGC PDF 入口运行，168.64 秒自然完成。这是旧论文的回归样本，不作为新论文独立验收。
- 冻结并执行原命令 `python citation.py --dataset pubmed --tuned --no-cuda`；100 次优化器更新，seed42，作者原调优权重衰减，测试准确率 **78.90%**。作者执行返回码 0，无需源码兼容修复。
- 普通 AI 评估为 `ai_reproduced`，比较为 `partial`，`paper_metrics_verified=false`；本次单次运行不能替代论文 10 次均值和严格独立验证。
- 最终 **22/22** 审计通过：产品冻结版本未变化，15 份原 Python 源码、24 份原数据文件哈希不变，报告/结果/冻结命令一致，所有活动作用域为空，owner finished，隔离依赖和训练解释器 released。
- 审查中发现模块子目录导入定位问题后，通过生产取消接口停止了前一次准备运行，确认其环境 released，修复后重新完整验收。原损坏任务记录未改，旧清理未确认门禁保留。
- 对两次新运行产物及本次提交范围等 **421 个文件**扫描本聊天测试凭据，匹配文件数为 **0**；staged diff 同样无匹配。

证据：

- [本次真实 PDF 报告](/D:/code/AutoReproducer/AutoReproducer/data/recovery/86dcc8b7afa14f9192bd41dc3bd29210/reports/Simplifying_Graph_Convolutiona_20261031_195903.md)
- [真实 PDF/API 运行回执](/D:/code/AutoReproducer/AutoReproducer/.tmp/issue61_dataset_real_pdf_20261031.json)
- [22 项最终审计](/D:/code/AutoReproducer/AutoReproducer/.tmp/issue61_dataset_final_audit_20261031.json)
- [306 项通过的合并测试 XML](/D:/code/AutoReproducer/AutoReproducer/.tmp/issue61_dataset_binding_final_20261031.xml)
- [审查中断运行的清理回执](/D:/code/AutoReproducer/AutoReproducer/.tmp/issue61_dataset_real_pdf_interrupted_review_20261031.json)

本次解决可证明的数据集误选，未实现普通数值偏差后的自动纠正/复跑闭环，#61 继续开放。五份已验证的代码/测试文件已提交为 `4848e3a1e3c66469e27ec0e88bd605532d49a96d` 并推送至 `codex/p0-recovery-hardening-20261024`；远端 SHA 一致，ahead/behind 为 0/0。提交不包含本报告、PDF 或运行产物；未处理 GitHub CI。

## 后续交付：#61 自动尝试机制完成

后续 20 份源码/测试修复已推送为 `31249f572ebdd8b77762d819423509c9395dd41b`，同名功能分支远端 SHA 已核对；#61 已附真实证据边界并关闭。最终测试 575 passed/10 skipped，12 个本轮任务全部 inactive/released。DGC final2 覆盖自动补参及一次完整 child，后续保存输出 API 再分析修复比较反馈；最终源码的 DGC/CCA 完整 PDF 验证分别保留 insufficient_evidence/部分复现，不记为严格通过，也不把无 child 的 final3 当作纠正分支覆盖。详情与完整失败历史见 [本轮最终交付记录](/D:/code/AutoReproducer/AutoReproducer/docs/issue61_outcome_recovery_20261031.md)。其他五项 issue 保持开放。

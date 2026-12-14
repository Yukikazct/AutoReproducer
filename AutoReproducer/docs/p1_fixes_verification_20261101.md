# P1 修复与验证记录（2026-11-01）

分支：`codex/p1-completion-20261101`。基线提交：`ad97c0bf085864d044baae06cd96e0f313d59f2c`。用户要求到此停止并收尾推送；仅提交已经验证的代码、测试和候选登记，不提交本地报告、PDF、运行产物或未完成候选。

**停止时状态：结果比较与原 AI 命令保留已有最终版本网页回归通过，但全部 P1 的新论文比较验收尚未完成，不能宣称所有 P1 已关闭。**

## 用户要求与实现

- 结果比较优先：允许来源可靠但方法名称、划分、次数、统计口径或可选上下文不完全一致的结果并排展示，明确标记 `reference_only`。
- 指标不同或单位未知时保留原值与来源，不伪造差值。可换算时保留差值，不把参考对照升级为严格复现通过。
- 汇总不再被已有 loss 遮蔽；保留未配对实测记录，并补充有源码依据的最终均值、标准差和次数。
- 网页、Markdown、ZIP 和历史恢复共用一致的比较内容。网页验收也允许有来源、没有适用差值的参考对照，继续拒绝篡改原值、错误换算与伪造引文。
- 保留 AI 自动规划：有效模型提案继续使用；未替换 discovery、AI planner 或 fallback 主流程。只修复合法空字符串参数的后续校验和作者导入路径兼容问题。

## P1 跟踪范围

| Issue | 已实现及验证 | 验收边界 |
| --- | --- | --- |
| #27 PDF → 作者命令 → 结果比较 | 实际 PDF 网页上传、AI 自动规划、作者执行、论文参考对照、下载与重连已在最终版本 LINKX 回归通过 | 新论文 DropGNN 作者训练完成，但自动比较未通过；新论文验收尚未完成 |
| #30 已有数据及加载器规划 | 数据准备、Windows 长路径、训练解释器调用回归通过；ChebNetII 已完成作者十次实验与独立复算 | ChebNetII 为已知论文回归；其严格验收属于较早冻结版本，不能冒充本次最终版本的新论文验收 |
| #41 健康检查、协议/数据证据及独立复算 | PDF、标题、固定预设、方法、CLI 入口接线回归；CPU 原生依赖运算、七项 CUDA 原生用例及支持实验的独立模型重载/复算通过 | 未将任意仓库、数据集或所有协议宣称为通用严格支持；普通作者完成、参考比较和严格核验仍分别记录 |

## AI 原命令保留的真实验证

最终 LINKX 网页运行重新调用 AI 规划，并保留以下原作者参数：

```json
["python", "main.py", "--dataset", "wisconsin", "--sub_dataset", "", "--method", "linkx", "--hidden_channels", "64", "--num_layers", "1", "--lr", "0.05", "--dropout", "0", "--display_step", "25", "--runs", "10", "--link_init_layers_A", "1", "--link_init_layers_X", "1", "--cpu"]
```

工作目录为 `.`。未添加 `--epochs`，作者默认 500 轮保留；实际完成十次、5000 次优化更新。新 AI 提案、接受计划、capture 配置和作者执行回执的 argv/cwd 一致；兼容重跑保持相同命令。98 个原作者文件及 Wisconsin 数据/划分哈希未变。

对应测试还通过真实 `Popen` 和 materialized observer 检查空参数、默认轮数和原生次数，并禁止有效 AI 提案被确定性 fallback 替换。

## 最终版本真实网页回归

LINKX：`data/recovery/684f2d79e4204f32a95b95196ce278c0/runs/repository_097522fe0f384beea18aece32f16d6e8`。

- 本次真实结果：准确率 **49.22 ± 6.57% / 10 次均值**。
- 论文参考：**75.49 ± 5.72%**；差值约 **−26.27 个百分点**，状态 `reference_only`。论文部分表头与协议字段仍为未知，不声明科学复现通过。
- 原有 loss 保留；没有用先前运行的 52.94 ± 8.42% 替换本次随机结果。
- 真实网页脚本退出码 0；作者执行、比较表、Markdown/ZIP 下载、刷新恢复均通过。38/38 一致性审计与 18/18 清理检查通过，所属活动运行、worker 和 execution 归零。
- 产品冻结摘要：`ca75155098cd2fbd77129dd3931392ccf4be7afdeb5d54cc991bd4918f031bde`。212 个生产文件在运行前后不变，registry 在该次终态匹配。
- 审计：`.tmp/p1_linkx_final_web_edge_20261101_monitor_audit.json`。
- 网页验收：`data/recovery/684f2d79e4204f32a95b95196ce278c0/runtime/p1_linkx_final_web_edge_20261101_acceptance.json`。

GBK-GNN：真实 PDF 自动发现仓库并生成原作者命令，但旧 PyG 私有模块缺失，两次物理执行均在训练前失败。自动重装未有进展后正常停止；34/34 失败一致性审计、18/18 清理检查通过，原失败记录保留，已退为 regression。CPU 原生运算通过，不据此声明 CUDA 运算通过。专用 8512 服务已关闭。

DropGNN：在相同最终生产版本上传此前未执行的新 PDF，AI 自然选择 README 原命令 `python gin-synthetic.py --augmentation dropout --use_aux_loss --dataset lcc`，工作目录 `.`，使用 CPU，未添加种子或轮数参数。原生十个种子、每个 1000 轮实际完成，共 **10000 次优化更新，耗时 145 秒**；9 个作者文件与固定源码相同。清理 18 项检查通过。

其原始 stdout 最终打印测试均值 **0.9100000262260437**、标准差 **0.1147192046046257**，但生产识别器未提取这个裸 `Test Mean/Std` 汇总，只保留最后一个种子的 `Train Acc=1.0 / Test Acc=1.0`。AI 两轮比较还被数据集在行、方法在列的多层表头识别拦截，`author_claim_comparison.status=unavailable`。**这不是自动比较或严格复现通过**；该篇已退为 regression，失败证据保留。

对应独立审计：`.tmp/p1_dropgnn_static_20261101/runtime_audit_receipt.json` 与 `.tmp/p1_dropgnn_runtime_source_audit_20261101/receipt.json`。

上述两项后续修复仅存在 `.tmp` 隔离候选，用户停止时没有同步生产。其中转置表候选尚有四项测试失败；split 汇总候选虽有局部通过，仍有接线和去重未完成。两者均不纳入推送，且没有因此再次训练。

## 测试结果

- 完整回归：**7020 passed / 90 skipped / 0 failed**，283 个测试文件；执行期间生产源码未变。回执：`.tmp/p1_final_full_boundary_20261101.json`，XML：`.tmp/p1_final_full_boundary_20261101.xml`。
- 后续只修改网页验收脚本和相应测试，原 `src` 不变；相关当前代回归：**313 passed / 0 skipped**，含真实 observer 的 AI 命令保留验证。回执：`.tmp/p1_comparison_acceptance_fix_20261101.json`。
- 90 个完整回归 skip 中，64 项通过隔离 CPU / 绘图环境另行覆盖；剩余 26 项保留未覆盖状态，包含平台、DGL、notebook 与两个 graph CUDA 环境案例。各组不累加成新的全量通过数。
- 最新全量中七个实际 CUDA 案例均通过；没有把 CPU 包导入或版本输出称为 CUDA 运算。
- 当前代 skip 审计：`.tmp/p1_final_skip_boundary_audit_20261101.json`。

## 最后收尾

- [x] DropGNN 真实终态、失败原因、源码与清理审计完成，未声明比较通过。
- [x] 专用 8513 服务已关闭，四个所属进程和监听均归零；回执 `.tmp/p1_final_service_shutdown_20261101.json`。8511、8512 也已完成所属服务收尾。
- [x] 最终凭证扫描：2069 个文件、26 个 ZIP 成员，0 处凭证命中；另外逐一检查 47 个暂存 Git blob，0 命中，且与已验证工作区内容一致。
- [x] `git diff --cached --check` 通过；47 个代码、测试和 registry 文件已提交并推送。
- [x] 提交 `1f30bee7677418dda5811f90d70ceac86a5836ac` 已推送至 `origin/codex/p1-completion-20261101`，通过 `git ls-remote` 核对远端 SHA 一致；没有推送 main。

发布回执：`.tmp/p1_publish_receipt_20261101.json`。原有未跟踪文档、PDF、运行产物及本地收尾报告保留，未混入这次提交。

不在本记录中保存 API key；失败记录、历史结果与本次新运行各自保留。

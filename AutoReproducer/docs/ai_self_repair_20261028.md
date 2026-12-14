# AI 自修复增强与 PDF 实测（2026-10-28）

本轮增强真实 PDF → 作者仓库 → 原命令执行链路：模型输出无效时能接收校验反馈继续纠错，源码补丁失败后能查看上轮差异和实际错误，并新增有明确等价依据的标准库导入兼容修复。依赖修复与源码修复都必须在进程清理确认后继续。

## 已实现的行为

| 场景 | 当前处理 |
| --- | --- |
| 失败分析返回坏 JSON、非法字段或无效补读请求 | 将脱敏、限长的校验错误反馈给 AI；补读和纠错共用原有最多 3 次调用预算 |
| 源码补丁执行后继续报错 | 第二轮收到初始错误、最新错误、上轮补丁 diff 和校验结果；失败候选先回滚，再基于原始源码提完整补丁 |
| AI 重复提交已经执行失败的相同补丁 | 保留重复提案记录，停止重复运行 |
| `from collections import Mapping` 等旧导入报错 | 根据最终 ImportError、标准库来源路径、冻结源码哈希和实际报错行定位文件；允许迁移到 `collections.abc` |
| 取消、超时、进程仍存活或清理未确认 | 停止修复；不报告成功。清理未确认时保留依赖、隔离副本和日志，并发布持久化阻塞记录 |

标准库迁移仅覆盖明确列出的同一 ABC 对象，保持导入名称和别名。仓库本地同名模块、任意第三方导入替换、额外代码、训练参数及评测逻辑修改都不能通过该校验。

源码修复继续限制为整个会话最多 3 个文件、最多 2 轮。原始作者源码、完整 argv、数据与实验设置保持冻结；补丁及执行证据另行保存。合法的无法修复结论、无证据依赖修改、鉴权错误或网络错误不会因格式纠错而反复请求。

## 真实 PDF 复现

通过网页同一生产入口 `run_pipeline_background` 启动，未设置 `experiment_profile`、预填作者命令或伪造模型响应。

- 论文：Simplifying Graph Convolutional Networks，SGC / Cora。
- PDF：`examples/papers/pdf/sgc_1902.07153_holdout_01.pdf`。
- PDF SHA-256：`1151ecd729ecbc9fe51e09d0a5ece2ae2f326bb03cd64f6a2158ec43c083af2e`。
- 作者仓库：<https://github.com/Tiiiger/SGC>。
- 固定版本：`2c7a2727e82e462d8ef9d6e57f0b08888e16488f`。
- 模型：DeepSeek `deepseek-chat`，真实 API 调用。
- AI 规划的命令：`python citation.py --dataset cora --tuned --no-cuda`。

首次实测完成 100 次优化器更新，验证准确率 79.40%、测试准确率 81.00%；状态为 `COMPLETED / author_code_completed`，环境释放为 `released`、无错误、无剩余实验依赖。该次源码修复状态为 `not_needed`，没有为了展示修复而修改论文仓库。

首次完整报告：[report.md](../data/runs/repository_322428f962b9470ebafa25dd66b9895f/report.md)。

最终代码随后从同一 PDF 入口完整复跑一次，再次达到 `COMPLETED / author_code_completed`；验证准确率 79.40%、测试准确率 81.00%，源码修复状态仍为 `not_needed`，环境为 `released`、无错误。最终这次共记录 7 次模型调用，依赖安装在第 1 轮成功。

最终报告：[report.md](../data/runs/repository_61b3eafae06344a28acb4b6fe9d5c029/report.md)；[结构化结果](../data/runs/repository_61b3eafae06344a28acb4b6fe9d5c029/result.json)。

这是一次作者程序训练完成及输出对比的证据。未独立重载模型和复算指标，`paper_metrics_verified=false`、`is_reproduced=null`；不能据此宣称整篇论文严格复现或给出总体复现成功率提升比例。

## 真实 AI 故障修复验证

另设人工构造的标准库兼容故障，使用真实模型和真实子进程，未模拟模型补丁：

```python
from collections import Mapping as Map
print(isinstance({}, Map))
```

原命令实际出现 `ImportError`。模型调用 1 次后，将导入迁移到 `collections.abc`，补丁通过源码与协议校验；原命令重跑退出成功，输出 `True`。原文件哈希与原命令均保持不变。

证据：[真实 API 修复回执](../.tmp/pdf_ai_repair_20261028/compatibility_1793160169019873200/receipt.json)。这项人工故障测试验证修复链路，不能作为另一篇论文的复现结果。

## 回归与交付状态

定向组合回归首轮为 644 项通过、6 项跳过，另 1 项测试在 Windows 使用 GBK 解码子进程的 UTF-8 中文输出而失败。将该处输出捕获明确为 UTF-8 后，整份取消测试文件 35 项全部通过；另有 4 项进程清理/环境保留集成测试通过。按测试标识用重跑结果覆盖首轮，合计 **649 项通过、6 项跳过、0 项失败**。

6 项跳过均要求另设专用原生 CPU 依赖测试缓存。真实 SGC PDF 运行另行完成了原生依赖安装、预检和训练，不能用它冒充这些人工集成用例已执行。

原始组合回归、取消测试重跑与清理集成测试的 JUnit 记录分别位于 `.tmp/ai_repair_final_20261028.xml`、`.tmp/task_cancellation_utf8_20261028.xml`、`.tmp/unconfirmed_environment_20261028.xml`。`git diff --check` 已通过。

代码保留在当前工作分支，已有未提交修改已保留；没有提交或推送。

最终验收汇总：[acceptance.json](../.tmp/pdf_ai_repair_20261028/acceptance.json)。汇总保存回归去重结果、PDF 运行目录、指标、清理状态、相关源码哈希及密钥扫描结果；本次扫描未发现提供的密钥出现在代码和运行产物中。

## 当前能力边界

修复需要真实错误和可验证的允许范围。未知算法错误、缺失数据、未冻结的动态下载以及普通指标偏差不会变成任意源码修改。现有 NumPy、路径及 PyG 内存兼容配置和后续源码修复副本的完整组合继承，仍需要单独验证；本轮没有宣称覆盖所有组合故障。

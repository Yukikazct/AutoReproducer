# 从 PDF 开始的运行 Demo：SGC / Cora

录制论文选 **Simplifying Graph Convolutional Networks（ICML 2019）**。本项使用通用 PDF 流程，由 AI 读取论文并规划作者命令，没有使用官方预设。

## 网页操作

1. 刷新 AutoReproducer 网页，在“运行环境”中关闭“Mock 演示模式（无需 API）”。
2. 配置 DeepSeek：API 地址 `https://api.deepseek.com`，模型 `deepseek-chat`，在密码输入框填写密钥。
3. “输入方式”选 **上传PDF**，上传 [SGC PDF](../examples/papers/pdf/sgc_1902.07153_holdout_01.pdf)。
4. “语料对照”保持“无”，直接点击“开始复现”。无需手填仓库地址、训练命令或实验预设。
5. 展示论文读取、仓库发现、命令规划、依赖安装、作者训练、指标对比和报告。

PDF 的本机位置：`D:\code\AutoReproducer\AutoReproducer\examples\papers\pdf\sgc_1902.07153_holdout_01.pdf`。

## 已完成的真实试跑

2026-10-27，通过与网页相同的 `run_pipeline_background` 生产入口完成。密钥从隐藏输入临时传入，没有写入配置、日志或报告；对本次 39 个相关文本产物扫描未发现密钥模式。

| 项目 | 实测结果 |
| --- | --- |
| 输入 | 实际 SGC PDF，SHA-256 `1151ecd729ecbc9fe51e09d0a5ece2ae2f326bb03cd64f6a21558ec43c083af2e` |
| AI | DeepSeek `deepseek-chat`，真实调用 5 次 |
| 运行路径 | `experiment_profile=null`，通用作者仓库规划 |
| 作者仓库 | `https://github.com/Tiiiger/SGC` |
| 固定源码 | `2c7a2727e82e462d8ef9d6e57f0b08888e16488f` |
| 真实数据 | 作者仓库所含 Cora 文件，输入文件哈希保留 |
| 运行环境 | CPU，隔离安装，第一轮安装成功 |
| 训练更新 | 100 次，原作者程序自然返回 |
| 验证集准确率 | 79.40% |
| 测试集准确率 | **81.00%** |
| 最终状态 | `COMPLETED` / `author_code_completed` |
| 环境释放 | `released`，无错误、无剩余实验环境 |

AI 结合作者 README、入口脚本、参数解析器和调优配置得出的原始命令：

```text
python citation.py --dataset cora --tuned --no-cuda
```

原始源码、训练轮数和调优文件保持不变，未进行源码修复；实际观测到 100 次优化器更新。

这次含冷安装和清理的完整流程约 **6 分钟**，依赖命令约 265 秒。训练本身很短，日志中作者测得训练约 0.10 秒，包含解释器启动和采集的执行阶段约 15 秒。网络会影响下一次安装速度，录制时可以将依赖等待阶段注明并加速播放。

## 查看本次结果

- [本次报告](../data/runs/repository_04a40354b53f4ded8635a2bb6aae752e/report.md)
- [结构化结果](../data/runs/repository_04a40354b53f4ded8635a2bb6aae752e/result.json)
- [冻结命令与参数依据](../data/runs/repository_04a40354b53f4ded8635a2bb6aae752e/experiment_spec.json)
- [网页查看本次运行](http://localhost:8501/?run=progress_1793092394112.jsonl)

本次日志、报告和运行输入继续保留；实验依赖会在收尾时自动清理，下一次正式录制仍会重新安装。

## 录制表述

可表述为：“从 PDF 自动读取论文、定位作者仓库，AI 分析 README、源码和配置后规划命令，完成 SGC 在 Cora 上的作者训练，输出测试准确率 81.00% 并生成报告。”

当前报告明确记录为作者代码运行完成。本次只运行一个 seed，论文表格是 10 次运行的均值，且没有独立指标复算，因此 `paper_metrics_verified=false`、指标对比为 `partial`。不要将它表述为整篇论文全部基准或严格数值复现已经通过。

## 本轮修复

- README 不需要写成逐步教程。规划现在同时提供 README 原文、训练入口、实际参数解析器、默认值、配置和数据路径，供 AI 推导运行步骤。
- 缺少模型或规划无效时，只有存在唯一且证据完整的作者命令才使用静态推导。必填值不明、入口歧义和不支持的运行时会明确保留问题。
- 补全参数时保留原始命令前缀、工作目录、已有参数和设备，避免切换到其他实验。
- PyTorch 补充源限定到对应软件包，普通依赖保留当前镜像路由；支持 HTTP Range 的镜像先读取 wheel 元数据，减少解析时完整下载被排除的大包。原始依赖版本约束不变。

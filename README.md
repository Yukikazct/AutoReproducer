# AutoReproducer

**AutoReproducer 是面向机器学习论文的自动复现系统。** 用户上传论文 PDF，系统查找作者公开的代码，在本地运行选定实验，将实测指标与论文表格逐项比较，并生成可供复核的实验报告。

项目的研究目标是减少复现实验中的手工操作，并让研究者能够从报告中的每项结果追溯到论文原文、代码版本和运行日志。

## 复现方法

系统采用多智能体协作架构。负责论文阅读、代码检索、实验规划和故障分析的智能体默认调用同一个大语言模型 **DeepSeek Flash**（`deepseek-flash`）。论文中的实验模型由作者代码在本地训练和评估。

| 阶段 | 处理方法 | 保存的记录 |
| --- | --- | --- |
| 论文解析 | 提取正文和表格，识别方法、数据集、评价指标与代码链接 | 论文页码、原文及 Markdown |
| 实验规划 | 固定作者仓库版本，结合使用说明、源码和参数定义确定运行命令 | 代码版本、依赖清单、命令及参数 |
| 本地执行 | 在独立 Python 环境中运行作者代码，遇到兼容性错误时在副本中修复并重试 | 运行日志、修复补丁、实测指标 |
| 结果比较 | 大语言模型定位论文中的对应数值，程序核对引文、换算单位并计算差值 | 指标对照表、实验设置差异、复现结论 |

**复现判定**　作者代码正常结束后，系统逐项比较实验指标。实测结果优于论文参考值或相对误差不超过 **5%**，该项即达标。系统完成至少一项有效比较且各项均达标时，判定所选实验复现成功。

## 实验结果

2026 年 12 月，项目组在 Cora 引文网络上复现了三项节点分类实验。下表列出测试准确率，差值为实测值减去论文参考值。

| 实验方法 | 论文参考值 | 实测值 | 差值（百分点） | 实验记录 |
| --- | ---: | ---: | ---: | --- |
| [SGC](https://arxiv.org/abs/1902.07153) | 表 2 · 81.0%（10 次均值） | 81.00%（单次） | 0.00 | [2026-12-15](AutoReproducer/docs/evidence/sgc_cora_20261215.json) |
| [GCN + ValidUtil](https://arxiv.org/abs/2205.14403) | 表 2 · 85.8% | 85.61%（10 次均值） | −0.19 | [2026-12-12](AutoReproducer/docs/evidence/igb_validutil_cora_browser_round6_20261212.json) |
| [ChebNetII](https://arxiv.org/abs/2202.03580) | 表 6 · 82.42% | 82.44%（10 次均值） | +0.02 | [2026-12-02](AutoReproducer/docs/evidence/issue30_browser_regression_20261202.json) |

以 **GCN + ValidUtil** 为例，系统在独立进程中重新加载 10 个训练好的模型，每个模型评估 1,000 个测试节点。共 10,000 次预测，其中 8,561 次正确，平均准确率为 **85.61%**。

SGC 和 ChebNetII 实验均使用 `deepseek-flash` 规划运行命令。SGC 实验先在 GPU 上执行 8 次参数更新以测量资源消耗，随后独立运行作者的完整训练程序，共更新 100 次。

## 快速开始

### 启动工作台

源码版使用 Windows、Git 和 64 位 Python 3.12。在仓库根目录打开 PowerShell，首次运行时执行以下命令。使用 Python 3.11 时将 `-3.12` 改为 `-3.11`。

```powershell
Set-Location .\AutoReproducer -ErrorAction Stop
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app.py --server.port 8501
```

打开 <http://localhost:8501>。以后在包含 `app.py` 的目录执行最后一行即可启动。使用 [Windows 安装版](packaging/windows/README.md) 时，从开始菜单打开 AutoReproducer。

### 运行一次实验

1. 展开侧栏 **LLM API 配置**，填写 [DeepSeek API Key](https://platform.deepseek.com/)，点击 **测试 AI 连接**。默认地址为 `https://api.deepseek.com`，默认模型为 `deepseek-flash`。
2. 上传 [SGC 示例论文](AutoReproducer/examples/papers/pdf/sgc_1902.07153_holdout_01.pdf)，将 **语料对照** 保持为“无”。可在 **实验方法 / 模型** 中填写 `SGC`，在 **实验数据集** 中填写 `Cora`，留空则由系统选择实验。
3. 点击 **开始复现**。在 **流水线状态** 查看执行进度，在 **复现报告** 查看指标对照表，下载 Markdown 报告或 ZIP 证据包。

**资源评估与参数探索**　选择“仅评估资源”可在训练前估算资源需求。开启短程探针可测量耗时和内存峰值。对于支持的分类实验，系统可在时间和显存预算内比较候选学习率，并用两个随机种子验证改进。

**可复现性评分**　报告按环境匹配度（30%）、指标偏差（40%）和代码完整性（30%）评分。三项权重可自定义。证据不完整时，报告给出得分区间和证据覆盖率。

仅演示流程时，在 **运行环境** 中开启 **Mock 演示模式**，上传 PDF 后即可使用模拟响应运行，无需 API Key。

<details>
<summary>模型配置与运行环境</summary>

系统通过 OpenAI 兼容的 Chat Completions 接口调用模型。侧栏“当前生效”显示实际请求的模型名和服务地址。网页依次采用非空界面输入、环境变量、本地配置文件和内置默认值。

源码版可在 `AutoReproducer/.streamlit/secrets.toml` 保存以下配置。安装版的配置文件位于 `%LOCALAPPDATA%\AutoReproducer\.streamlit\secrets.toml`。

```toml
LLM_BASE_URL = "https://api.deepseek.com"
LLM_MODEL = "deepseek-flash"
LLM_API_KEY = "替换为你的 API Key"
```

普通请求默认超时 120 秒，单次输出上限为 8,192 个 token，可分别通过环境变量 `LLM_TIMEOUT` 和 `LLM_MAX_TOKENS` 调整。连接测试会发出一次真实请求。

真实运行会向配置的模型服务发送论文文本、相关源码和日志片段。作者代码在本机进程中执行，Python 依赖按实验隔离。请使用可共享的论文和可信代码。

</details>

<details>
<summary>通过 Python 运行示例论文</summary>

在包含 `app.py` 的目录中运行。示例读取本地模型配置，启用智能排障和兼容性修复。

```python
from frontend.llm_config import resolve_llm_config
from src.llm.llm_client import LLMClient
from src.local_llm_settings import load_local_llm_settings
from src.orchestrator import Orchestrator

load_local_llm_settings()
llm = LLMClient(**resolve_llm_config())
runner = Orchestrator(llm_client=llm, mock_mode=False)
result = runner.run({
    "pdf_path": "examples/papers/pdf/sgc_1902.07153_holdout_01.pdf",
    "author_execution_only": True,
    "intelligent_recovery": True,
    "source_repair": True,
    "source_repair_auto": True,
})
print(result["state"], result["data"].get("reproduction_conclusion"))
```

</details>

<details>
<summary>实验文件、离线导出与测试</summary>

源码版默认将实验记录保存在 `AutoReproducer/data/runs/repository_*/`。其中 `execution_plan.json` 保存执行计划，`author_claim_comparison.json` 保存指标对照，`result.json` 和 `report.md` 保存结构化结果与报告。任务结束后自动释放实验依赖。

在包含 `app.py` 的目录运行以下命令。离线导出使用已有结果，将示例路径换成实际运行目录，并指定一个尚未创建的输出目录。

```powershell
.\.venv\Scripts\python.exe scripts/export_reproduction_report.py --result "data/runs/运行目录/result.json" --output-dir "data/reports/实验报告"
```

运行回归测试。

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-test.txt
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe -m pytest tests/ -q -ra
```

</details>

## 项目资料

[多智能体协作与论文解析](AutoReproducer/docs/agent_collaboration_and_markdown.md) · [代码兼容性修复](AutoReproducer/docs/repository_repairs.md) · [依赖管理](AutoReproducer/docs/dependency_management.md) · [文件管理](AutoReproducer/docs/file_management.md) · [实验记录](AutoReproducer/docs/priority_issues_20261202.md) · [MIT 许可证](LICENSE)

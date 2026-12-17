# AutoReproducer

**上传机器学习论文 PDF，在本机运行作者代码，把实测结果与论文表格逐项对照。** AutoReproducer 用多个智能体阅读论文、查找代码、规划命令和分析报错。你可以在浏览器里查看执行进度，下载实验报告，并沿着论文页码、代码版本和运行日志复核结果。

**默认模型为 [DeepSeek-V4.1-Flash-1214](https://api-docs.deepseek.com/zh-cn/news/news261214/)**。论文阅读、仓库检索、命令规划、故障分析和指标比对共用同一套模型配置。官方 API 仍使用 `deepseek-flash`，已有配置可以沿用。论文中的 SGC、ChebNetII 等实验模型由作者代码在本地训练和评估。

[快速开始](#快速开始)　[模型配置](#模型配置)　[运行选项](#运行选项)　[实验结果](#实验结果)　[报告与归档](#报告与归档)　[开发与测试](#开发与测试)

## 快速开始

### 启动工作台

**Windows 安装版**　运行 `AutoReproducerSetup.exe` 后，从开始菜单打开 **AutoReproducer**。安装包自带 Python 3.12、pip 和 MinGit。启动器会从 8501 开始选择空闲端口，用默认浏览器打开本机工作台。[安装、构建与卸载说明](packaging/windows/README.md)

**源码版**　推荐使用 Windows、Git 和 64 位 CPython 3.12，也支持 3.11。获取[对应版本的源码](https://github.com/Yukikazct/AutoReproducer/tree/bc1a1911e6857281f18c023a1cb23db4308e8bf9)后，在仓库根目录打开 PowerShell。首次运行以下命令，使用 Python 3.11 时将 `-3.12` 换成 `-3.11`。

```powershell
Set-Location .\AutoReproducer -ErrorAction Stop
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app.py --server.port 8501
```

打开 <http://localhost:8501>。以后在含有 `app.py` 的应用目录中运行最后一行即可。下文的命令都在该目录执行。

> **先体验流程**　展开侧栏 **运行环境**，开启 **Mock 演示模式（无需 API）**，上传示例 PDF 并点击 **开始复现**。演示使用模拟响应，不调用模型服务，也不执行论文训练。

### 运行一次真实实验

> **运行前请确认**　真实模式会把论文文本、相关源码和日志片段发送给配置的模型服务。作者代码在本机进程中执行，独立 Python 依赖环境不提供容器级隔离。请只上传允许共享的材料，并使用可信仓库。首次运行通常需要联网下载代码、数据和训练依赖。

1. 关闭 Mock，展开 **LLM API 配置**。填写 [DeepSeek API Key](https://platform.deepseek.com/)，确认“当前生效”显示 `deepseek-flash` 和 `https://api.deepseek.com`，点击 **测试 AI 连接**。
2. 下载下表中的示例 PDF，或从本地 `examples/papers/pdf/` 选择文件上传。只运行上传的论文时，保持 **语料对照** 为 **无**。
3. 按表填写实验方法、数据集和表号。三个字段均可留空，系统会根据论文和作者代码选择实验。表号用于限定论文中的对照表格。
4. 点击 **开始复现**，在 **流水线状态** 查看进度。完成后打开 **复现报告**，核对参考值、实测值和差异，下载 Markdown 报告或 ZIP 证据包。

| 示例论文 | 实验方法 / 模型 | 实验数据集 | 论文表号 |
| --- | --- | --- | --- |
| [Simplifying Graph Convolutional Networks](AutoReproducer/examples/papers/pdf/sgc_1902.07153_holdout_01.pdf) | `SGC` | `Cora` | `2` |
| [ChebNetII](AutoReproducer/examples/papers/pdf/chebnetii_independent_20261011_function.pdf) | `ChebNetII` | `Cora` | `6` |

以 SGC 为例，作者程序同时打印 `Validation Accuracy: 0.7940` 和 `Test Accuracy: 0.8100`。论文表 2 比较测试集准确率，因此报告采用后者，换算为 **81.00%**。这组数字来自[已归档的运行记录](AutoReproducer/docs/evidence/sgc_cora_20261215.json)，你可以用它检查表格和日志的对应关系。

## 模型配置

| 配置项 | DeepSeek 官方服务 | 作用 |
| --- | --- | --- |
| API 地址 / `LLM_BASE_URL` | `https://api.deepseek.com` | 使用 OpenAI 兼容的 Chat Completions 接口 |
| 模型名称 / `LLM_MODEL` | `deepseek-flash` | 官方在 2026 年 12 月 14 日将此名称指向 DeepSeek-V4.1-Flash-1214 |
| API Key / `LLM_API_KEY` | 自行申请 | 可在侧栏输入或保存在本机配置中 |

侧栏的“当前生效”显示实际请求的模型名和服务地址。客户端将模型名原样传给服务端。根据 [DeepSeek 更新日志](https://api-docs.deepseek.com/zh-cn/updates)，`deepseek-flash` 会跟随官方更新。版本号 `1214` 不需要填入模型名称。使用第三方网关时，请按网关提供的模型 ID 配置。

**配置优先级**　非空的侧栏输入优先，其次是环境变量、本地配置文件、工作台内置默认值。若升级后仍显示旧模型，请检查侧栏、`LLM_MODEL` 环境变量和本地配置，修改后重启工作台。

- 源码版使用应用目录下的 `.streamlit/secrets.toml`。
- Windows 安装版默认使用 `%LOCALAPPDATA%\AutoReproducer\.streamlit\secrets.toml`。

```toml
LLM_BASE_URL = "https://api.deepseek.com"
LLM_MODEL = "deepseek-flash"
LLM_API_KEY = "替换为你的 API Key"
```

不要提交包含密钥的文件。**测试 AI 连接**会发出一次真实请求，超时为 20 秒。普通请求默认超时 120 秒，单次输出上限为 8,192 个 token，可通过环境变量 `LLM_TIMEOUT` 和 `LLM_MAX_TOKENS` 调整。[工作台配置解析](AutoReproducer/frontend/llm_config.py)　[请求客户端](AutoReproducer/src/llm/llm_client.py)

## 运行选项

### 论文与作者仓库

如果 PDF 中包含代码链接，可展开 **PDF 仓库链接提取依据**，查看对应的原文和页码。系统优先使用论文中的代码公开声明，固定仓库版本后，结合 README、源码和参数定义规划命令。如果系统未能自动确认仓库，请保留已上传的 PDF，填写 **补充 GitHub 仓库** 后重试。报告会注明该地址由用户提供。

普通 PDF 训练默认开启 **智能调查与排障** 和 **AI 自动修复**。系统根据真实报错检查依赖、数据来源和代码兼容性。源码调整在副本中进行，随后重跑原命令，并保留修复记录。可在 **限定修复文件** 中每行填写一个仓库相对路径。留空时，系统根据报错自动定位最多 3 个 Python 文件。

### 资源评估与参数探索

在侧栏上传 PDF 后，展开 **资源评估与参数探索**。以下选项适用于真实论文任务。

| 目标 | 选择 | 实际执行范围 |
| --- | --- | --- |
| 复现论文实验 | 使用默认设置 | 准备数据和依赖，执行作者命令，比较论文指标 |
| 训练前估算资源 | 仅评估资源 | 根据源码、命令和本机设备估算，不准备训练数据或安装实验依赖 |
| 测量短程开销 | 仅评估资源 + 运行短程资源探针 | 准备数据和依赖，在独立目录短跑受支持的训练命令，测量耗时与内存峰值 |
| 测量后完整训练 | 只勾选运行短程资源探针 | 先测量，再独立启动完整作者实验 |
| 比较候选学习率 | 按预算验证作者参数候选 | 对支持的分类实验先运行原始基线，再按验证集表现选择学习率，用两个种子核对留出集结果 |

网页默认探索预算为 **900 秒**，最多 **2 个候选**。预算覆盖对照、候选和留出确认，原始作者实验与探针另行计时。显存上限仅用于探针和探索，填 `0` 表示按本机可用显存评估。

<details>
<summary>不同源码版本的界面差异</summary>

以上操作对应[本版源码](https://github.com/Yukikazct/AutoReproducer/tree/bc1a1911e6857281f18c023a1cb23db4308e8bf9)。如果你使用的是 [12 月 15 日的 main 版本](https://github.com/Yukikazct/AutoReproducer/tree/79c6fba311a903bc12dea3e1a16970ce9b0f6db6)，请在侧栏显式填写 `deepseek-flash`。该版本可填写方法与数据集，报告页提供指标对比、实验设置差异、预算调优、评分和资源评估五个面板。表号输入、短程探针和预算选项以所用版本的侧栏为准。

</details>

## 实验结果

### Cora 节点分类

下表按各论文的实验设置分别对照测试准确率。差值为实测值减去论文参考值，单位为百分点。

| 实验方法 | 论文参考值 | 实测值 | 差值（百分点） | 实验记录 |
| --- | ---: | ---: | ---: | --- |
| [SGC](https://arxiv.org/abs/1902.07153) | 表 2，81.0%（10 次均值） | 81.00%（单次） | 0.00 | [2026-12-15](AutoReproducer/docs/evidence/sgc_cora_20261215.json) |
| [GCN + ValidUtil](https://arxiv.org/abs/2205.14403) | 表 2，85.8% | 85.61%（10 次均值） | −0.19 | [2026-12-12](AutoReproducer/docs/evidence/igb_validutil_cora_browser_round6_20261212.json) |
| [ChebNetII](https://arxiv.org/abs/2202.03580) | 表 6，82.42% | 82.44%（10 次均值） | +0.02 | [2026-12-02](AutoReproducer/docs/evidence/issue30_browser_regression_20261202.json) |

- **SGC** 在 GPU 上先测量 8 次参数更新的开销，再从头运行作者训练程序，完成 100 次更新。该次日志记录的 API 模型名为 `deepseek-flash`。
- **GCN + ValidUtil** 的独立评估进程重新加载 10 个模型，各自评估同一组 1,000 个测试节点。10,000 次预测中有 8,561 次正确。
- **ChebNetII** 按原命令完成 10 次训练，共 5,316 次参数更新。重新加载模型后的预测类别与训练时保存的记录一致。

以上结果来自各日期的项目版本。SGC 采用作者输出对照，另外两项包含独立核验。模型服务的版本按实验当时的记录理解。

### 其他验证

| 任务 | 实测结果 |
| --- | --- |
| [PyGCN 学习率对照](AutoReproducer/docs/evidence/ordinary_author_study_20261204.json) | 在 360 秒预算内用时 191.69 秒。学习率从 0.01 调至 0.02，两个种子下留出准确率分别从 81.7% 提高到 83.5%、从 83.1% 提高到 84.2%。 |
| [AKGNN 资源评估](AutoReproducer/docs/evidence/akgnn_browser_resource_20261204.json) | RTX 4060 Laptop GPU 上执行 8 次更新，探针耗时 10.78 秒，PyTorch 保留显存峰值 118 MiB。 |
| [DLinear 时间序列预测](AutoReproducer/docs/dlinear_reproduction_result.md) | 在 ETTh1 上用 336 步预测 96 步，依据 2,785 个测试窗口独立复算，MSE 为 0.38414，MAE 为 0.40471。 |

## 报告与归档

**复现结论**　作者代码正常结束后，系统按指标方向判断。实测结果优于论文参考值，或相对误差不超过 **5%**，该项即达标。至少有一项可判定且所有参与判定的指标均达标时，所选实验判为复现成功。若没有可判定的指标，报告会区分“代码运行完成”和“复现成功”。比较时请同时查看数据划分、重复次数和统计方式。

**可复现性评分**　默认权重为环境匹配 **30%**、指标偏差 **40%**、代码完整性 **30%**。自定义权重须合计 100%。评分独立于复现结论，阅读得分区间时可同时查看证据覆盖率。

源码版的作者实验通常保存在 `AutoReproducer/data/runs/repository_*/`。安装版默认数据目录为 `%LOCALAPPDATA%\AutoReproducer\data`。可从 **历史记录** 重新打开任务，从 **审计日志** 追踪执行过程。

| 文件 | 用途 |
| --- | --- |
| `execution_plan.json` | 查看工作目录、命令和参数 |
| `resource_assessment.json` | 查看本次资源评估及探针测量结果 |
| `optimization.json` | 查看启用参数探索后的候选比较与留出验证 |
| `author_claim_comparison.json` | 核对论文引用、实测值、单位和差值 |
| `result.json` 与 `report.md` | 读取结构化结果与实验报告 |
| `environment_cleanup.json` | 确认任务依赖的释放情况 |

任务结束后系统自动释放托管的实验依赖，保留报告、日志、源码和数据。要中断任务，请点击 **停止任务**，等待清理完成后再重置。

### 离线导出

用已保存的结果重新生成 `report.md`、`result.json` 和 `report.zip`，无需调用模型或重新训练。将输入路径替换为实际的结果文件，输出目录必须是新目录。

```powershell
.\.venv\Scripts\python.exe scripts/export_reproduction_report.py --result "data/runs/运行目录/result.json" --output-dir "data/reports/本次导出"
```

## 开发与测试

<details>
<summary>通过 Python 运行 SGC 示例</summary>

在应用目录中使用项目虚拟环境运行。先通过环境变量或本地配置文件设置密钥。示例显式选择 `deepseek-flash`，会调用真实 API、下载依赖并执行作者代码。

```python
from frontend.llm_config import resolve_llm_config
from src.llm.llm_client import LLMClient
from src.local_llm_settings import load_local_llm_settings
from src.orchestrator import Orchestrator

load_local_llm_settings()
config = resolve_llm_config(model="deepseek-flash")
runner = Orchestrator(llm_client=LLMClient(**config), mock_mode=False)
result = runner.run({
    "pdf_path": "examples/papers/pdf/sgc_1902.07153_holdout_01.pdf",
    "experiment_request": {"method": "SGC", "dataset": "Cora", "table": "2"},
    "author_execution_only": True,
    "intelligent_recovery": True,
    "source_repair": True,
    "source_repair_auto": True,
})
print(result["state"], result.get("error"))
print(result["data"].get("run_dir"), result["data"].get("reproduction_conclusion"))
```

</details>

### 源码导航

| 需要了解的部分 | 从这里开始 |
| --- | --- |
| 网页入口、后台任务和进度 | [app.py](AutoReproducer/app.py)、[backend_pipeline.py](AutoReproducer/frontend/backend_pipeline.py) |
| 智能体编排和论文解析 | [orchestrator.py](AutoReproducer/src/orchestrator.py)、[pdf_input.py](AutoReproducer/src/pdf_input.py) |
| 作者代码执行和资源测量 | [discovered_repository_reproduction.py](AutoReproducer/src/discovered_repository_reproduction.py)、[repository_resource_probe.py](AutoReproducer/src/repository_resource_probe.py) |
| 指标核对、评分和报告导出 | [author_claim_comparison.py](AutoReproducer/src/author_claim_comparison.py)、[reproducibility_analysis.py](AutoReproducer/src/reproducibility_analysis.py)、[report_export.py](AutoReproducer/src/report_export.py) |

### 运行回归测试

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-test.txt
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe -m pytest tests/ -q -ra
```

[常规测试流程](.github/workflows/tests.yml)覆盖 Windows、Ubuntu 与 Python 3.11、3.12。需要指定 PyTorch 依赖缓存的原生测试见[原生运行时测试流程](.github/workflows/native-runtime.yml)。

## 项目资料

- [智能体协作与论文解析](AutoReproducer/docs/agent_collaboration_and_markdown.md)　[代码兼容性修复](AutoReproducer/docs/repository_repairs.md)
- [依赖管理](AutoReproducer/docs/dependency_management.md)　[文件与数据管理](AutoReproducer/docs/file_management.md)
- [实验记录与验证方式](AutoReproducer/docs/priority_issues_20261202.md)　[Windows 安装验收](packaging/windows/validation-20261212.json)
- [MIT 许可证](LICENSE)

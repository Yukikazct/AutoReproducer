# AutoReproducer

面向 **Windows 桌面浏览器**的论文复现实验工作台。使用 Streamlit 提供界面，由多 Agent 组织论文阅读、代码定位、环境准备和执行，并保存命令、日志、指标与报告。

当前主要入口是**上传论文 PDF 运行作者代码**，也提供固定实验预设和无需 API 的 Mock 演示。

> **当前能力范围**：真实运行显示“代码运行完成”时，表示所选代码正常结束、所属进程完成清理；仅准备源码或环境不代表训练完成。PDF 作者仓库流程会在运行后尝试对比作者输出与论文指标；上传 PDF 时可选严格核验，在受支持且来源证据完整的任务中重载模型并独立复算指标。严格核验与兼容性源码修复互斥，自动优化仍关闭。当前网页任务使用本地受控进程，Docker 开关暂不可用。模块与实际调用链见[当前架构](AutoReproducer/docs/current_architecture.md)。

[快速开始](#快速开始) · [模型配置](#模型配置) · [使用流程](#使用流程) · [固定实验预设](#固定实验预设) · [依赖与文件管理](#依赖与文件管理) · [开发与测试](#开发与测试) · [更多文档](#更多文档)

## 快速开始

### Windows 安装包

已有 `AutoReproducerSetup.exe` 时，在 Windows 10/11 x64 上安装后从开始菜单打开 **AutoReproducer**。随包提供 Python、pip、Git 和网页依赖。首次论文实验仍需下载相关数据和训练依赖。通过通知区域的图标退出服务，关闭网页会保留后台任务。安装包尚未签名。详见[安装、升级、卸载与构建说明](packaging/windows/README.md)。

### 从源码运行的环境要求

- 当前支持与验收目标为 **Windows**，推荐 **64 位 CPython 3.12**，也支持 3.11；其他系统不在当前交付范围。
- 安装 Git；首次取得作者源码、数据和依赖需要联网。
- SGC、DLinear、Neural ODE 使用 CPU。SIREN、ReZero 的现有预设需要 NVIDIA GPU 和可用的 CUDA 环境，不能在普通 CPU 或 Apple GPU 上直接运行。
- PDF 作者仓库和固定预设使用本地受控进程；网页的 Docker 选项暂未开放。

本 README 位于仓库根目录（外层）；应用目录是其下包含 `app.py` 的 `AutoReproducer\`。除注明“当前在外层目录”的示例外，后文命令均在应用目录中执行。

### Windows PowerShell

**情况 1：已经安装过，当前在 `AutoReproducer` 目录。**

```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py --server.port 8501
```

**情况 2：已经安装过，当前在外层目录。**

```powershell
Set-Location AutoReproducer -ErrorAction Stop
.\.venv\Scripts\python.exe -m streamlit run app.py --server.port 8501
```

**情况 3：第一次安装，当前在 `AutoReproducer` 目录。缺少虚拟环境或 `streamlit` 时也用这段。**

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app.py --server.port 8501
```

**情况 4：第一次安装，当前在外层目录。**

```powershell
Set-Location AutoReproducer -ErrorAction Stop
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app.py --server.port 8501
```

**情况 5：没有 Python 3.12，已安装 Python 3.11。**

当前在 `AutoReproducer` 目录：

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app.py --server.port 8501
```

当前在外层目录：

```powershell
Set-Location AutoReproducer -ErrorAction Stop
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app.py --server.port 8501
```

**情况 6：8501 端口被占用，改用 8502。** 如果 <http://localhost:8501> 已经是本应用，直接使用该页面即可。

当前在 `AutoReproducer` 目录：

```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py --server.port 8502
```

当前在外层目录：

```powershell
Set-Location AutoReproducer -ErrorAction Stop
.\.venv\Scripts\python.exe -m streamlit run app.py --server.port 8502
```

PowerShell 安装步骤逐行执行，上一行成功后再执行下一行。改用 8502 后打开 <http://localhost:8502>。Python 3.11 和 3.12 都没有安装时，先安装 [Python 3.12](https://www.python.org/downloads/release/python-31210/)，再执行情况 3 或 4。

### 打开页面与停止服务

默认打开 <http://localhost:8501>。保持终端打开，按 `Ctrl+C` 停止服务。上面的命令都无需激活虚拟环境。

首次体验可在 CPU 上[复现 SGC 表 2](#复现-sgc-表-2)，无需 API。使用通用 PDF 流程时，先完成下方模型配置，再上传论文。只看界面和流程时，展开侧栏“运行环境”，开启 Mock 演示模式。

## 模型配置

### DeepSeek 实际使用哪个模型

项目通过 **OpenAI 兼容的 Chat Completions API** 调用模型，不在本地部署 DeepSeek。实际请求的 `model` 字段等于当前生效的 `LLM_MODEL`；网页“LLM API 配置”底部会显示生效模型与地址。

需要区分代码默认值和服务商的模型版本：

| 项目 | 当前情况 |
| --- | --- |
| 网页内置 API 地址 | `https://api.deepseek.com` |
| 网页内置模型名 | `deepseek-chat`，仍是代码中的旧默认值 |
| DeepSeek 当前公开模型名 | `deepseek-flash`、`deepseek-v4-pro` |
| 官方模型版本对应关系 | `deepseek-flash` → **DeepSeek-V4.1-Flash**；`deepseek-v4-pro` → **DeepSeek-V4-Pro-0813** |

以上官方模型信息核对于 **2026-10-13**，来源：[DeepSeek 首次调用 API](https://api-docs.deepseek.com/zh-cn/)与[模型说明](https://api-docs.deepseek.com/zh-cn/quick_start/pricing)。服务商可能更新别名对应的模型；旧文档中的 `deepseek-chat = V3`、`deepseek-reasoner = R1` 不能继续作为当前版本说明。

可在侧栏将“模型名称”改为 `deepseek-flash`。2026-12-12 用该模型的官方 API、合成 PDF 和本地作者仓库跑通了后端独立核验。未参与开发的新公开论文仍待网页验收。代码保留旧默认模型名。

首次请求沿用服务端的思考设置。受支持的官方 DeepSeek 模型因输出长度限制只返回推理内容时，部分任务会在已有的重试中关闭 `thinking`。实验协议和论文指标比较还会检查被截断的 JSON，只有服务端报告输出到达上限、推理占用超过一半输出且解析器确认内容在末尾中断，才对下一次纠错请求关闭思考。纠错结果仍需通过原文和源码校验。

### 在网页中配置

1. 在 [DeepSeek 开放平台](https://platform.deepseek.com/)创建 API Key。
2. 展开侧栏“LLM API 配置”，填写 API 地址、API Key 和模型名称。
3. 点击“测试 AI 连接”检查响应；这是一次真实 API 请求，会使用服务额度。

也可以连接其他提供兼容 Chat Completions 接口的服务，填写对应的地址、密钥与模型名。地址填写 API 根地址或 `/v1`、`/v2` 前缀地址，**不要填写完整的 `/chat/completions` 地址**；客户端会自行拼接。

### 保存配置

可在应用目录 `AutoReproducer/` 内新建 `.streamlit/secrets.toml`，使用顶层字段：

```toml
LLM_BASE_URL = "https://api.deepseek.com"
LLM_API_KEY = "替换为你的 API Key"
LLM_MODEL = "deepseek-flash"
```

该文件已被 Git 忽略。网页和预设 CLI 会读取它；直接使用 Python 编程接口时，需自行调用 `load_local_llm_settings()` 或传入配置。项目**不会自动加载 `.env` 文件**。

也可在启动服务前设置环境变量。Windows PowerShell：

```powershell
$env:LLM_BASE_URL = "https://api.deepseek.com"
$env:LLM_API_KEY = "替换为你的 API Key"
$env:LLM_MODEL = "deepseek-flash"
```

网页配置优先级为：**非空界面输入 → 已有环境变量 → 本地 `secrets.toml` → 网页内置默认值**。已有环境变量不会被本地文件覆盖；界面输入留空会回退配置来源。

| 可选环境变量 | 默认值 | 作用 |
| --- | --- | --- |
| `LLM_TIMEOUT` | `120` 秒 | 普通模型请求超时 |
| `LLM_MAX_TOKENS` | `8192` | 普通模型请求的单次输出上限，并非服务商模型的最大能力 |

连接测试单独使用 **20 秒超时、64 token 输出上限**，不采用上表设置；思考型模型可能在这种短测试中超时或未返回最终正文。客户端当前读取 `choices[0].message.content`，不展示 `reasoning_content`。

## 使用流程

### 选择输入

| 输入方式 | 适用场景与实际行为 |
| --- | --- |
| 上传 PDF | 推荐的通用入口。提取正文及仓库链接；匹配已支持论文时进入预设，否则尝试定位作者仓库并运行其命令。当前没有扫描件 OCR。 |
| 论文标题 | DLinear、SIREN、Neural ODE 的完整标题可匹配预设；未匹配标题仅用于分析和仓库发现，保留候选后提示上传 PDF。当前不会自动检索全文，也不会仅凭标题生成替代代码执行。 |
| 官方仓库预设 | 按固定源码、数据和参数运行下表中的实验，当前无需 LLM API。 |

上传 PDF 后，确认解析提示，点击“开始复现”。如果自动定位仓库失败，页面出现“补充 GitHub 仓库”入口时，可填入地址并重试。手动指定仓库会被记录为用户提供，不代表系统已经确认作者归属。

普通作者仓库执行需要可读取正文的原始 PDF，用于构建来源包、固定证据和运行后的论文指标比较。标题发现得到仓库候选不代表已经具备执行依据；请补充对应 PDF。仅运行上传论文时，将“语料对照”设为“无”；显式语料对照仍走兼容路径，不等同于普通 PDF 作者仓库执行。

普通 PDF 流程中，模型用于论文阅读、仓库发现和原作者命令规划。README 不必给出逐步命令：模型可以根据固定源码目录、训练入口、参数解析器和数据加载代码规划原作者命令，并按需补读源码、根据实际错误纠正工作目录。字面量 README/启动脚本提取用于模型不可用或规划失败后的回退。当前作者执行器支持 Python 脚本、`python -m` 模块和 Notebook；同一仓库最多四次规划提案、两轮源码补读。当前实现不可运行时，最多检查三个仓库；手动指定的仓库与版本保持锁定。Notebook 使用选定训练 Python 的 kernel 顺序执行全部代码单元，保存输出副本和失败单元，不跳过失败单元。

作者训练使用与应用分离的隔离 Python。作者 Python 声明或实际请求包的精确 `Requires-Python` 冲突会触发兼容解释器选择；公共 PyPI 下载源依次尝试当前镜像、清华、阿里云、中科大，最后尝试官方源，保留原版本约束。私有源限制和 PyTorch／PyG 的设备专用 wheel 来源保持不变。实际缺包、已支持的 NumPy 兼容错误、作者临时数据目录缺失，以及模型提出并经日志验证的项目推导依赖版本，共享最多 **8 次修复动作**。每种新的执行失败还会触发有限的模型分析：每个仓库最多四轮失败分析，每轮最多两次固定源码补读；相同失败与环境不重复调用。模型只可建议受支持的动作，程序会校验原始 pip 日志、作者版本和固定源码后才重试原命令。失败分析、解释器、下载源和修复结果保存在运行记录中。作者命令、固定预设和外层后台任务不设运行时间上限，等待程序实际退出并完成进程清理；下载、依赖安装和模型请求仍有各自的超时。

这些 Agent 由编排器按阶段顺序执行，使用同一个 LLM 客户端，并非同时运行的独立模型进程。论文阅读、资源发现、入口规划、运行失败分析和完成后的指标比较会按各自证据调用模型；下载、pip、kernel、进程清理和报告落盘由程序执行。这样模型负责判断，实际执行与是否成功由可核验的日志和固定约束决定。

自动修复先合并标准输出和错误输出，依据最后一次实际异常处理已支持的问题，再对未知错误请求有限的源码分析。仓库内部模块只有在固定源码哈希、实际导入语句和唯一模块位置都成立时才自动恢复导入目录，不会把本地模块当成同名 PyPI 包安装。每个修复动作都会重跑原命令，将失败、重试和真实结果写入 `self_repair.json` 并显示在报告中；相同错误没有改善、取消、超时或达到共享预算时停止。规则不使用论文名、数据集名或预期分数作分支；它支持有依据的错误类型，并不保证任意程序错误都能自动修好。

### 查看进度和结果

普通真实 PDF 网页默认开启有界兼容性源码修复，允许用户关闭。文件列表留空时，从实际异常 traceback 自动定位最多三个固定 Python 文件，再在独立副本中执行最多两轮兼容补丁与原命令重试；严格核验与源码修复互斥。详细规则见 [仓库兼容修复](AutoReproducer/docs/repository_repairs.md)。

作者执行完成后，数值未满足既定参考规则或比较证据不足时，会自动核查已有输出、固定源码和实验设置，生成 `outcome_diagnosis.json` 并写入报告。确定性观察与模型假设分开呈现，诊断不会改参数、换数据、调整参考值或重新训练。

- **停止任务**：下载、安装或执行卡住时点击侧边栏“停止任务”。后台先中断并清理；独立 worker 5 秒仍不响应时，Windows 回收本任务的进程树。运行环境准备中的网络等待受连接超时约束。清理确认后才开放重置，刷新不会取消停止请求，日志和报告保留。
- **流水线状态**：查看阶段开始/结束时间、当前阶段耗时，以及可按阶段筛选的过程记录（论文读取、源码与数据准备、依赖安装、执行和修复）。阶段内日志产生后立即同步；单阶段完成不代表整个任务完成。
- **复现报告**：查看实测指标、执行记录，并下载 Markdown 或“报告和图片 ZIP”。分享带图片的报告时应保留 ZIP 解压后的目录结构。
- **审计日志 / 状态机**：定位执行步骤、错误和状态变化。
- **历史记录**：回看实验，查看存储概览、资源事件与依赖缓存，并执行清理操作。

运行监控通过 Streamlit 原生机制每 2 秒读取后台记录，并显示最近事件的时间。日志暂时安静时会继续等待，不会把任务标记为完成。可点击“刷新运行状态”手动读取。浏览器地址中的 `run=progress_….jsonl` 仅为运行记录标识，用于刷新后恢复监控；不包含 API Key。旧页面丢失当前任务时，在“恢复已有任务监控”中选择最近的记录并点击“恢复监控”，不会重新训练。代码执行输出单独保留在过程记录下方。

安装依赖时，“依赖安装进度”显示当前软件包、实际下载来源、文件下载量、最近速度、安装用时与时限，以及距最近活动的秒数。只有取得可靠文件总量时才显示当前文件百分比；总量未知或正在安装/复制时会明确说明。刷新或恢复监控会接着显示同一轮安装。已审核的 CPU/CUDA 固定依赖从首轮起使用 1800 秒安装时限，单纯达到总时限不会反复换镜像重下；明确的网络故障仍会尝试备用来源。

旧报告会显示格式更新提示。在“复现报告”或“历史记录”中点击“重新生成报告”，即可用保存的结构化结果补齐实测值；不重新训练、不调用模型，也不改变指标和执行状态。原报告与日志保留，页面、Markdown 和 ZIP 使用更新后的同一版本。新运行会在报告旁保存 `.result.json`，清理进度缓存后仍可重建；仅剩 Markdown、没有结构化结果的旧记录无法自动补回数值。

### 运行模式与边界

网页默认真实模式，Mock 开关位于“运行环境”。Mock 不调用真实 LLM、不训练论文实验，但会执行本地演示脚本；固定预设要求关闭 Mock。

当前 PDF 作者仓库和固定预设使用**本地受控子进程**。依赖目录隔离用于管理 Python 包，不等于容器沙箱。网页 Docker 控件固定关闭；底层其他代码执行器保留 Docker 实现，尚未接入当前网页的作者仓库流程。

默认作者执行流程在准备完整数据前评估冻结命令的资源需求。上传 PDF 后可选择“仅评估资源”。选择正常运行时，作者命令自然结束后，模型从原 PDF 定位对应指标，经原文与实测来源校验后生成差值、设置缺口和比较范围，原始配对记录保存为 `author_claim_comparison.json`。可复现性评分给出环境匹配、指标偏差、代码完整性三个维度及证据权重覆盖率，证据不齐时给出分数区间。报告另列作者完成、论文参考比较及增强独立核验的结论。启用增强独立核验需要固定的 PDF、源码、协议及可重载模型证据。

在“可复现性评分权重”中可自定义这三个维度的权重，默认分别为 30、40、30，合计须为 100。证据覆盖率表示可评分项占总权重的比例。冻结协议和多次独立复算结果核对一致时，报告会列出实测范围、样本标准差和表现低于论文参考值的次数。若数据集、方法、划分等记录冲突，差值只供核对，不据此判定论文高估。

作者输出中完整的逐次准确率可以用来估算样本标准差。报告将它与作者给出的标准误或置信区间半宽分开显示，并标明数据来自打印日志还是独立重载。训练记录与复算记录发生冲突时，相关指标不参与评分。程序无法确认脚本是否重写了训练步数时，只报告有依据的探针测量，完整耗时保持未知。

在 [IGB / Cora 严格回归](AutoReproducer/docs/evidence/igb_validutil_cora_browser_round6_20261212.json)中，选模用的是作者提供的验证伪标签。十份模型分别重载，用原始测试标签复算的平均准确率为 85.61%，论文表 2 为 85.8%。[修复记录与适用范围](AutoReproducer/docs/priority_issues_20261202.md)列出了网页失败、后续回放与独立复算各自的证据。

**短程资源探针。** 普通 PDF 的单条 Python 训练命令、Neural ODE 和 SIREN 预设均可测量。报告列出驱动可读取的 CUDA 计算能力和 SM 最高时钟，以及跳过首次更新后的平均和最快步速。若只有训练上限，报告可按跑满上限估算用时，实际早停时间保持未知。相同训练阶段的内存和显存预留建议按探针峰值增加 25%，后续阶段仍可能需要更多资源。显存单位为 MiB，CUDA 上限作用于 PyTorch 显存分配器。

**按预算调优。** 普通 PDF 可勾选“按预算验证作者参数候选”。目前支持可核实学习率、种子、训练轮数、验证集选优及末次测试的单脚本全图分类实验。程序沿用原命令的轮数，比较实际学习率的一半和两倍，按已完成训练的耗时决定能否继续。原始运行及前置探针单独计时。探索预算覆盖配对基线、候选训练和两个固定种子的留出确认。仅用验证集选择候选，报告会标出留出效果随种子反转的情况。

Neural ODE 和 SIREN 预设可在网页选择“按预算验证候选”。预设的探索预算也包含探索探针。CLI 示例见下方。

```powershell
python scripts/reproduce_repository.py --profile neural_ode_spiral --assess-resources --resource-probe
python scripts/reproduce_repository.py --profile siren_camera_quick --explore --resource-budget-seconds 900 --vram-mib 6144
```

最终指标优先读取结构化输出；文本输出支持最终均值、标准差及明确的重复次数，保留原日志行和位置。最终汇总优先于逐次输出，未说明的统计信息保持未知。LLM 负责定位论文的表格行、列标题、指标定义及对应实验设置，程序校验引用并计算差值；模型不能改写已解析的实测值或统计口径。不同数据集、测试/验证切分及无法证实对应关系的方法变体会保留不可比原因；设置不同但对应关系可靠时显示参考差值和限制。5% 相对误差是项目参考规则。

括号中的未标注数值，仅在匹配的固定源码明确对同一对象计算均值与标准差时才解释为标准差；置信区间仍单独保留。普通 F1、Macro-F1、Micro-F1 和 Weighted-F1 分别归一，不相互替代；参数配置不会作为实测指标。元组表格必须同时核对数据集列和有原文依据的指标顺序；证据不完整时保留比较限制。模型漏写已选原始证据编号的引用声明时，程序可以按该编号恢复声明，但仍执行来源、哈希和原文校验。

PDF 数字粘连或小数被拆开时，程序会尝试从同一份 PDF 的页面位置重新提取文本，逐页保留较完整的解析结果；不通过猜测拆分数字，也不为恢复表格而覆盖其他页中较完整的公式。比较时保留具体方法变体，引用必须支持所选的数据集标签和指标含义。

PDF 阅读现使用 Microsoft MarkItDown 转为 Markdown，并逐页核对数字与可读内容。转换异常时保留完整原文；可确认坐标与列结构的简单表格会附带 Markdown 视图。运行目录保存 `paper_markdown.md` 和转换依据，阅读、规划与引用共用同一版页文本。各 Agent 同时通过运行内消息交换源码请求、校验拒绝和重跑反馈，页面可查看“Agent 协作记录”。实现与限制见 [Agent 协作与 PDF Markdown](AutoReproducer/docs/agent_collaboration_and_markdown.md)。

## 固定实验预设

| 预设 ID | 执行内容 | 设备 |
| --- | --- | --- |
| `sgc_citation_reference` | SGC 表 2，Cora、Citeseer、Pubmed 各训练 10 次，另做 10 次 Citeseer 轮数对照 | CPU |
| `dlinear_etth1_reference` | ETTh1 多变量 336→96，最多 10 轮、早停 patience 3 | CPU |
| `dlinear_etth1_smoke` | ETTh1 96→96，1 轮快速诊断 | CPU |
| `siren_camera_quick` | 256×256 图像全图拟合，500 步 | NVIDIA CUDA |
| `neural_ode_spiral` | 官方螺旋轨迹示例，2000 次迭代 | CPU |
| `rezero_cifar10_reference` | CIFAR-10，ReZero PreActResNet18，45 轮 | NVIDIA CUDA |

这些预设覆盖所列实验范围；名称中的 `reference` 或“完整实验”不表示当前流程已经完成论文数值验收。CUDA 预设使用固定的 PyTorch CUDA 12.1 依赖，需要兼容驱动和硬件。

### 复现 SGC 表 2

首次运行需联网下载[作者代码和数据](https://github.com/Tiiiger/SGC)及 CPU 依赖，无需配置 API。网页中关闭 Mock，将“语料对照”设为“无”，任选一个入口。

- 选择**官方仓库预设**，在“真实论文实验”中选择“SGC · 表 2”，保持“仅准备代码、数据和命令（不训练）”未勾选。
- 选择**上传PDF**，上传[仓库内的论文 PDF](AutoReproducer/examples/papers/pdf/sgc_1902.07153_holdout_01.pdf)，勾选“复现 SGC 表 2（三个数据集，各 10 次）”。此选项仅在文件哈希匹配时显示，默认不勾选。

确认“仅评估资源”未勾选后，点击“开始复现”。也可以在应用目录直接运行同一预设。

```powershell
.\.venv\Scripts\python.exe scripts/reproduce_repository.py --profile sgc_citation_reference
```

验收范围限于《Simplifying Graph Convolutional Networks》表 2 中 SGC 的三项平均测试准确率。按作者 README，Cora 和 Pubmed 每次训练 100 轮，Citeseer 每次训练 150 轮。另按论文正文在 Citeseer 上训练 100 轮作对照，分开报告。论文未公布种子序列，预设使用 42–51。

程序从原始数据独立复算全部 40 个模型的测试预测。按项目规则，三项主实验均值各自与论文参考值的相对误差须在 5% 以内。详见 [SGC 实验设置与核验记录](AutoReproducer/docs/sgc_citation_20261214.md)。

### 其他预设命令

以下命令使用项目虚拟环境解释器，无需激活环境。

```powershell
# CPU 快速诊断
.\.venv\Scripts\python.exe scripts/reproduce_repository.py --profile dlinear_etth1_smoke

# 完整 DLinear 单项实验
.\.venv\Scripts\python.exe scripts/reproduce_repository.py --profile dlinear_etth1_reference

# 仅准备源码、数据与命令，不安装论文依赖、不训练
.\.venv\Scripts\python.exe scripts/reproduce_repository.py --profile dlinear_etth1_reference --prepare-only

# SIREN / Neural ODE 可单独准备环境，不训练
.\.venv\Scripts\python.exe scripts/reproduce_repository.py --profile siren_camera_quick --prepare-environment

# 使用已有代码、数据及可用安装资源；缺失时失败，不能依赖上次运行的实验环境
.\.venv\Scripts\python.exe scripts/reproduce_repository.py --profile neural_ode_spiral --offline
```

首次准备环境会下载依赖，环境就绪不代表训练完成。`--prepare-environment` 保存准备结果后也会释放本次环境，下一次运行需要重新安装依赖。作者命令和固定预设不设执行时间上限；更完整的来源与参数见 [预设定义](AutoReproducer/src/repository_profiles.py)、[方法实验定义](AutoReproducer/src/method_profiles.py)和 [ReZero 定义](AutoReproducer/src/rezero_profiles.py)。

## 依赖与文件管理

### 应用依赖与实验依赖

- [requirements.txt](AutoReproducer/requirements.txt) 统一维护网页和主进程依赖；[requirements-test.txt](AutoReproducer/requirements-test.txt) 引用它并增加 pytest、matplotlib。
- PyTorch 等论文依赖按实验安装到托管目录，同一依赖根最多使用一套实验环境及补装包。报告和结构化结果保存后自动释放；切换依赖清单或训练 Python 前先清理上一套环境。
- 作者仓库入口在安装后检查依赖版本和导入；固定预设仍按各自配置决定是否启用健康检查。自动释放不依赖健康检查开关、容量或缓存年龄。历史缓存及单独调用底层执行器的维护策略见 [依赖环境管理](AutoReproducer/docs/dependency_management.md)。

### 数据目录

默认数据根是仓库内的 `AutoReproducer/data/`（应用目录中的 `data/`），不随启动时的工作目录改变。常用目录如下：

代码获取共用按仓库 URL 与完整 commit 区分的 `repository_cache/` 源码缓存。通用资源获取每次导出到独立的 `repos/<paper_id>/workspaces/<运行ID>/repo/`；预设和 PDF 作者执行使用各自的独立运行目录。指定版本无法获取时停止使用该仓库，显式固定版本的通用任务也会停止后续执行；未指定版本时先将远端 HEAD 解析为完整 commit。报告和资源清单记录实际版本、源码归档及逐文件哈希，旧实验的修改和产物不会带入下一次运行。

| 目录 | 内容 |
| --- | --- |
| `runs/` | 作者仓库与预设的运行记录、计划和产物 |
| `reports/`、`logs/`、`experiment_ledger/` | 报告、审计日志与实验账本 |
| `runtime/` | 网页后台进度及运行临时文件 |
| `repos/`、`datasets/`、`manifests/` | 缓存代码、数据和资源清单 |
| `deps/` | 本次实验的隔离依赖与安装临时文件，报告保存后释放 |
| `archive/` | 通过资源 CLI 创建的归档 |

可在启动前设置目录和清理参数：

| 环境变量 | 默认值 | 作用 |
| --- | --- | --- |
| `AUTOREPRO_DATA_ROOT` | `<应用目录>/data` | 数据根目录 |
| `AUTOREPRO_DEPS_ROOT` | `<数据根>/deps` | 独立依赖缓存目录，可放到另一块磁盘 |
| `AUTOREPRO_L0_QUOTA_GB` | `20` GiB | 资源配额；不等于全部文件的总容量限制 |
| `AUTOREPRO_DEPS_QUOTA_GB` | `20` GiB | 依赖回收的容量目标 |
| `AUTOREPRO_DEPS_MIN_FREE_GB` | `2` GiB | 依赖回收的磁盘剩余空间目标 |

例如 Windows PowerShell：

```powershell
$env:AUTOREPRO_DATA_ROOT = "E:\AutoReproducer-data"
$env:AUTOREPRO_DEPS_ROOT = "E:\AutoReproducer-deps"
```

修改配置只改变后续读写位置，不会迁移已有文件；需要完整迁移时，先停止任务，再复制数据目录及独立配置的依赖目录。

论文运行环境默认自动释放：同一依赖根的任务串行使用一套实验依赖，报告和结构化结果保存后删除论文包、补装包、托管训练 Python 及其下载缓存；异常和中断也执行清理。启动下一次任务前先清除遗留环境，清理失败则停止创建新环境。应用自身的 Python 与生产依赖保留，报告、图表和日志保留。详见 [依赖环境管理](AutoReproducer/docs/dependency_management.md)。

### 查看与清理

```powershell
.\.venv\Scripts\python.exe scripts/resource_cli.py status
.\.venv\Scripts\python.exe scripts/resource_cli.py resources --json
.\.venv\Scripts\python.exe scripts/resource_cli.py deps-prune          # 仅预览依赖回收计划
.\.venv\Scripts\python.exe scripts/resource_cli.py deps-prune --yes    # 执行依赖回收
```

完整复现任务按上述规则在报告保存后释放环境，不保留最近使用的实验依赖。下面的容量与保留策略用于历史缓存、手动 `deps-prune` 和单独调用底层依赖执行器时的维护。底层执行器取得缓存锁、安装前及安装／执行结束时均会维护，缓存命中也会触发，且不依赖健康检查开关。统计覆盖各 Python／平台目录和增量环境，保护在用环境及完整基础环境引用链。

| 配置 | 默认值 | 含义 |
| --- | --- | --- |
| `AUTOREPRO_DEPS_QUOTA_GB` | 20 | 持久依赖缓存容量目标，GiB |
| `AUTOREPRO_DEPS_MIN_FREE_GB` | 2 | 缓存所在磁盘最低余量，GiB |
| `AUTOREPRO_DEPS_INSTALL_RESERVE_GB` | 2 | 新安装下载、解压和复制的额外空间预留，GiB；这是可配置策略，不是包体积预测 |
| `AUTOREPRO_DEPS_KEEP_DAYS` | 30 | 闲置保留天数 |
| `AUTOREPRO_DEPS_KEEP_RECENT` | 2 | 保护最近使用的就绪环境数；设为 0 可取消这项保护 |

pip 下载、解压和下载缓存统一放在依赖根的 `.pip-temporary/` 所属目录，安装子进程返回并完成清理后释放。单独调用底层执行器时，异常终止的安装临时目录在后续维护中检查归属和锁，满 24 小时后回收；完整复现入口还会在取得独占锁后清理遗留实验环境。不会删除其他应用的系统临时文件。安装前要求磁盘余量达到最低余量与额外安装预留之和，大型 CUDA 环境可调高预留。论文、作者源码、数据、模型、报告和训练日志沿用各自的保留策略。

`deps-prune` 使用同一保留策略，默认仅预览，加 `--yes` 才删除；可用 `--keep-recent 0` 取消最近环境保护。维护记录列出删除／保留原因、文件字节数和维护前后磁盘余量；在用、被引用或最近保留的环境使容量仍超限时会明确记录原因，CLI 返回 2。历史记录页显示容量目标、当前磁盘余量和最近维护结果。资源 CLI 的 `--data-root` 应放在子命令前，例如：

```powershell
.\.venv\Scripts\python.exe scripts/resource_cli.py --data-root 'E:\AutoReproducer-data' status
```

`archive PAPER_ID` / `restore ZIP路径` 用于单篇资源归档与恢复；`prune --yes` 在资源超配额时先归档再清理。**资源归档只包含已登记的代码、数据、本地权重及清单，不包含报告、运行日志或依赖环境。**目录迁移、归档校验和 Windows 文件占用处理见 [文件与存储管理](AutoReproducer/docs/file_management.md)。

## 开发与测试

### 项目结构

```text
AutoReproducer/                  # 仓库根目录（外层）
├── README.md                    # 项目说明
├── LICENSE                      # MIT 许可证
├── .github/workflows/           # 持续集成
└── AutoReproducer/              # 应用目录，命令默认在这里执行
    ├── app.py                   # Streamlit 页面与任务入口
    ├── frontend/                # 页面样式、后台任务、历史与报告展示
    ├── src/
    │   ├── orchestrator.py      # 流程编排与入口分流
    │   ├── agents/              # 阅读、查找、环境、执行、报告等 Agent
    │   ├── llm/                 # OpenAI 兼容 API 客户端与 Mock 响应
    │   ├── repository_profiles.py # 固定预设注册
    │   ├── dependency_cache.py   # 依赖缓存与健康检查实现
    │   ├── dependency_management.py # 依赖清单、复用与回收
    │   ├── project_paths.py      # 统一数据路径
    │   └── resource_manager.py   # 资源下载、清单、归档与恢复
    ├── scripts/                 # 实验与资源 CLI
    ├── tests/                   # pytest 回归测试
    ├── docs/                    # 专题说明与历史实验记录
    ├── examples/papers/         # PDF 样本与来源清单
    ├── requirements.txt         # 应用依赖
    └── requirements-test.txt    # 测试依赖
```

### 运行测试

在与应用相同的虚拟环境中执行：

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-test.txt
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe -m pytest tests/ -q -ra

# Windows 另验证 UTF-8 模式
.\.venv\Scripts\python.exe -X utf8 -m pytest tests/ -q -ra
```

[GitHub Actions](.github/workflows/tests.yml) 仍保留 Ubuntu / Windows × Python 3.11 / 3.12 的兼容回归，Windows 另跑 UTF-8 模式；当前交付验收以 Windows 为目标。回归测试无需真实 LLM API；CI 配置和历史通过记录不能代替当前提交的测试结果，也不能证明真实论文训练完成。当前测试已迁移到作者代码执行和报告流程；本地全量结果、Windows 并发修复及真实 PDF 验证状态见 [测试跟进记录](AutoReproducer/docs/test_followup_20261013.md)。

可选原生依赖测试只读取显式配置的专用测试缓存：`AUTOREPRO_TEST_CPU_DEPS` 或 `AUTOREPRO_TEST_CUDA_DEPS`，目录格式为 `deps/repository/<运行时指纹>/<依赖摘要>`，并具有匹配版本的包和 `.ready` 标记。未配置时相应测试跳过；不会自动借用应用 `data/deps` 中会在报告后释放的运行依赖。测试缓存放在应用 `data/` 目录之外。

### Python 编程接口

真实 PDF 入口示例，使用与网页相同的本地配置加载器：

```python
from src.local_llm_settings import load_local_llm_settings
from frontend.llm_config import resolve_llm_config
from src.llm.llm_client import LLMClient
from src.orchestrator import Orchestrator

load_local_llm_settings()
llm = LLMClient(mock_mode=False, **resolve_llm_config())
runner = Orchestrator(llm_client=llm, mock_mode=False, use_docker=False)
result = runner.run({"pdf_path": "paper.pdf"})
print(result["state"])
print(result["data"].get("validation"))
```

运行前准备可读取正文的 PDF，并按“模型配置”设置实际使用的服务和模型。该入口同样只报告当前执行结论，不会因省略网页而启用历史数值验收或自动优化。

### 离线导出最终报告

已有终态 `result.json` 或报告旁的 `*.result.json` 时，可直接生成最新格式的报告与可搬迁证据包，无需 API，也不会重新训练：

```powershell
.\.venv\Scripts\python.exe scripts/export_reproduction_report.py --result "data/runs/已有运行/result.json" --output-dir "data/reports/本次离线交付"
```

输出目录必须不存在，父目录须已存在。目录包含 `report.md`、`report_details.md`、脱敏后的 `result.json`、`report.zip`，以及原报告的已验证图片和全文日志附件。主报告保留论文与实验设置、执行阶段和命令、指标表、结果分析、结论与限制，并显示简短依据和来源位置；大段逐字引文、完整代码与执行输出保存在 `report_details.md` 中，可单独下载，也随 ZIP 携带。主报告中的详情链接绑定 SHA-256，附件缺失或内容改变会被拒绝。

ZIP 同时保存结构化核验记录与逐成员 SHA-256 清单；这些哈希用于检查包内文件一致性，不新增论文验收结论。运行中的结果、缺失或被修改的声明附件会拒绝导出；原始结果和来源文件保留。

## 更多文档

| 文档 | 内容 |
| --- | --- |
| [当前架构](AutoReproducer/docs/current_architecture.md) | 当前入口、作者仓库与预设调用链、运行结果边界，以及暂未开放的功能 |
| [指标比较与 R-FCN 实测](AutoReproducer/docs/issue27_progress_20261015.md) | 最终统计、真实 API/浏览器回归、GPU 环境检查及未完成的验收范围 |
| [PDF 样本归档](AutoReproducer/examples/papers/README.md) | 论文来源、版本与 SHA-256；收录不代表运行通过 |
| [依赖环境管理](AutoReproducer/docs/dependency_management.md) | 应用清单、缓存复用条件及回收机制 |
| [文件与存储管理](AutoReproducer/docs/file_management.md) | 数据路径、迁移、归档恢复及 Windows 文件规则 |
| [当前执行流程与已知待办](AutoReproducer/docs/execution_without_reviews_20261012.md) | 移除审核后的 AdaGNN 实际运行记录、能力边界与回归情况 |

历史实验资料：[DLinear](AutoReproducer/docs/dlinear_reproduction_result.md) · [SIREN](AutoReproducer/docs/siren_quick_result.md) · [Neural ODE](AutoReproducer/docs/neural_ode_result.md) · [独立 PDF 测试](AutoReproducer/docs/independent_pdf_acceptance.md)。这些文档保留当时的环境、指标和操作步骤；其中的旧审核开关、数值验收和优化结论不代表当前版本功能。

## 许可证

本项目采用 [MIT 许可证](LICENSE) 开源，版权归属为 © 2026 Yukikazct。
